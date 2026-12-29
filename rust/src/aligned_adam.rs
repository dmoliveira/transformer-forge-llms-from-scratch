//! Deterministic operation order shared with gpt/aligned_adam.py for CPU diagnostics.
#[path = "optim/table_moment.rs"]
mod table_moment;
#[path = "optim/table_projection.rs"]
mod table_projection;
use anyhow::{ensure, Result};
use table_moment::TableMoment;
use table_projection::{ProjectedTable, ProjectionMetrics, INTERVAL, RANK};
use tch::{nn, Device, Kind, Tensor};

enum Second {
    Full(Tensor),
    Table(TableMoment),
}

enum Estimates {
    Regular { first: Tensor, second: Second },
    Projected(ProjectedTable),
}

#[derive(Clone, Copy)]
enum TableMode {
    Dense,
    Factored,
    Projected,
}

struct Moments {
    estimates: Estimates,
    beta1: f64,
    beta2: f64,
}

pub struct AlignedAdam {
    params: Vec<(Tensor, Option<Moments>)>,
    table: Option<(usize, TableMode)>,
}

impl AlignedAdam {
    pub fn new(store: &nn::VarStore) -> Result<Self> {
        Self::build(store, None)
    }

    pub fn with_table(store: &nn::VarStore, factored: bool) -> Result<Self> {
        Self::build(
            store,
            Some(if factored {
                TableMode::Factored
            } else {
                TableMode::Dense
            }),
        )
    }

    pub fn projected(store: &nn::VarStore) -> Result<Self> {
        Self::build(store, Some(TableMode::Projected))
    }

    fn build(store: &nn::VarStore, mode: Option<TableMode>) -> Result<Self> {
        let mut pairs: Vec<_> = store
            .variables()
            .into_iter()
            .filter(|(_, v)| v.requires_grad())
            .collect();
        pairs.sort_by(|a, b| a.0.cmp(&b.0));
        ensure!(
            !pairs.is_empty()
                && pairs
                    .iter()
                    .all(|(_, v)| v.device() == Device::Cpu && v.kind() == Kind::Float),
            "Aligned Adam expects CPU FP32 parameters"
        );
        let table = if let Some(mode) = mode {
            let index = pairs
                .iter()
                .position(|(name, p)| name == "tokens.weight" && p.dim() == 2)
                .ok_or_else(|| anyhow::anyhow!("Expected a trainable tokens.weight matrix"))?;
            if matches!(mode, TableMode::Projected) {
                table_projection::validate(&pairs[index].1, RANK)?;
            }
            Some((index, mode))
        } else {
            None
        };
        Ok(Self {
            table,
            params: pairs.into_iter().map(|(_, v)| (v, None)).collect(),
        })
    }

    /// Return bytes of live FP32 moments plus any saved basis, and just the table second moment.
    pub fn state_bytes(&self) -> (usize, usize) {
        let mut total = 0;
        let mut table = 0;
        for m in self.params.iter().filter_map(|(_, s)| s.as_ref()) {
            match &m.estimates {
                Estimates::Projected(v) => {
                    let (first, second, basis) = v.sizes();
                    table = second;
                    total += first + second + basis;
                }
                Estimates::Regular { first, second } => {
                    total += first.numel() * std::mem::size_of::<f32>();
                    total += match second {
                        Second::Full(v) => v.numel() * std::mem::size_of::<f32>(),
                        Second::Table(v) => {
                            table = v.nbytes();
                            table
                        }
                    };
                }
            }
        }
        (total, table)
    }

    pub fn projection_metrics(&self) -> Option<(usize, usize, ProjectionMetrics)> {
        let (i, TableMode::Projected) = self.table? else {
            return None;
        };
        let m = self.params[i].1.as_ref()?;
        if let Estimates::Projected(v) = &m.estimates {
            let (first, _, basis) = v.sizes();
            Some((first, basis, v.metrics))
        } else {
            None
        }
    }

    pub fn zero_grad(&mut self) {
        for (p, _) in &mut self.params {
            p.zero_grad();
        }
    }

    pub fn step(&mut self, lr: f64) -> Result<()> {
        tch::no_grad(|| {
            let sums: Vec<_> = self
                .params
                .iter()
                .map(|(p, _)| p.grad())
                .filter(Tensor::defined)
                .map(|g| g.square().sum(Kind::Float))
                .collect();
            ensure!(!sums.is_empty(), "Missing gradients");
            let total = Tensor::stack(&sums, 0)
                .sum(Kind::Float)
                .sqrt()
                .double_value(&[]);
            ensure!(total.is_finite(), "Non-finite gradient norm");
            let scale = (1.0 / (total + 1e-6)).min(1.0);
            for (index, (p, state)) in self.params.iter_mut().enumerate() {
                let gradient = p.grad();
                if !gradient.defined() {
                    continue;
                }
                let g = gradient * scale;
                if state.is_none() {
                    let estimates = match self.table {
                        Some((i, TableMode::Projected)) if i == index => {
                            Estimates::Projected(ProjectedTable::new(p, RANK, INTERVAL)?)
                        }
                        choice => {
                            let second = match choice {
                                Some((i, mode)) if i == index => Second::Table(TableMoment::new(
                                    p,
                                    matches!(mode, TableMode::Factored),
                                )?),
                                _ => Second::Full(Tensor::zeros_like(p)),
                            };
                            Estimates::Regular {
                                first: Tensor::zeros_like(p),
                                second,
                            }
                        }
                    };
                    *state = Some(Moments {
                        estimates,
                        beta1: 1.0,
                        beta2: 1.0,
                    });
                }
                let m = state.as_mut().unwrap();
                m.beta1 *= 0.9;
                m.beta2 *= 0.999;
                let correction = (1.0 - m.beta2).sqrt();
                let step_size = lr / (1.0 - m.beta1);
                let (first, second) = match &mut m.estimates {
                    Estimates::Regular { first, second } => (first, second),
                    Estimates::Projected(projected) => {
                        projected.step(p, &g, step_size, correction, None)?;
                        continue;
                    }
                };
                let _ = first.lerp_(&g, 1.0 - 0.9);
                match second {
                    Second::Full(second) => {
                        let _ = second.g_mul_scalar_(0.999);
                        let _ = second.g_add_(&(g.square() * (1.0 - 0.999)));
                        let denom = second.sqrt() / correction + 1e-8;
                        let _ = p.g_sub_(&((&*first / denom) * step_size));
                    }
                    Second::Table(second) => {
                        second.update(&g);
                        second.step(p, first, step_size, correction);
                    }
                }
            }
            Ok(())
        })
    }
}

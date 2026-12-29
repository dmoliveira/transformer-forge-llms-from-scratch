//! Deterministic operation order shared with gpt/aligned_adam.py for CPU diagnostics.
#[path = "optim/table_moment.rs"]
mod table_moment;
use anyhow::{ensure, Result};
use table_moment::TableMoment;
use tch::{nn, Device, Kind, Tensor};

enum Second {
    Full(Tensor),
    Table(TableMoment),
}

struct Moments {
    first: Tensor,
    second: Second,
    beta1: f64,
    beta2: f64,
}

pub struct AlignedAdam {
    params: Vec<(Tensor, Option<Moments>)>,
    table: Option<(usize, bool)>,
}

impl AlignedAdam {
    pub fn new(store: &nn::VarStore) -> Result<Self> {
        Self::build(store, None)
    }

    pub fn with_table(store: &nn::VarStore, factored: bool) -> Result<Self> {
        Self::build(store, Some(factored))
    }

    fn build(store: &nn::VarStore, factored: Option<bool>) -> Result<Self> {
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
        let table = if let Some(factored) = factored {
            let index = pairs
                .iter()
                .position(|(name, p)| name == "tokens.weight" && p.dim() == 2)
                .ok_or_else(|| anyhow::anyhow!("Expected a trainable tokens.weight matrix"))?;
            Some((index, factored))
        } else {
            None
        };
        Ok(Self {
            table,
            params: pairs.into_iter().map(|(_, v)| (v, None)).collect(),
        })
    }

    /// Return bytes of live FP32 moment buffers and the token second moment alone.
    pub fn state_bytes(&self) -> (usize, usize) {
        let mut total = 0;
        let mut table = 0;
        for m in self.params.iter().filter_map(|(_, s)| s.as_ref()) {
            total += m.first.numel() * std::mem::size_of::<f32>();
            total += match &m.second {
                Second::Full(v) => v.numel() * std::mem::size_of::<f32>(),
                Second::Table(v) => {
                    table = v.nbytes();
                    table
                }
            };
        }
        (total, table)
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
                    let second = match self.table {
                        Some((i, factored)) if i == index => {
                            Second::Table(TableMoment::new(p, factored)?)
                        }
                        _ => Second::Full(Tensor::zeros_like(p)),
                    };
                    *state = Some(Moments {
                        first: Tensor::zeros_like(p),
                        second,
                        beta1: 1.0,
                        beta2: 1.0,
                    });
                }
                let m = state.as_mut().unwrap();
                m.beta1 *= 0.9;
                m.beta2 *= 0.999;
                let _ = m.first.lerp_(&g, 1.0 - 0.9);
                let correction = (1.0 - m.beta2).sqrt();
                let step_size = lr / (1.0 - m.beta1);
                match &mut m.second {
                    Second::Full(second) => {
                        let _ = second.g_mul_scalar_(0.999);
                        let _ = second.g_add_(&(g.square() * (1.0 - 0.999)));
                        let denom = second.sqrt() / correction + 1e-8;
                        let _ = p.g_sub_(&((&m.first / denom) * step_size));
                    }
                    Second::Table(second) => {
                        second.update(&g);
                        second.step(p, &m.first, step_size, correction);
                    }
                }
            }
            Ok(())
        })
    }
}

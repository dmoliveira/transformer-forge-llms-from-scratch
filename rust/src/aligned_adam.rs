//! Deterministic operation order shared with gpt/aligned_adam.py for CPU diagnostics.
use anyhow::{ensure, Result};
use tch::{nn, Device, Kind, Tensor};

struct Moments {
    first: Tensor,
    second: Tensor,
    beta1: f64,
    beta2: f64,
}

pub struct AlignedAdam {
    params: Vec<(Tensor, Option<Moments>)>,
}

impl AlignedAdam {
    pub fn new(store: &nn::VarStore) -> Result<Self> {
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
        Ok(Self {
            params: pairs.into_iter().map(|(_, v)| (v, None)).collect(),
        })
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
            for (p, state) in &mut self.params {
                let gradient = p.grad();
                if !gradient.defined() {
                    continue;
                }
                let g = gradient * scale;
                let m = state.get_or_insert_with(|| Moments {
                    first: Tensor::zeros_like(p),
                    second: Tensor::zeros_like(p),
                    beta1: 1.0,
                    beta2: 1.0,
                });
                m.beta1 *= 0.9;
                m.beta2 *= 0.999;
                let _ = m.first.lerp_(&g, 1.0 - 0.9);
                let _ = m.second.g_mul_scalar_(0.999);
                let _ = m.second.g_add_(&(g.square() * (1.0 - 0.999)));
                let denom = m.second.sqrt() / (1.0 - m.beta2).sqrt() + 1e-8;
                let _ = p.g_sub_(&((&m.first / denom) * (lr / (1.0 - m.beta1))));
            }
            Ok(())
        })
    }
}

//! Aligned FP32 AdamW variants with portable restart files.
//! The model carries y. In the schedule-free arm we also store z and v.
use crate::{model::Config, rate};
use anyhow::{ensure, Context, Result};
use clap::ValueEnum;
use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
};
use tch::{nn, Device, Kind, Tensor};

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq)]
pub enum Method {
    Cosine,
    Free,
}

pub struct Horizon<'a> {
    cfg: &'a Config,
    params: BTreeMap<String, Tensor>,
    buffers: BTreeMap<String, (Tensor, Tensor)>,
    method: Method,
    total: usize,
    n: usize,
    b1: f64,
    b2: f64,
    weight: f64,
}

impl<'a> Horizon<'a> {
    pub fn new(
        store: &nn::VarStore,
        cfg: &'a Config,
        method: Method,
        total: usize,
    ) -> Result<Self> {
        ensure!(
            cfg.warmup > 0
                && cfg.warmup <= total / 2
                && cfg.peak_lr > 0.
                && cfg.peak_lr < 1.
                && cfg.dropout == 0.,
            "Invalid training settings"
        );
        let params: BTreeMap<_, _> = store
            .variables()
            .into_iter()
            .filter(|(k, p)| p.requires_grad() && !(cfg.rotary && k == "positions.weight"))
            .collect();
        ensure!(
            !params.is_empty()
                && params
                    .values()
                    .all(|p| p.device() == Device::Cpu && p.kind() == Kind::Float),
            "Expected FP32 CPU parameters"
        );
        Ok(Self {
            cfg,
            params,
            buffers: BTreeMap::new(),
            method,
            total,
            n: 0,
            b1: 1.,
            b2: 1.,
            weight: 0.,
        })
    }
    fn lr(&self, i: usize) -> f64 {
        if self.method == Method::Free && i > self.cfg.warmup {
            self.cfg.peak_lr
        } else {
            rate(self.cfg, i, self.total)
        }
    }
    pub fn zero_grad(&mut self) {
        for p in self.params.values_mut() {
            p.zero_grad();
        }
    }
    pub fn update(&mut self) -> Result<(f64, f64, f64, usize)> {
        tch::no_grad(|| {
            ensure!(self.n < self.total, "Exceeded trajectory");
            let mut sums = Vec::new();
            for p in self.params.values() {
                let g = p.grad();
                ensure!(g.defined(), "Missing gradient");
                sums.push(g.square().sum(Kind::Float));
            }
            let norm = Tensor::stack(&sums, 0)
                .sum(Kind::Float)
                .sqrt()
                .double_value(&[]);
            ensure!(norm.is_finite(), "Nonfinite gradient norm");
            let clip = 1.0_f64.min(1. / (norm + 1e-6));
            self.n += 1;
            self.b1 *= 0.9;
            self.b2 *= 0.999;
            let lr = self.lr(self.n);
            let free = self.method == Method::Free;
            let c = if free {
                self.weight += lr * lr;
                lr * lr / self.weight
            } else {
                0.
            };
            let mut bytes = 0;
            for (name, p) in &mut self.params {
                let (aux, v) = self.buffers.entry(name.clone()).or_insert_with(|| {
                    (if free { p.copy() } else { p.zeros_like() }, p.zeros_like())
                });
                let g = p.grad() * clip;
                let _ = v.g_mul_scalar_(0.999);
                let _ = v.g_add_(&(g.square() * (1.0 - 0.999)));
                let denom = (&*v / (1. - self.b2)).sqrt() + 1e-8;
                let wd = if p.dim() >= 2 { 0.01 } else { 0. };
                if free {
                    let mut direction = &g / denom;
                    if wd != 0. {
                        let _ = direction.g_add_(&(&*p * wd));
                    }
                    let _ = p.lerp_(aux, c);
                    let _ = p.g_add_(&(&direction * (lr * (0.9 * (1. - c) - 1.))));
                    let _ = aux.g_sub_(&(&direction * lr));
                } else {
                    let _ = aux.lerp_(&g, 1. - 0.9);
                    if wd != 0. {
                        let _ = p.g_mul_scalar_(1. - lr * wd);
                    }
                    let _ = p.g_sub_(&((&*aux / denom) * (lr / (1. - self.b1))));
                }
                bytes += (aux.numel() + v.numel()) * 4;
            }
            Ok((lr, c, self.weight, bytes))
        })
    }

    /// The action reads x (or the current AdamW parameters). Restore y exactly on return,
    /// including when evaluation returns an I/O or validation error.
    pub fn evaluate<T>(&mut self, action: impl FnOnce() -> Result<T>) -> Result<T> {
        tch::no_grad(|| {
            if self.method != Method::Free || self.n == 0 {
                return action();
            }
            let mut backups = Vec::new();
            for (k, p) in &mut self.params {
                backups.push((p.shallow_clone(), p.copy()));
                let _ = p.lerp_(&self.buffers[k].0, 1. - 1. / 0.9);
            }
            let result = action();
            for (mut p, original) in backups {
                p.copy_(&original);
            }
            result
        })
    }

    fn clock(&self) -> [f64; 13] {
        [
            1.,
            f64::from(u8::from(self.method == Method::Free)),
            self.total as f64,
            self.n as f64,
            self.cfg.warmup as f64,
            self.cfg.peak_lr,
            0.9,
            0.999,
            1e-8,
            0.01,
            self.b1,
            self.b2,
            self.weight,
        ]
    }
    pub fn save(&self, store: &nn::VarStore, path: &Path) -> Result<()> {
        ensure!(
            self.n > 0 && !path.exists(),
            "Need an updated state and a fresh destination"
        );
        let mut entries = vec![("clock".to_owned(), Tensor::from_slice(&self.clock()))];
        for (k, p) in store.variables() {
            entries.push((format!("train.{k}"), p));
        }
        for (k, (aux, v)) in &self.buffers {
            entries.push((format!("aux.{k}"), aux.shallow_clone()));
            entries.push((format!("var.{k}"), v.shallow_clone()));
        }
        Tensor::write_safetensors(&entries, path)?;
        Ok(())
    }
    pub fn restore(&mut self, store: &nn::VarStore, path: &Path, at: usize) -> Result<()> {
        ensure!(
            self.n == 0 && at > 0 && at <= self.total,
            "Invalid restart step"
        );
        let mut entries: HashMap<String, Tensor> =
            Tensor::read_safetensors(path)?.into_iter().collect();
        let clock = entries.remove("clock").context("Missing optimizer clock")?;
        ensure!(
            clock.size() == [13] && clock.kind() == Kind::Double,
            "Invalid optimizer clock"
        );
        let mut expected = self.clock();
        expected[3] = at as f64;
        for i in 1..=at {
            expected[10] *= 0.9;
            expected[11] *= 0.999;
            if self.method == Method::Free {
                let lr = self.lr(i);
                expected[12] += lr * lr;
            }
        }
        ensure!(
            clock.equal(&Tensor::from_slice(&expected)),
            "Optimizer or averaging history differs"
        );
        let mut take = |key: String, reference: &Tensor| -> Result<Tensor> {
            let value = entries
                .remove(&key)
                .with_context(|| format!("Missing {key}"))?;
            ensure!(
                value.size() == reference.size()
                    && value.kind() == reference.kind()
                    && value.isfinite().all().int64_value(&[]) != 0
                    && (!key.starts_with("var.") || value.min().double_value(&[]) >= 0.),
                "Invalid restart tensor {key}"
            );
            Ok(value)
        };
        let mut prepared = Vec::new();
        for (k, p) in store.variables() {
            let next = take(format!("train.{k}"), &p)?;
            prepared.push((p, next));
        }
        let mut buffers = BTreeMap::new();
        for (k, p) in &self.params {
            buffers.insert(
                k.clone(),
                (take(format!("aux.{k}"), p)?, take(format!("var.{k}"), p)?),
            );
        }
        ensure!(entries.is_empty(), "Unrecognized restart data");
        tch::no_grad(|| {
            for (mut p, next) in prepared {
                p.copy_(&next);
            }
        });
        self.n = at;
        self.b1 = expected[10];
        self.b2 = expected[11];
        self.weight = expected[12];
        self.buffers = buffers;
        Ok(())
    }
}

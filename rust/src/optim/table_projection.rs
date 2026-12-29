//! Right-project one tall gradient, retaining two reduced moments and a compact basis.
use crate::bench::cpu_ms;
use anyhow::{ensure, Result};
use std::time::Instant;
use tch::{Device, Kind, Tensor};

pub const RANK: i64 = 8;
pub const INTERVAL: usize = 16;
const TILE_ROWS: i64 = 1024;

pub fn validate(g: &Tensor, rank: i64) -> Result<()> {
    ensure!(
        g.dim() == 2
            && rank > 0
            && g.size()[0] >= g.size()[1]
            && g.size()[1] >= rank
            && g.kind() == Kind::Float
            && g.device() == Device::Cpu,
        "Expected a tall FP32 CPU matrix and valid rank"
    );
    Ok(())
}

fn right_basis(g: &Tensor, rank: i64) -> Result<(Tensor, Option<f64>)> {
    validate(g, rank)?;
    // LibTorch's thin svd returns V, whereas torch.linalg.svd returns V^T.
    let (_, s, v) = g.f_svd(true, true)?;
    let columns = v.narrow(1, 0, rank);
    let pivots = columns.gather(0, &columns.abs().argmax(0, true), false);
    let signs = pivots.lt(0.).to_kind(Kind::Float) * (-2.) + 1.;
    let basis = (columns * signs).contiguous();
    let energy = s.to_kind(Kind::Double).square();
    let total = energy.sum(Kind::Double).double_value(&[]);
    let fraction = if total > 0. {
        Some(
            energy
                .narrow(0, 0, rank)
                .sum(Kind::Double)
                .double_value(&[])
                / total,
        )
    } else {
        None
    };
    Ok((basis, fraction))
}

#[derive(Debug, Default, Clone, Copy)]
pub struct ProjectionMetrics {
    pub refresh: bool,
    pub decomposition_ms: f64,
    pub decomposition_cpu_ms: f64,
    pub captured: Option<f64>,
}

pub struct ProjectedTable {
    first: Tensor,
    second: Tensor,
    basis: Option<Tensor>,
    rank: i64,
    interval: usize,
    iteration: usize,
    width: i64,
    pub metrics: ProjectionMetrics,
}

impl ProjectedTable {
    pub fn new(p: &Tensor, rank: i64, interval: usize) -> Result<Self> {
        validate(p, rank)?;
        ensure!(interval > 0, "Invalid refresh interval");
        let first = Tensor::zeros([p.size()[0], rank], (Kind::Float, Device::Cpu));
        Ok(Self {
            second: Tensor::zeros_like(&first),
            first,
            basis: None,
            rank,
            interval,
            iteration: 0,
            width: p.size()[1],
            metrics: ProjectionMetrics::default(),
        })
    }
    pub fn sizes(&self) -> (usize, usize, usize) {
        (
            self.first.numel() * 4,
            self.second.numel() * 4,
            self.basis.as_ref().map_or(0, |b| b.numel() * 4),
        )
    }
    pub fn step(
        &mut self,
        param: &mut Tensor,
        gradient: &Tensor,
        scale: f64,
        correction: f64,
        shared: Option<&Tensor>,
    ) -> Result<()> {
        validate(gradient, self.rank)?;
        validate(param, self.rank)?;
        ensure!(
            gradient.size() == param.size()
                && gradient.size()[1] == self.width
                && gradient.size()[0] == self.first.size()[0]
                && correction > 0.,
            "Invalid projected Adam input"
        );
        let refresh = self.iteration.is_multiple_of(self.interval);
        self.metrics = ProjectionMetrics {
            refresh,
            ..Default::default()
        };
        if let Some(basis) = shared {
            ensure!(
                refresh
                    && basis.size() == [gradient.size()[1], self.rank]
                    && basis.kind() == Kind::Float
                    && basis.device() == Device::Cpu
                    && basis.transpose(0, 1).matmul(basis).allclose(
                        &Tensor::eye(self.rank, (Kind::Float, Device::Cpu)),
                        0.,
                        1e-5,
                        false
                    ),
                "Expected a shared orthonormal basis on a refresh step"
            );
            self.basis = Some(basis.contiguous().copy());
        } else if refresh {
            let wall = Instant::now();
            let cpu = cpu_ms()?;
            let (basis, captured) = right_basis(gradient, self.rank)?;
            self.basis = Some(basis);
            self.metrics.decomposition_ms = wall.elapsed().as_secs_f64() * 1000.;
            self.metrics.decomposition_cpu_ms = cpu_ms()? - cpu;
            self.metrics.captured = captured;
        }
        let basis = self.basis.as_ref().expect("First update sets a projection");
        let low = gradient.matmul(basis);
        let _ = self.first.lerp_(&low, 1. - 0.9);
        let _ = self.second.g_mul_scalar_(0.999);
        let _ = self.second.g_add_(&(low.square() * (1. - 0.999)));
        let update = (&self.first / (self.second.sqrt() / correction + 1e-8)) * scale;
        let b = basis.transpose(0, 1);
        for start in (0..param.size()[0]).step_by(TILE_ROWS as usize) {
            let count = TILE_ROWS.min(param.size()[0] - start);
            let _ = param
                .narrow(0, start, count)
                .g_sub_(&update.narrow(0, start, count).matmul(&b));
        }
        self.iteration += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const OPTIONS: (Kind, Device) = (Kind::Float, Device::Cpu);
    #[test]
    fn known_spectrum() -> Result<()> {
        let g = Tensor::from_slice(&[-4f32, 1., -3., -2.]).diag(0);
        let (b, r) = right_basis(&g, 2)?;
        assert!(b.equal(&Tensor::eye(4, OPTIONS).index_select(1, &Tensor::from_slice(&[0i64, 2]))));
        assert!((r.unwrap() - 25. / 30.).abs() < 1e-6);
        Ok(())
    }
    #[test]
    fn shared_update() -> Result<()> {
        let mut p = Tensor::zeros([1029, 2], OPTIONS);
        let g = Tensor::from_slice(&[3f32, 4.]).repeat([1029, 1]);
        let b = Tensor::from_slice(&[0.6f32, 0.8]).reshape([2, 1]);
        let mut opt = ProjectedTable::new(&p, 1, 16)?;
        opt.step(&mut p, &g, 0.01, 0.001f64.sqrt(), Some(&b))?;
        assert!(p.allclose(
            &(-b.transpose(0, 1).repeat([1029, 1]) * 0.001),
            0.,
            1e-9,
            false
        ));
        assert_eq!(opt.sizes(), (4116, 4116, 8));
        assert!(opt.metrics.refresh);
        assert!(opt.step(&mut p, &g, 0.01, 1., Some(&b)).is_err());
        Ok(())
    }
    #[test]
    fn refresh_zero() -> Result<()> {
        let mut p = Tensor::zeros([10, 9], OPTIONS);
        let mut opt = ProjectedTable::new(&p, RANK, INTERVAL)?;
        let mut steps = Vec::new();
        for i in 1..=48 {
            opt.step(&mut p, &Tensor::zeros([10, 9], OPTIONS), 0.001, 1., None)?;
            if opt.metrics.refresh {
                steps.push(i);
            }
            assert!(opt.metrics.captured.is_none());
            assert_eq!(opt.sizes(), (320, 320, 288));
        }
        assert_eq!(steps, vec![1, 17, 33]);
        assert_eq!(p.abs().max().double_value(&[]), 0.);
        Ok(())
    }
}

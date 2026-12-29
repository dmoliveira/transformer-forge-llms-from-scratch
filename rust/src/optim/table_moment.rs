//! One optional approximation for the tied token table's second moment.
use anyhow::{ensure, Result};
use tch::{Device, Kind, Tensor};

const TILE_ROWS: i64 = 1024;
const BETA: f64 = 0.999;

pub enum TableMoment {
    Dense(Tensor),
    Factored { rows: Tensor, columns: Tensor },
}

impl TableMoment {
    pub fn new(param: &Tensor, factored: bool) -> Result<Self> {
        ensure!(
            param.dim() == 2
                && param.numel() > 0
                && param.device() == Device::Cpu
                && param.kind() == Kind::Float,
            "A non-empty CPU FP32 matrix is required"
        );
        let options = (Kind::Float, Device::Cpu);
        Ok(if factored {
            Self::Factored {
                rows: Tensor::zeros([param.size()[0], 1], options),
                columns: Tensor::zeros([1, param.size()[1]], options),
            }
        } else {
            Self::Dense(Tensor::zeros_like(param))
        })
    }

    pub fn nbytes(&self) -> usize {
        let n = match self {
            Self::Dense(d) => d.numel(),
            Self::Factored { rows, columns } => rows.numel() + columns.numel(),
        };
        n * std::mem::size_of::<f32>()
    }

    pub fn update(&mut self, g: &Tensor) {
        let square = g.square();
        match self {
            Self::Dense(v) => {
                let _ = v.g_mul_scalar_(BETA);
                let _ = v.g_add_(&(square * (1. - BETA)));
            }
            Self::Factored { rows, columns } => {
                let _ = rows.g_mul_scalar_(BETA);
                let _ = rows
                    .g_add_(&(square.mean_dim([1i64].as_slice(), true, Kind::Float) * (1. - BETA)));
                let _ = columns.g_mul_scalar_(BETA);
                let _ = columns
                    .g_add_(&(square.mean_dim([0i64].as_slice(), true, Kind::Float) * (1. - BETA)));
            }
        }
    }

    fn tiles(&self, mut consume: impl FnMut(i64, &Tensor)) {
        match self {
            Self::Dense(v) => {
                for i in (0..v.size()[0]).step_by(TILE_ROWS as usize) {
                    consume(i, &v.narrow(0, i, TILE_ROWS.min(v.size()[0] - i)));
                }
            }
            Self::Factored { rows, columns } => {
                let normalized = rows / rows.mean(Kind::Float).clamp_min(f32::MIN_POSITIVE as f64);
                for i in (0..rows.size()[0]).step_by(TILE_ROWS as usize) {
                    let r = normalized.narrow(0, i, TILE_ROWS.min(rows.size()[0] - i));
                    consume(i, &(r * columns));
                }
            }
        }
    }

    pub fn step(&self, param: &mut Tensor, first: &Tensor, scale: f64, correction: f64) {
        self.tiles(|start, second| {
            let n = second.size()[0];
            let denom = second.sqrt() / correction + 1e-8;
            let _ = param
                .narrow(0, start, n)
                .g_sub_(&((first.narrow(0, start, n) / denom) * scale));
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn full(v: &TableMoment) -> Tensor {
        let mut tiles = Vec::new();
        v.tiles(|_, part| tiles.push(part.shallow_clone()));
        Tensor::cat(&tiles, 0)
    }
    #[test]
    fn reconstruct_rank_one_and_zero() -> Result<()> {
        let options = (Kind::Float, Device::Cpu);
        let mut param = Tensor::zeros([1029, 3], options);
        let mut v = TableMoment::new(&param, true)?;
        v.update(&param);
        assert_eq!(full(&v).abs().max().double_value(&[]), 0.);
        let g =
            Tensor::arange(1029, options).view([1029, 1]) * Tensor::from_slice(&[0f32, -0.25, 0.5]);
        v.update(&g);
        assert!(full(&v).allclose(&(g.square() * (1. - BETA)), 1e-5, 1e-9, false));
        assert_eq!(v.nbytes(), (1029 + 3) * 4);
        v.step(&mut param, &g, 0.0001, (1. - BETA).sqrt());
        assert!(param.isfinite().all().int64_value(&[]) > 0);
        assert!(param.double_value(&[1028, 2]) < 0.);
        Ok(())
    }
    #[test]
    fn correlated_rows_differ_from_dense() -> Result<()> {
        let g = Tensor::eye(3, (Kind::Float, Device::Cpu));
        let mut dense = TableMoment::new(&g, false)?;
        let mut factored = TableMoment::new(&g, true)?;
        for x in [&g, &(&g * 2.)] {
            dense.update(x);
            factored.update(x);
        }
        assert_eq!(dense.nbytes(), 9 * 4);
        assert!(full(&factored).allclose(
            &(Tensor::ones_like(&g) * ((BETA + 4.) * (1. - BETA) / 3.)),
            1e-5,
            1e-9,
            false
        ));
        assert!(!full(&factored).allclose(&full(&dense), 1e-5, 1e-9, false));
        Ok(())
    }
}

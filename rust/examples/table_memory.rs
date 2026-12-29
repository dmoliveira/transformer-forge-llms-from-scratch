//! Run the token-table memory calculation without a corpus or a checkpoint.
#[path = "../src/optim/table_moment.rs"]
mod table_moment;
use anyhow::Result;
use table_moment::TableMoment;
use tch::{Device, Kind, Tensor};

fn main() -> Result<()> {
    tch::set_num_threads(1);
    tch::no_grad(|| {
        for factored in [false, true] {
            let shape = [40478, 64];
            let mut weight = Tensor::zeros(shape, (Kind::Float, Device::Cpu));
            let g = Tensor::ones_like(&weight);
            let mut state = TableMoment::new(&weight, factored)?;
            state.update(&g);
            state.step(&mut weight, &(&g * 0.1), 0.001 / 0.1, (1f64 - 0.999).sqrt());
            println!(
                "{} second moment = {} bytes, first weight after step = {:.8}",
                if factored { "factored" } else { "dense" },
                state.nbytes(),
                weight.double_value(&[0, 0])
            );
        }
        Ok(())
    })
}

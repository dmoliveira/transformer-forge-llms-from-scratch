//! Exercise the native runtime on small CPU fixtures without network or model downloads.
use super::{aligned_adam::AlignedAdam, model::Cache, plan, Config, Decoder};
use anyhow::Result;
use std::fs;
use tch::{nn, Device, Kind, Tensor};

fn small() -> Config {
    let mut cfg: Config =
        serde_json::from_str(include_str!("../../configs/gpt1-smoke.json")).unwrap();
    cfg.context = 6;
    cfg.width = 16;
    cfg.batch_size = 2;
    cfg.dropout = 0.0;
    cfg.validate().unwrap();
    cfg
}

#[test]
fn caching_preserves_batched_logits_across_eviction() {
    tch::set_num_threads(1);
    let _guard = tch::no_grad_guard();
    let inputs = Tensor::arange(20, (Kind::Int64, Device::Cpu)).view([2, 10]);
    for (arch, rotary, passes) in [
        ("gpt1", false, 1),
        ("gpt1", true, 2),
        ("gpt2", false, 1),
        ("gpt2", true, 1),
        ("gpt2", true, 2),
    ] {
        let mut cfg = small();
        cfg.architecture = arch.to_owned();
        cfg.rotary = rotary;
        cfg.passes = passes;
        let vs = nn::VarStore::new(Device::Cpu);
        let model = Decoder::new(vs.root(), &cfg);
        let mut cache = Cache::new();
        for length in 2..=10 {
            let ids = inputs.narrow(1, 0, length);
            let reference = model.next_logits(&ids, None);
            let output = model.next_logits(&ids, Some(&mut cache));
            assert!(
                output.allclose(&reference, 1e-5, 1e-5, false),
                "{arch} at {length}"
            );
            if length <= cfg.context {
                assert_eq!(cache.len(), passes * cfg.layers);
            } else {
                assert!(cache.is_empty());
            }
        }
    }
}

#[test]
fn plan_requires_both_splits_exact_lengths_and_valid_ids() -> Result<()> {
    let cfg = small();
    let root = std::env::temp_dir().join(format!("forge-plan-test-{}", std::process::id()));
    fs::create_dir(&root)?;
    let path = root.join("plan.safetensors");
    let write = |last, kind| -> Result<()> {
        let train = Tensor::zeros([3, 2, 7], (kind, Device::Cpu));
        let val = Tensor::full([2, 7], last, (Kind::Int64, Device::Cpu));
        Tensor::write_safetensors(&[("train", train), ("validation", val)], &path)?;
        Ok(())
    };
    write(cfg.vocab_size - 1, Kind::Int64)?;
    let (train, validation) = plan::load(&path, &cfg, Some(3), 2)?;
    assert_eq!(train.size(), [3, 2, 7]);
    assert_eq!(validation.int64_value(&[1, 6]), cfg.vocab_size - 1);
    assert!(plan::load(&path, &cfg, None, 2).is_err());
    assert!(plan::load(&path, &cfg, Some(3), 1).is_err());
    assert!(plan::load(&path, &cfg, Some(4), 2).is_err());
    for (id, kind) in [
        (0, Kind::Float),
        (-1, Kind::Int64),
        (cfg.vocab_size, Kind::Int64),
    ] {
        write(id, kind)?;
        assert!(plan::load(&path, &cfg, Some(3), 2).is_err());
    }
    Tensor::write_safetensors(&[("train", train)], &path)?;
    assert!(plan::load(&path, &cfg, Some(3), 2).is_err());
    fs::remove_file(&path)?;
    fs::remove_dir(&root)?;
    Ok(())
}

#[test]
fn aligned_adam_checks_gradients_before_writing() -> Result<()> {
    let vs = nn::VarStore::new(Device::Cpu);
    assert!(AlignedAdam::new(&vs).is_err());
    let w = vs.root().var("w", &[1], nn::Init::Const(2.0));
    let unused = vs.root().var("unused", &[1], nn::Init::Const(3.0));
    let mut adam = AlignedAdam::new(&vs)?;
    assert!(adam.step(0.1).is_err());
    for expected in [1.9, 1.8] {
        adam.zero_grad();
        w.square().sum(Kind::Float).backward();
        adam.step(0.1)?;
        assert!((w.double_value(&[0]) - expected).abs() < 1e-5);
    }
    adam.zero_grad();
    let last = w.double_value(&[0]);
    (&w * f64::NAN).sum(Kind::Float).backward();
    assert!(adam.step(0.1).is_err());
    assert_eq!(w.double_value(&[0]), last);
    assert_eq!(unused.double_value(&[0]), 3.0);
    Ok(())
}

#[test]
fn table_updates_match_dense_and_count_live_moments() -> Result<()> {
    fn simulate(factored: Option<bool>) -> Result<(Tensor, Tensor, (usize, usize))> {
        let vs = nn::VarStore::new(Device::Cpu);
        let root = vs.root();
        assert!(AlignedAdam::with_table(&vs, true).is_err());
        let w = (&root / "tokens").var("weight", &[1030, 5], nn::Init::Const(0.5));
        let b = root.var("bias", &[5], nn::Init::Const(-0.5));
        let _unused = root.var("positions", &[8, 5], nn::Init::Const(0.));
        let mut optimizer = match factored {
            None => AlignedAdam::new(&vs)?,
            Some(flag) => AlignedAdam::with_table(&vs, flag)?,
        };
        assert_eq!(optimizer.state_bytes(), (0, 0));
        let weights = Tensor::arange(5150, (Kind::Float, Device::Cpu)).view([1030, 5]);
        for _ in 0..4 {
            optimizer.zero_grad();
            ((&w * &weights).sum(Kind::Float) + b.sum(Kind::Float)).backward();
            optimizer.step(0.0005)?;
        }
        Ok((w, b, optimizer.state_bytes()))
    }
    let (w, b, _) = simulate(None)?;
    let (wd, bd, dense) = simulate(Some(false))?;
    let (wf, _, factored) = simulate(Some(true))?;
    assert_eq!(dense, ((5150 + 5) * 8, 5150 * 4));
    assert_eq!(factored, ((5150 + 10 + 1030 + 5) * 4, (1030 + 5) * 4));
    assert!(w.equal(&wd) && b.equal(&bd));
    assert!(!w.equal(&wf));
    Ok(())
}

#[test]
fn projected_counts_only_live_estimates_and_refreshes() -> Result<()> {
    let vs = nn::VarStore::new(Device::Cpu);
    assert!(AlignedAdam::projected(&vs).is_err());
    let root = vs.root();
    let w = (&root / "tokens").var("weight", &[11, 9], nn::Init::Const(1.0));
    let b = root.var("bias", &[9], nn::Init::Const(0.));
    let _unused = root.var("positions", &[4, 9], nn::Init::Const(0.));
    let mut opt = AlignedAdam::projected(&vs)?;
    assert_eq!(opt.state_bytes(), (0, 0));
    for step in 1..=17 {
        opt.zero_grad();
        (w.square().sum(Kind::Float) + b.sum(Kind::Float)).backward();
        opt.step(0.001)?;
        assert_eq!(
            opt.state_bytes(),
            ((2 * 11 * 8 + 9 * 8 + 2 * 9) * 4, 11 * 8 * 4)
        );
        let (first, basis, metrics) = opt.projection_metrics().unwrap();
        assert_eq!((first, basis), (11 * 8 * 4, 9 * 8 * 4));
        assert_eq!(metrics.refresh, step == 1 || step == 17);
        assert_eq!(metrics.captured.is_some(), metrics.refresh);
    }
    assert!(w.double_value(&[0, 0]) < 1.);
    assert!(b.double_value(&[0]) < 0.);
    Ok(())
}

#[test]
fn low_rank_qv_merges_without_changing_keys() -> Result<()> {
    tch::set_num_threads(1);
    let _guard = tch::no_grad_guard();
    let store = nn::VarStore::new(Device::Cpu);
    let d = 8;
    let x = Tensor::randn([2, 5, d], (Kind::Float, Device::Cpu));
    for low in [true, false] {
        let branch =
            super::adapt::Update::new(store.root() / if low { "low" } else { "dense" }, d, low);
        let mut w = Tensor::randn([3 * d, d], (Kind::Float, Device::Cpu));
        let orig = w.copy();
        let packed = x.linear(&w, None::<&Tensor>);
        assert!(branch.project(&x, &packed).equal(&packed));
        for (_, mut p) in store.variables() {
            let _ = p.normal_(0., 0.2);
        }
        let result = branch.project(&x, &packed);
        assert!(result.narrow(2, d, d).equal(&packed.narrow(2, d, d)));
        branch.merge(&mut w);
        assert!(w.narrow(0, d, d).equal(&orig.narrow(0, d, d)));
        assert!(!orig.equal(&w));
        assert!(result.allclose(&x.linear(&w, None::<&Tensor>), 1e-5, 1e-5, false));
    }
    Ok(())
}

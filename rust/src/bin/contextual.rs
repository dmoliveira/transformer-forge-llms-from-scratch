//! Contextual calibration on the same binary margins used by Python.
use std::hint::black_box;
use std::time::Instant;

fn log_sigmoid(x: f64) -> f64 {
    x.min(0.0) - (-x.abs()).exp().ln_1p()
}

fn log_sum(logs: &[f64]) -> f64 {
    let peak = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    peak + logs.iter().map(|x| (x - peak).exp()).sum::<f64>().ln()
}

fn offset(neutral: &[f64]) -> f64 {
    assert!(!neutral.is_empty() && neutral.iter().all(|m| m.is_finite()));
    if neutral.iter().all(|&v| v == neutral[0]) {
        return neutral[0];
    }
    let yes = neutral.iter().map(|&x| log_sigmoid(x)).collect::<Vec<_>>();
    let no = neutral.iter().map(|&x| log_sigmoid(-x)).collect::<Vec<_>>();
    log_sum(&yes) - log_sum(&no)
}

fn apply(margins: &[f64], shift: f64, swap: bool) -> Vec<f64> {
    let direction = if swap { -1.0 } else { 1.0 };
    let results: Vec<_> = margins.iter().map(|m| direction * (m - shift)).collect();
    assert!(!results.is_empty() && results.iter().all(|m| m.is_finite()));
    results
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 5 || !matches!(args[2].as_str(), "0" | "1") {
        return Err("Expected data, swap (0 or 1), warm-up and repetitions".into());
    }
    let values = std::fs::read_to_string(&args[1])?
        .split_whitespace()
        .map(str::parse::<f64>)
        .collect::<Result<Vec<_>, _>>()?;
    let swap = args[2] == "1";
    let warm: usize = args[3].parse()?;
    let repeats: usize = args[4].parse()?;
    if values.len() <= 3 || repeats == 0 {
        return Err("Missing neutral or test scores, or no repetitions".into());
    }
    let shift = offset(&values[..3]);
    let mut corrected = vec![];
    let mut ms = vec![];
    for i in 0..warm.checked_add(repeats).ok_or("bad repetitions")? {
        let timer = Instant::now();
        let result = black_box(apply(black_box(&values[3..]), shift, swap));
        let elapsed = timer.elapsed().as_secs_f64() * 1000.0;
        if i >= warm {
            ms.push(elapsed);
        }
        corrected = result;
    }
    println!(r#"{{"offset":{shift:?},"corrected":{corrected:?},"ms":{ms:?}}}"#);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probability_pooling_and_ties() {
        let v = offset(&[0., 0., 3f64.ln()]);
        assert!((v - (7f64 / 5.).ln()).abs() < 1e-14);
        assert_eq!(apply(&[-2., 1., 2.], 1., true), [3., 0., -1.]);
    }

    #[test]
    fn extreme_values() {
        assert_eq!(offset(&[-900., 0., 900.]), 0.);
        assert_eq!(offset(&[-5000.; 3]), -5000.);
        assert!(offset(&[900., 905., 910.]).is_finite());
    }

    #[test]
    #[should_panic]
    fn reject_nan() {
        offset(&[f64::NAN]);
    }
}

//! Estimate a preference from unlabeled logits or subtract a single locked offset.
use std::hint::black_box;
use std::time::Instant;

fn log_mass(values: &[f64], sign: f64) -> f64 {
    // Stable sum of probabilities in log space, including strongly negative margins.
    let logits: Vec<f64> = values
        .iter()
        .map(|x| {
            let m = sign * x;
            m.min(0.0) - (-m.abs()).exp().ln_1p()
        })
        .collect();
    let peak = logits.iter().fold(f64::NEG_INFINITY, |a, &x| a.max(x));
    peak + logits.iter().map(|x| (x - peak).exp()).sum::<f64>().ln()
}

fn evaluate(values: &[f64], fit: bool) -> Vec<f64> {
    if fit {
        if values.iter().all(|&x| x == values[0]) {
            return vec![values[0]];
        }
        vec![log_mass(values, 1.) - log_mass(values, -1.)]
    } else {
        values[1..].iter().map(|m| m - values[0]).collect()
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 5 || !matches!(args[1].as_str(), "fit" | "apply") {
        return Err("Expected mode, bank file, warm-up count and repetitions".into());
    }
    let fit = args[1] == "fit";
    let warm = args[3].parse::<usize>()?;
    let repeats = args[4].parse::<usize>()?;
    if repeats == 0 {
        return Err("No repetitions".into());
    }
    for line in std::fs::read_to_string(&args[2])?.lines() {
        let values = line
            .split_whitespace()
            .map(str::parse::<f64>)
            .collect::<Result<Vec<_>, _>>()?;
        if values.is_empty() || (!fit && values.len() < 2) || values.iter().any(|x| !x.is_finite())
        {
            return Err("Invalid score bank".into());
        }
        let mut ns = vec![];
        let mut out = vec![];
        for i in 0..warm.checked_add(repeats).ok_or("Too many repetitions")? {
            let start = Instant::now();
            let scores = black_box(evaluate(black_box(&values), fit));
            let elapsed = start.elapsed().as_nanos();
            if i >= warm {
                ns.push(elapsed);
            }
            out = scores;
        }
        println!(r#"{{"values":{out:?},"ns":{ns:?}}}"#);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prefer_probability_mean() {
        let value = evaluate(&[0., 0., 3f64.ln()], true)[0];
        assert!((value - (7f64 / 5.).ln()).abs() < 1e-14);
    }
    #[test]
    fn subtract_locked_value() {
        assert_eq!(evaluate(&[0.4, 0.4, 1.4], false)[0], 0.);
        assert_eq!(evaluate(&[-1200., 0., 1200.], true)[0], 0.);
    }
}

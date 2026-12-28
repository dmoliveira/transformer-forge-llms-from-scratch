//! Fit and apply a positive temperature to frozen binary scores.
//! This executable also builds with rustc alone. No model or tensor runtime is needed.
use std::{env, error::Error, fs, hint::black_box, time::Instant};

type Row = (f64, bool);
type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn sigmoid(z: f64) -> f64 {
    let e = (-z.abs()).exp();
    if z >= 0.0 {
        1.0 / (1.0 + e)
    } else {
        e / (1.0 + e)
    }
}

fn fit(rows: &[Row], mut lo: f64, mut hi: f64, count: usize) -> Result<(f64, usize)> {
    if rows.is_empty()
        || rows.iter().any(|(m, _)| !m.is_finite())
        || !(0.0 < lo && lo <= 1.0 && hi >= 1.0 && hi.is_finite())
        || count == 0
    {
        return Err("Invalid margins or inverse temperature search bounds".into());
    }
    if rows.iter().all(|(m, _)| *m == 0.0) {
        return Ok((1.0, 0));
    }
    let gradient = |b: f64| {
        rows.iter().fold(0.0, |sum, &(margin, yes)| {
            let signed = if yes { margin } else { -margin };
            sum - signed * sigmoid(-b * signed)
        })
    };
    if gradient(lo) >= 0.0 {
        return Ok((lo, 0));
    }
    if gradient(hi) <= 0.0 {
        return Ok((hi, 0));
    }
    for _ in 0..count {
        let mid = (lo + hi) / 2.0;
        if gradient(mid) < 0.0 {
            lo = mid
        } else {
            hi = mid
        }
    }
    Ok(((lo + hi) / 2.0, count))
}

fn transform(rows: &[Row], inverse: f64) -> Result<Vec<[f64; 3]>> {
    if !inverse.is_finite() || inverse <= 0.0 {
        return Err("Expected positive inverse temperature".into());
    }
    rows.iter()
        .map(|&(margin, yes)| {
            let z = margin * inverse;
            if !z.is_finite() {
                return Err("Unrepresentable scaled margin".into());
            }
            let probability = sigmoid(z);
            let loss = (if yes { -z } else { z }).max(0.) + (-z.abs()).exp().ln_1p();
            let error = probability - if yes { 1.0 } else { 0.0 };
            Ok([probability, loss, error * error])
        })
        .collect()
}

fn read_rows(text: &str) -> Result<Vec<Row>> {
    let mut rows = Vec::new();
    for line in text.lines() {
        let cols: Vec<_> = line.split_whitespace().collect();
        if cols.len() != 2 {
            return Err("Expected a margin and binary label".into());
        }
        let m: f64 = cols[0].parse()?;
        if !m.is_finite() {
            return Err("Nonfinite margin".into());
        }
        let y = match cols[1] {
            "0" => false,
            "1" => true,
            _ => return Err("Labels must be 0 or 1".into()),
        };
        rows.push((m, y));
    }
    if rows.is_empty() {
        return Err("Empty data".into());
    }
    Ok(rows)
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    if args.len() != 6 {
        return Err("Use fit FILE LOW HIGH STEPS or apply FILE INVERSE WARMUPS REPEATS".into());
    }
    let rows = read_rows(&fs::read_to_string(&args[2])?)?;
    let x: f64 = args[3].parse()?;
    let count: usize = args[5].parse()?;
    match args[1].as_str() {
        "fit" => {
            let hi: f64 = args[4].parse()?;
            let now = Instant::now();
            let (inverse, steps) = fit(&rows, x, hi, count)?;
            let ms = now.elapsed().as_secs_f64() * 1000.0;
            println!(r#"{{"inverse":{inverse:?},"steps":{steps},"fit_ms":{ms:?}}}"#);
        }
        "apply" => {
            let warm: usize = args[4].parse()?;
            if count == 0 {
                return Err("No measurements".into());
            }
            let mut samples = Vec::new();
            let mut values = Vec::new();
            for i in 0..warm.checked_add(count).ok_or("Too many measurements")? {
                let start = Instant::now();
                values = black_box(transform(black_box(&rows), black_box(x))?);
                let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                if i >= warm {
                    samples.push(elapsed)
                }
            }
            // All values are finite arrays of f64, whose debug representation is JSON.
            println!(r#"{{"values":{values:?},"latency_ms":{samples:?}}}"#);
        }
        _ => return Err("Unknown calibration action".into()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounds_and_ties() {
        let fit_one = |r: &[Row]| fit(r, 0.01, 100.0, 64).unwrap();
        assert_eq!(fit_one(&[(0., true)]), (1., 0));
        assert_eq!(fit_one(&[(2., true), (-1., false)]), (100., 0));
        assert_eq!(fit_one(&[(2., false), (-1., true)]), (0.01, 0));
        let interior = fit_one(&[(1., true), (1., true), (1., true), (1., false)]);
        assert!((interior.0 - 3.0f64.ln()).abs() < 1e-12);
        assert_eq!(interior.1, 64);
    }
    #[test]
    fn extreme_scores_stay_finite() {
        let result = transform(&[(-1000., true), (0., true), (1000., false)], 10.).unwrap();
        assert_eq!(result[0], [0., 10000., 1.]);
        assert_eq!(result[1], [0.5, std::f64::consts::LN_2, 0.25]);
        assert_eq!(result[2], [1., 10000., 1.]);
        assert!(transform(&[(1., true)], 0.).is_err());
    }
    #[test]
    fn rejects_bad_input() {
        for bad in ["", "0 2", "1", "NaN 1", "0 1 2"] {
            assert!(read_rows(bad).is_err());
        }
        assert_eq!(
            read_rows("0 1\n-0.5 0\n").unwrap(),
            vec![(0., true), (-0.5, false)]
        );
    }
}

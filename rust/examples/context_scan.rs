//! Exact 29-token matches. Compile with rustc --edition=2021 -O.
use std::{collections::HashMap, env, fmt::Write, fs, time::Instant};
const WIDTH: usize = 29;
const WINDOW: usize = 129;
const STRIDE: usize = WINDOW - WIDTH + 1;
type Index<'a> = HashMap<&'a [u8], u8>;

fn take<'a>(data: &mut &'a [u8], n: usize) -> &'a [u8] {
    let (head, rest) = data.split_at(n);
    *data = rest;
    head
}

fn number(data: &mut &[u8]) -> usize {
    let n = u32::from_le_bytes(take(data, 4).try_into().unwrap()) as usize;
    assert!((1..=10_000_000).contains(&n));
    n
}

fn unpack(mut data: &[u8]) -> Vec<Vec<&[u8]>> {
    assert_eq!(take(&mut data, 4), b"CTX1");
    let groups = (0..13)
        .map(|_| {
            (0..number(&mut data))
                .map(|_| {
                    let n = number(&mut data);
                    take(&mut data, n * 2)
                })
                .collect()
        })
        .collect();
    assert!(data.is_empty());
    groups
}

fn build<'a>(rows: &[Vec<&'a [u8]>]) -> Index<'a> {
    assert_eq!(rows.len(), 4);
    let mut index = Index::new();
    for (i, group) in rows.iter().enumerate() {
        for row in group {
            for key in row.windows(WIDTH * 2).step_by(2) {
                *index.entry(key).or_insert(0) |= 1 << i;
            }
        }
    }
    index
}

fn direct(row: &[u8], index: &Index) -> Vec<u8> {
    row.windows(WINDOW * 2)
        .step_by(2)
        .map(|window| {
            window
                .windows(WIDTH * 2)
                .step_by(2)
                .fold(0u8, |mask, key| mask | index.get(key).copied().unwrap_or(0))
        })
        .collect()
}

fn rolling(row: &[u8], index: &Index) -> Vec<u8> {
    if row.len() < WINDOW * 2 {
        return vec![];
    }
    let mut out = Vec::with_capacity(row.len() / 2 + 1 - WINDOW);
    // Store position + 1 so zero always means absent.
    let mut last = [0usize; 4];
    for (i, key) in row.windows(WIDTH * 2).step_by(2).enumerate() {
        let mut hits = index.get(key).copied().unwrap_or(0);
        while hits != 0 {
            last[hits.trailing_zeros() as usize] = i + 1;
            hits &= hits - 1;
        }
        if i + 1 >= STRIDE {
            let begin = i + 1 - STRIDE;
            let mut mask = 0;
            for (j, seen) in last.iter().enumerate() {
                if *seen > begin {
                    mask |= 1 << j;
                }
            }
            out.push(mask);
        }
    }
    out
}

fn main() {
    let args: Vec<_> = env::args().collect();
    let run = match args[1].as_str() {
        "direct" => direct,
        "rolling" => rolling,
        _ => panic!("Specify direct or rolling"),
    };
    let data = fs::read(&args[2]).unwrap();
    let groups = unpack(&data);
    let start = Instant::now();
    let index = build(&groups[..4]);
    println!("{} {}", start.elapsed().as_nanos(), index.len());
    for records in &groups[4..] {
        let start = Instant::now();
        let masks: Vec<u8> = records.iter().flat_map(|row| run(row, &index)).collect();
        let elapsed = start.elapsed().as_nanos();
        let mut hex = String::with_capacity(masks.len() * 2);
        for x in masks {
            write!(&mut hex, "{x:02x}").unwrap();
        }
        println!("{} {}", elapsed, if hex.is_empty() { "-" } else { &hex });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn explicit_ranges() {
        let input: Vec<u8> = (0..360u16).flat_map(u16::to_le_bytes).collect();
        let span = |i: usize| &input[2 * i..2 * (i + WIDTH)];
        let index = build(&[
            vec![span(0)],
            vec![span(100)],
            vec![span(101)],
            vec![span(101), span(331)],
        ]);
        let masks = rolling(&input, &index);
        assert_eq!(masks, direct(&input, &index));
        assert_eq!(masks[0], 3);
        assert_eq!(masks[1], 14);
        assert_eq!(masks[101], 12);
        assert_eq!(masks[102], 0);
        assert_eq!(*masks.last().unwrap(), 8);
        assert!(rolling(&input[..256], &index).is_empty());
    }
    #[test]
    fn boundaries_and_repetitions() {
        for len in [28usize, 29, 128, 129, 130, 229, 230, 400] {
            let data = vec![0u8; 2 * len];
            let index = build(&[vec![&data], vec![&data], vec![&data], vec![&data]]);
            let expect = vec![15u8; len.saturating_sub(128)];
            assert_eq!(direct(&data, &index), expect);
            assert_eq!(rolling(&data, &index), expect);
        }
    }
}

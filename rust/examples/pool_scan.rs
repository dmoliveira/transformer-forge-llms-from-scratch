//! Exact matches only. Hash maps retain the actual bytes to resolve collisions.
use std::{
    collections::HashMap,
    env,
    fs::{self, OpenOptions},
    io::{BufWriter, Write},
    time::Instant,
};
const WIDTH: usize = 29;
const STEP: usize = 16;
const ANCHOR: usize = WIDTH - STEP + 1;
type Index<'a> = HashMap<&'a [u8], u32>;
type Anchors<'a> = HashMap<&'a [u8], u16>;

fn prepare(raw: &[u8], fast: bool) -> (Index<'_>, Anchors<'_>) {
    assert!(!raw.is_empty() && raw.len() % (WIDTH * 2) == 0);
    let mut keys = Index::new();
    let mut masks = Anchors::new();
    for (i, key) in raw.chunks_exact(WIDTH * 2).enumerate() {
        assert!(keys.insert(key, u32::try_from(i).unwrap()).is_none());
        if fast {
            for k in 0..STEP {
                *masks.entry(&key[k * 2..(k + ANCHOR) * 2]).or_default() |= 1u16 << k;
            }
        }
    }
    (keys, masks)
}

fn scan(seq: &[u8], keys: &Index<'_>, masks: &Anchors<'_>, mut emit: impl FnMut(u32, u32)) {
    let len = seq.len() / 2;
    if len < WIDTH {
        return;
    }
    let mut verify = |start: usize| {
        if let Some(&id) = keys.get(&seq[start * 2..(start + WIDTH) * 2]) {
            emit(start as u32, id)
        }
    };
    if masks.is_empty() {
        for start in 0..=len - WIDTH {
            verify(start);
        }
    } else {
        for block in (0..=len - WIDTH).step_by(STEP) {
            let word = &seq[(block + STEP - 1) * 2..(block + WIDTH) * 2];
            if let Some(&flags) = masks.get(word) {
                // Report starts in ascending order, including a short final block.
                let mut pending = flags.reverse_bits();
                while pending != 0 {
                    let start = block + pending.trailing_zeros() as usize;
                    if start > len - WIDTH {
                        break;
                    }
                    verify(start);
                    pending &= pending - 1;
                }
            }
        }
    }
}

fn records(mut file: &[u8]) -> Vec<&[u8]> {
    let mut records = Vec::new();
    while !file.is_empty() {
        let n = u32::from_le_bytes(file[..4].try_into().unwrap());
        assert!(n > 0 && n < u32::MAX);
        let end = 4 + n as usize * 2;
        records.push(&file[4..end]);
        file = &file[end..];
    }
    assert!(!records.is_empty());
    records
}

fn main() {
    let args: Vec<_> = env::args().skip(1).collect();
    assert_eq!(args.len(), 4);
    let fast = match args[0].as_str() {
        "anchored" => true,
        "direct" => false,
        _ => panic!("Invalid method"),
    };
    let raw = fs::read(&args[1]).unwrap();
    let file = fs::read(&args[2]).unwrap();
    let streams = records(&file);
    let before = Instant::now();
    let (keys, masks) = prepare(&raw, fast);
    let init = before.elapsed().as_nanos();
    let mut out = BufWriter::new(
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&args[3])
            .unwrap(),
    );
    let mut count = 0usize;
    let begin = Instant::now();
    for seq in &streams {
        scan(seq, &keys, &masks, |i, k| {
            out.write_all(&i.to_le_bytes()).unwrap();
            out.write_all(&k.to_le_bytes()).unwrap();
            count += 1;
        });
        out.write_all(&u32::MAX.to_le_bytes()).unwrap();
        out.write_all(&((seq.len() / 2) as u32).to_le_bytes())
            .unwrap();
    }
    out.flush().unwrap();
    println!(
        "{} {} {} {} {} {}",
        init,
        begin.elapsed().as_nanos(),
        keys.len(),
        masks.len(),
        streams.len(),
        count
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_phases_and_ends() {
        let raw: Vec<u8> = (1..=WIDTH as u16).flat_map(u16::to_le_bytes).collect();
        let (keys, masks) = prepare(&raw, true);
        for start in 0..=2 * STEP {
            for tail in 0..=STEP {
                let mut data = vec![0u8; 2 * start];
                data.extend(&raw);
                data.resize(data.len() + 2 * tail, 0);
                for m in [&masks, &Anchors::new()] {
                    let mut out = Vec::new();
                    scan(&data, &keys, m, |i, k| out.push((i, k)));
                    assert_eq!(out, [(start as u32, 0)]);
                    let mut bad = data.clone();
                    bad[2 * start] ^= 255;
                    scan(&bad, &keys, m, |_, _| panic!("false positive"));
                }
            }
        }
    }
    #[test]
    fn repetitions() {
        let (keys, masks) = prepare(&[1; WIDTH * 2], true);
        let mut seen = Vec::new();
        scan(&[1; 188], &keys, &masks, |i, k| seen.push((i, k)));
        assert_eq!(
            seen,
            (0..=94 - WIDTH as u32).map(|i| (i, 0)).collect::<Vec<_>>()
        );
    }
    #[test]
    #[should_panic]
    fn short_file() {
        records(&[1, 0, 0, 0, 3]);
    }
}

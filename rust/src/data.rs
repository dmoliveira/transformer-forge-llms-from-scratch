use anyhow::{ensure, Result};
use memmap2::Mmap;
use std::{fs, path::Path};
use tch::{Device, Kind, Tensor};

pub struct Windows {
    shards: Vec<Mmap>,
    ends: Vec<usize>,
    pub size: usize,
    width: usize,
}

impl Windows {
    pub fn open(root: &Path, sources: &[String], split: &str, context: usize) -> Result<Self> {
        let mut data = Self {
            shards: Vec::new(),
            ends: Vec::new(),
            size: 0,
            width: context + 1,
        };
        for source in sources {
            let folder = root.join("packed").join(source);
            let mut paths = fs::read_dir(folder)?
                .map(|entry| entry.map(|e| e.path()))
                .collect::<std::io::Result<Vec<_>>>()?;
            paths.sort();
            let before = data.size;
            for path in paths {
                if !path.join("manifest.json").is_file() {
                    continue;
                }
                let file = fs::File::open(path.join(format!("{split}.bin")))?;
                let bytes = file.metadata()?.len() as usize;
                ensure!(bytes.is_multiple_of(2), "Invalid uint16 shard");
                if bytes / 2 <= context {
                    continue;
                }
                // The packer publishes immutable shards by renaming a completed directory.
                // Do not truncate or replace a mapped shard during training.
                data.shards.push(unsafe { Mmap::map(&file)? });
                data.size += bytes / 2 - context;
                data.ends.push(data.size);
            }
            ensure!(data.size > before, "No usable {split} data for {source}");
        }
        Ok(data)
    }

    pub fn batch(&self, size: usize, device: Device, fixed: bool) -> Result<Tensor> {
        let starts = if fixed {
            (0..size).map(|i| (i * self.size / size) as i64).collect()
        } else {
            Vec::<i64>::try_from(Tensor::randint(
                self.size as i64,
                [size as i64],
                (Kind::Int64, Device::Cpu),
            ))?
        };
        let mut ids = Vec::with_capacity(size * self.width);
        for index in starts {
            let index = index as usize;
            let shard = self.ends.partition_point(|&end| end <= index);
            let offset = if shard == 0 { 0 } else { self.ends[shard - 1] };
            let start = (index - offset) * 2;
            let bytes = &self.shards[shard][start..start + 2 * self.width];
            ids.extend(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&pair| i64::from(u16::from_le_bytes(pair))),
            );
        }
        Ok(Tensor::from_slice(&ids)
            .view([size as i64, self.width as i64])
            .to_device(device))
    }
}

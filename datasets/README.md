# Pretraining datasets

The [catalog](catalog.json) pins the source revisions and file prefixes. The [dataset guide](../docs/data.html) describes each corpus. Only the catalog and this guide belong in Git.

| Source | Training shards | Upstream card | Terms per card |
| --- | ---: | --- | --- |
| tinystories | 4 | [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) | CDLA-Sharing-1.0 |
| books | 812 | [English-PD](https://huggingface.co/datasets/PleIAs/English-PD) | Public domain per provider |
| wiki | 41 | [English Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | CC BY-SA 3.0 / GFDL |
| edu | 14 | [FineWeb-Edu sample](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | ODC-By 1.0 |
| fineweb | 2,410 | [FineWeb-Edu full](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | ODC-By 1.0 |

Check the source cards and preserve attribution when sharing derivatives. The web sources overlap. OCR errors, repeated passages and automated text can affect model quality. The document hash split keeps identical stripped texts together within sources without official splits. It does not remove near-duplicates or screen evaluation benchmarks.

## Storage and preparation

```sh
export FORGE_DATA=/path/to/storage
python -m gpt.prepare tinystories --all
python -m gpt.prepare books --shards 1
python -m gpt.prepare wiki --shards 1
python -m gpt.prepare edu --shards 1
```

The default root is `datasets/`. For Rust, pass `--root "$FORGE_DATA"` after `train`. The default fetches one training shard and any official validation shards. `--all` selects every shard in the named collection. Use `--discard-raw` to keep only the packed data for newly downloaded files. Completed shards can be reused when restarting preparation.

- `tokenizer.json` contains the pinned GPT-1 BPE vocabulary and merge rules.
- `raw/<source>/` holds SHA-256-checked upstream Parquet files.
- `packed/<source>/<shard>/` holds `train.bin`, `validation.bin` and a manifest with the source revision, checksums, token counts and document counts.

Each token occupies two bytes in little-endian order. Training selects starts uniformly across the chosen shards, weighted by each shard's number of valid starts. The window includes one extra target token. The first input predicts the second token, and the final input predicts the extra token. Each shard is immutable after publication. Keep the data directory fixed for reproducible runs.

### Bounded four-source experiment

Run `python -m gpt.mix` after preparing TinyStories and Wikipedia. The first English-PD and FineWeb-Edu Parquet shards require about 2.65 GB of downloads. The packer verifies their pinned checksums, caps text per document at 32,000 characters and 6,144 IDs, skips short and duplicate excerpts and holds out every third eligible document until it has 256. The remaining text supplies up to two million training IDs per source. TinyStories and Wikipedia use the first two million training IDs and existing validation partitions. We exclude the documents intersecting the historical 32 TinyStories validation windows.

The snapshot keeps the first 64 IDs of each of 256 eligible held-out documents per source, plus a separator. The benchmark splits these into 128 validation and 128 test documents. For each test document it evaluates the first 32 next-token targets. This is a bounded prefix sample. It can overrepresent titles and introductions. Cross-corpus near-duplicates are possible.

### Extended pool for paired-004

Run `python -m gpt.mix --output runs/mix-extended --budget 3000000` after preparing the bounded snapshot above. The first three million training IDs per source expand the available pool by 50%. Held-out files in the two snapshots were byte-identical. Compare them with `cmp runs/mix-balanced/packed/wiki/sample/validation.bin runs/mix-extended/packed/wiki/sample/validation.bin` and repeat for tinystories, books and edu. Report training targets separately from pool size. The shared GPT-1 BPE keeps evaluation IDs comparable across architectures.

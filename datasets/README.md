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

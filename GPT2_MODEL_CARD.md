---
language: [en]
pipeline_tag: text-generation
datasets:
- roneneldan/TinyStories
- wikimedia/wikipedia
- PleIAs/English-PD
- HuggingFaceFW/fineweb-edu
tags:
- gpt-2
- educational
- rust
- pytorch
- safetensors
- from-scratch
---

![Transformer Forge](docs/assets/forge.png)

# 🔥 Transformer Forge · GPT-2 Mini

[Python and Rust source](https://github.com/dmoliveira/transformer-forge-llms-from-scratch) · [Architecture](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/#gpt2) · [Interactive comparison](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks.html?experiment=paired-004) · [Download metrics and configs](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/paired-004.json?download=true)

**A small decoder for studying normalization and residual initialization.** These are the standard GPT-2-style control runs and their rotary-position variants, published so you can follow the code and compare two implementations. Expect frequent repetition and unreliable text after just 400 steps. Use the [longer-trained GPT-1 models](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m) for the four-source continuation experiment.

## ▶ Run a checkpoint

| Backend | Try online | Weights | Settings |
|---|---|---|---|
| Python | [Stream tokens](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-python) | [10.77 MB](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/gpt2-python.safetensors?download=true) | [JSON](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/gpt2-python.json) |
| Rust | [Stream tokens](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rust) | [10.77 MB](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/gpt2-rust.safetensors?download=true) | [JSON](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/gpt2-rust.json) |
| Rotary-Python | [Stream tokens](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rotary-python) | [10.77 MB](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/gpt2-rotary-python.safetensors?download=true) | [JSON](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/gpt2-rotary-python.json) |
| Rotary-Rust | [Stream tokens](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rotary-rust) | [10.77 MB](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/gpt2-rotary-rust.safetensors?download=true) | [JSON](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/gpt2-rotary-rust.json) |

After [setting up Transformer Forge](https://github.com/dmoliveira/transformer-forge-llms-from-scratch#readme), run these commands from the cloned repository. The loader verifies [SHA-256 checksums](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/SHA256SUMS). The tensor names and tokenizer are specific to Forge. Use the project loader.

```sh
python -m gpt.generate hf:gpt2-python "Once upon a time" --length 16
source rust/env.sh
cargo build --locked --manifest-path rust/Cargo.toml
python -m gpt.generate hf:gpt2-rust "Once upon a time" --length 16 --rust rust/target/debug/transformer-forge
python -m gpt.playground hf:gpt2-python hf:gpt2-rust
```

Use `hf:gpt2-rotary-python` or `hf:gpt2-rotary-rust` for the rotary runs.

## 🧭 Architecture

![Pre-norm decoder and tied prediction head](docs/assets/gpt2.svg)

The 2,692,736 FP32 parameters include two pre-norm blocks, four heads each, width 64, a 256-channel GELU feed-forward layer, learned positions and a final LayerNorm. The rotary variant bypasses the position table and rotates adjacent query and key channels instead. Output weights are tied to token embeddings. Both residual output projections start at standard deviation 0.01. We use the [GPT-2 architecture paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) as a reference and keep the GPT-1 BPE vocabulary and 32-token context for controlled comparisons. Original GPT-2 checkpoints and token IDs are incompatible.

## 📊 Six stages · twelve runs · 16m 07s

- Fresh GPT-1 scored **7.321** test loss. Pre-norm reached **7.218** and scaling the residual initialization moved it to **7.226**. Rotary positions achieved the lowest validation loss and **7.185** test loss.
- A second pass raised test loss to **7.200**, while top-1 accuracy rose from 6.52% to 6.88%. The curriculum reached 51.17% on ordering and solved only **3 of 128** reversed pairs. There is no clear reasoning gain.
- Python and Rust matched **597 of 600** sampled continuations. Two pre-norm requests and one curriculum request differed. The largest test loss gap was 0.0000141 or less. The 12 runs took **16m 07s** of worker time under variable CPU load.

- Lowest final validation loss came from **rotary-rust** (7.323). Compare the predeclared control and the rotary variant in the playground.
- Times are single-trial measurements under varying CPU load. Each p95 covers 100 warmed requests generating 16 tokens.
- Each run starts from scratch with seed 73, batch size 4, dropout 0.1 and 400 Adam updates. Learning rate warms up for five updates to 0.001 and then decays by cosine. Total exposure is 51,200 targets per run.
- Postnorm is a fresh GPT-1 comparison. Prenorm moves normalization and adds a final norm. Control adds residual scaling. Rotary changes positions. Loop repeats the same blocks twice. Ordering also replaces 25% of the training pool with synthetic comparisons.

[Full report and logs](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks.html?experiment=paired-004)

| Run | Val | Test | Top-1 | P95 generation | Train RSS | Ordering | Both |
|---|---:|---:|---:|---:|---:|---:|---:|
| postnorm-python | 7.432 | 7.321 | 5.44% | 147.7 ms | 443.1 MiB | 50.00% | 0.00% |
| postnorm-rust | 7.432 | 7.321 | 5.44% | 112.2 ms | 205.2 MiB | 50.00% | 0.00% |
| prenorm-python | 7.352 | 7.218 | 6.42% | 57.3 ms | 441.8 MiB | 50.00% | 0.00% |
| prenorm-rust | 7.352 | 7.218 | 6.42% | 231.4 ms | 206.5 MiB | 50.00% | 0.00% |
| control-python | 7.352 | 7.226 | 6.57% | 196.1 ms | 437.8 MiB | 50.00% | 0.00% |
| control-rust | 7.352 | 7.226 | 6.57% | 43.6 ms | 206.8 MiB | 50.00% | 0.00% |
| rotary-python | 7.323 | 7.185 | 6.52% | 66.4 ms | 441.7 MiB | 50.00% | 0.00% |
| rotary-rust | 7.323 | 7.185 | 6.52% | 60.5 ms | 199.2 MiB | 50.00% | 0.00% |
| loop-python | 7.334 | 7.200 | 6.88% | 119.6 ms | 446.6 MiB | 50.00% | 0.00% |
| loop-rust | 7.334 | 7.200 | 6.88% | 110.1 ms | 210.2 MiB | 50.00% | 0.00% |
| ordering-python | 7.423 | 7.284 | 5.74% | 54.2 ms | 447.3 MiB | 51.17% | 2.34% |
| ordering-rust | 7.423 | 7.284 | 5.74% | 90.5 ms | 211.9 MiB | 51.17% | 2.34% |

“Both” requires two correct answers on opposite directions of the same premise. The 128 pairs use letters withheld from synthetic training. An always-yes rule scores 50% on individual questions and zero pairs. This probe cannot establish general reasoning ability. [Study protocol](https://github.com/dmoliveira/transformer-forge-llms-from-scratch/blob/main/EXPERIMENTS.md)

## 🌐 Control test by source

| Source | Python loss | Rust loss | Python top-1 | Rust top-1 |
|---|---:|---:|---:|---:|
| TinyStories | 6.039 | 6.039 | 7.25% | 7.25% |
| English Wikipedia | 7.892 | 7.892 | 6.91% | 6.91% |
| English-PD | 7.261 | 7.261 | 5.71% | 5.71% |
| FineWeb-Edu | 7.712 | 7.712 | 6.40% | 6.40% |

Three million training IDs per source were available. The test uses the first 32 targets of 128 distinct held-out documents per source. Aggregate loss averages all 16,384 targets. All losses are cross-entropy in nats per token. See [sampling limits and source terms](https://github.com/dmoliveira/transformer-forge-llms-from-scratch/blob/main/datasets/README.md).

## ⚠️ Limitations

English next-token prediction only. The models may generate incorrect, biased or offensive material. The short run, small context, bounded samples and single seed limit generalization. No chat tuning, safety training or production evaluation was performed. Review source licenses and attribution requirements before redistribution.

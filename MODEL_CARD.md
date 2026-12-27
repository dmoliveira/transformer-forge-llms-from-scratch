---
language: [en]
pipeline_tag: text-generation
datasets:
- roneneldan/TinyStories
- wikimedia/wikipedia
- PleIAs/English-PD
- HuggingFaceFW/fineweb-edu
tags:
- gpt-1
- educational
- rust
- pytorch
- safetensors
- from-scratch
---
<p align="center"><img src="docs/assets/forge.png" alt="Transformer Forge · GPT-1 Mini in Python and Rust" width="100%"></p>

# Transformer Forge · GPT-1 Mini

**2,692,608 parameters · 10.77 MB per checkpoint · English text completion**

Watch a tiny causal decoder learn to tell a story. Start with **stories-10k**, then compare four shorter training runs to see what changes when you halve the learning rate or switch implementations. The mixed runs continue from stories-10k. The original five started from scratch. They share the GPT-1 vocabulary and use a smaller version of its architecture.

[Try in your browser](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html) · [Interactive report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks.html) · [Python and Rust source](https://github.com/dmoliveira/transformer-forge-llms-from-scratch)

[⬇ Download](https://github.com/dmoliveira/transformer-forge-llms-from-scratch/blob/main/gpt/download.py) · [🐍 Python inference](https://github.com/dmoliveira/transformer-forge-llms-from-scratch/blob/main/gpt/generate.py) · [🦀 Rust inference](https://github.com/dmoliveira/transformer-forge-llms-from-scratch/blob/main/rust/src/main.rs) · [Streaming server](https://github.com/dmoliveira/transformer-forge-llms-from-scratch/blob/main/gpt/playground.py)

## 📦 Choose a checkpoint

| Download | Try | Trained with | Updates | Peak LR | Validation loss | Test loss | Top-1 |
|---|---|---|---:|---:|---:|---:|---:|
| [stories-10k](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/stories-10k.safetensors?download=true) | [Run](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=stories-10k) | Python | 10,000 | 0.002 | 3.557 | 7.889 (002) | 19.08% |
| [mixed-python](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/mixed-python.safetensors?download=true) | [Run](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=mixed-python) | Python | +2,000 | 0.0015 | 6.104 | 5.841 | 21.66% |
| [mixed-rust](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/mixed-rust.safetensors?download=true) | [Run](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=mixed-rust) | Rust | +2,000 | 0.0015 | 6.104 | 5.841 | 21.66% |
| [baseline-python](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/baseline-python.safetensors?download=true) | [Run](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=baseline-python) | Python | 300 | 0.002 | 6.560 | 6.943 | 7.11% |
| [baseline-rust](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/baseline-rust.safetensors?download=true) | [Run](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=baseline-rust) | Rust | 300 | 0.002 | 6.560 | 6.943 | 7.11% |
| [lower-lr-python](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/lower-lr-python.safetensors?download=true) | [Run](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=lower-lr-python) | Python | 300 | 0.001 | 6.686 | 7.087 | 6.45% |
| [lower-lr-rust](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/lower-lr-rust.safetensors?download=true) | [Run](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=lower-lr-rust) | Rust | 300 | 0.001 | 6.686 | 7.087 | 6.45% |

**Compare within a suite.** The longer run sampled 1.28 million training targets from the first [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) training shard. It used its own validation windows. Its original run had no test measurement. Suite 002 evaluates the frozen checkpoint separately. Its validation loss cannot be compared directly with the four shorter runs or the mixed suite.

Each paired-001 run sampled 38,400 training targets from four TinyStories shards and the first [English Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) shard (20231101.en). Sampling was proportional to available windows. Evaluation used 32 fixed validation windows and 512 separate test documents per source, with 32 next-token targets per test document. Loss is mean cross-entropy in nats. Lower is better. Top-1 counts exact next-token predictions.

The lower learning rate raised aggregate test loss by 0.145 nats and perplexity from 1,035.52 to 1,196.71. Python and Rust matched on 120 of 120 seeded continuations per setting after correcting the Rust sampling seed. These are single trials on a busy CPU. See the [run configurations and per-source results](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/experiments/paired-001/report.json) and [measurement protocol](https://github.com/dmoliveira/transformer-forge-llms-from-scratch/blob/main/BENCHMARKS.md).

## 🔁 GPT-1 variants · 003

All stages start from mixed-python. Each receives 400 updates. Rotary replaces learned position inputs. Loop also repeats both blocks with shared weights. Ordering adds a synthetic curriculum in place of one quarter of the training pool. The two-hop task asks the model to rank yes versus no on 128 pairs of reversed questions. A constant answer gets 50% accuracy and 0% for both directions. This is a narrow diagnostic.

[Full report and logs](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks.html?experiment=paired-003)

| Run | Val | Test | Top-1 | P95 generation | Train RSS | Ordering | Both |
|---|---:|---:|---:|---:|---:|---:|---:|
| control-python | 6.104 | 5.847 | 21.84% | 43.6 ms | 439.4 MiB | 50.00% | 0.00% |
| control-rust | 6.104 | 5.847 | 21.84% | 108.0 ms | 201.6 MiB | 50.00% | 0.00% |
| rotary-python | 6.124 | 5.863 | 21.67% | 270.9 ms | 439.8 MiB | 50.00% | 0.00% |
| rotary-rust | 6.124 | 5.863 | 21.67% | 275.5 ms | 197.3 MiB | 50.00% | 0.00% |
| loop-python | 6.187 | 5.954 | 20.21% | 89.2 ms | 441.8 MiB | 50.00% | 0.00% |
| loop-rust | 6.187 | 5.954 | 20.21% | 523.7 ms | 209.1 MiB | 50.00% | 0.00% |
| ordering-python | 6.302 | 6.040 | 18.99% | 139.7 ms | 442.2 MiB | 49.61% | 0.00% |
| ordering-rust | 6.302 | 6.040 | 18.99% | 155.3 ms | 208.7 MiB | 49.61% | 0.00% |

**The control performed best on validation.** Test loss rose from 5.847 to 5.863 with rotary positions, then to 5.954 with a shared second pass and 6.040 after adding ordering examples. The curriculum scored 127/256. No variant got both directions right for any of the 128 pairs. This experiment found no reasoning gain.

Python and Rust matched all 400 sampled continuations. The eight runs took 18m 31s of measured worker time. Concurrent CPU load varied significantly, so these timings cannot rank the backends.

[Download 002 JSON](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/paired-002.json) · [Download 003 JSON](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/paired-003.json) · [Study design and reproduction](https://github.com/dmoliveira/transformer-forge-llms-from-scratch/blob/main/EXPERIMENTS.md)

## 🌐 Four sources · 002

**7.889 → 5.841 test loss** on the same 16,384 targets. The 10k TinyStories model continued training for 2,000 updates with a fresh Adam optimizer. Both learning rates saw the same 256,000 training targets. We chose the mixed checkpoint by final validation loss. Single-seed results are preliminary.

The pool contains two million IDs each from TinyStories, English Wikipedia, English-PD books and FineWeb-Edu. We sampled the first shards and limited the size of book and web excerpts. Test rows cover the first 32 predictions of 128 separate documents per source. [Sampling details](https://github.com/dmoliveira/transformer-forge-llms-from-scratch/blob/main/datasets/README.md)

[Full report and logs](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks.html?experiment=paired-002)

| Run | Val | Test | Top-1 | P95 generation | Train RSS |
|---|---:|---:|---:|---:|---:|
| conservative-python | 6.216 | 5.919 | 21.21% | 6.8 ms | 442.2 MiB |
| conservative-rust | 6.216 | 5.919 | 21.21% | 587.3 ms | 208.7 MiB |
| mixed-python | 6.104 | 5.841 | 21.66% | 193.3 ms | 442.9 MiB |
| mixed-rust | 6.104 | 5.841 | 21.66% | 506.6 ms | 206.2 MiB |

| Dataset | Parent loss | Mixed Python | Mixed Rust |
|---|---:|---:|---:|
| TinyStories | 2.214 | 2.527 | 2.527 |
| Wikipedia | 10.224 | 7.285 | 7.285 |
| English-PD | 9.782 | 6.530 | 6.530 |
| FineWeb-Edu | 9.334 | 7.024 | 7.024 |

The mixed checkpoint improves books, Wikipedia and web loss. For TinyStories, keep the original checkpoint. Its test loss was lower. Timing varies under concurrent CPU load. Each mixed checkpoint has a matching JSON configuration with the same filename stem. The vocabulary and dimensions are unchanged.

## 📊 Paired benchmark · 001

Across four runs and two learning rates, the workers recorded **23m 40s** in total for 1,200 optimizer updates, validation, testing and inference. Timings include process startup. The Rust baseline uses the corrected inference rerun.

| Run | TinyStories loss | Wikipedia loss | Total | Generation p95 | Tokens/s | Peak training RSS |
|---|---:|---:|---:|---:|---:|---:|
| 🐍 Baseline | 5.586 | 8.299 | 6m 26s | 2,391 ms | 17.44 | 410.5 MiB |
| 🦀 Baseline | 5.586 | 8.299 | 5m 05s | 1,072 ms | 27.73 | 194.8 MiB |
| 🐍 Lower LR | 5.717 | 8.458 | 7m 52s | 1,777 ms | 24.11 | 431.6 MiB |
| 🦀 Lower LR | 5.717 | 8.458 | 4m 17s | 979 ms | 29.25 | 195.6 MiB |

Each latency sample covers a warmed 16-token continuation given eight input tokens. Throughput counts generated tokens only. Concurrent CPU activity varied across runs, so avoid ranking engines from these timings.

[🐍 Python report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks-python.html) · [🦀 Rust report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks-rust.html) · [🗂️ Datasets](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/data.html) · [⭐ GitHub](https://github.com/dmoliveira/transformer-forge-llms-from-scratch)

## 🚀 Run locally

Use Python 3.12 and the project's custom loader. The files are plain FP32 SafeTensors with tied embedding and output weights. Standard Transformers AutoModel loading is unsupported. The loader downloads and verifies the [GPT-1 tokenizer](https://huggingface.co/openai-community/openai-gpt) on first use. No dataset download is needed.

```sh
git clone https://github.com/dmoliveira/transformer-forge-llms-from-scratch.git
cd transformer-forge-llms-from-scratch
python3.12 -m venv .venv-gpt
source .venv-gpt/bin/activate
python -m pip install -r requirements-gpt.txt
python -m gpt.generate hf:stories-10k "Once upon a time"
```

The `hf:` prefix downloads and verifies the configuration and weights, then reuses the verified cache under `runs/hub/`. Run `python -m gpt.download stories-10k` for download only.

For Rust inference, run the following with stable Cargo installed. Either implementation can read any listed Mini checkpoint.

```sh
source rust/env.sh
cargo build --locked --manifest-path rust/Cargo.toml
python -m gpt.generate hf:stories-10k "Once upon a time" --rust rust/target/debug/transformer-forge
python -m gpt.playground hf:stories-10k hf:baseline-rust
```

Open http://127.0.0.1:8787 and choose a checkpoint and runtime. Try “One day a little fox found” with temperature 0.8, top-k 40 and seed 42. Change one setting at a time. The streaming interface counts BPE tokens, including subword pieces.

## 🧠 Architecture and training

[![GPT-1 Mini decoder from token IDs through causal attention to the next token](docs/assets/decoder.svg)](docs/assets/decoder.svg)

Each of the two blocks has its own weights. A 32-token window passes through four causal attention heads per block. Both residual connections use **post-normalization**. The output projection reuses the token embedding matrix, which accounts for 2,590,592 of the 2,692,608 parameters.

- Two post-normalized causal decoder blocks, four attention heads, width 64, MLP width 256, tanh-approximate GELU, learned positions, tied readout and a 40,478-entry BPE vocabulary.
- A sliding window keeps the last 32 tokens. Each training update uses four windows of 32 targets. Adam, five warmup steps, cosine decay, gradient clipping at 1.0, dropout 0.1 and seed 42.
- Each weights file is 10,772,648 bytes. Use config.json for stories-10k and both baselines, and lower-lr.json for both lower-rate runs. SHA256SUMS covers the weights and configurations. Optimizer state and corpora are excluded.
- Inspired by [Radford et al., 2018](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf). These are independently trained educational models, distinct from the original 116M-parameter GPT.

## 🔎 Limitations and provenance

Use these models for teaching, sampling experiments and implementation checks. They have no instruction tuning, retrieval, factuality evaluation or safety filtering. They can repeat phrases, invent facts, reflect biases or reproduce training fragments. The short runs often produce incoherent text. Avoid sensitive prompts and consequential decisions.

[Dataset revisions and source terms](https://github.com/dmoliveira/transformer-forge-llms-from-scratch/blob/main/datasets/catalog.json) include CDLA-Sharing-1.0 for TinyStories and CC BY-SA 3.0 / GFDL for Wikipedia, public-domain material per English-PD, and ODC-By 1.0 for FineWeb-Edu. No separate weights license has been specified. Energy use and emissions were not measured.

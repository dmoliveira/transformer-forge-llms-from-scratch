<p align="center">
  <img src="docs/assets/forge.png" alt="Transformer Forge — language models from scratch" width="100%">
</p>

# Transformer Forge

[![Release](https://img.shields.io/badge/release-v0.2.0-f97316)](CHANGELOG.md)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](gpt/)
[![Rust](https://img.shields.io/badge/Rust-tch_0.27-9b4933?logo=rust)](rust/)
[![PyTorch](https://img.shields.io/badge/LibTorch-2.15.0-EE4C2C?logo=pytorch&logoColor=white)](requirements-gpt.txt)
[![GPT-1](https://img.shields.io/badge/GPT--1-116.5M-116880)](configs/gpt1.json)

Build a Transformer language model from scratch in **Python and Rust**. Start with a short byte-level lesson, then pretrain a GPT-1 decoder using the published BPE vocabulary and your own randomly initialized weights.

[📖 Training guide](docs/guide.html) · [🧠 Architecture and attention lab](docs/index.html) · [📚 References](docs/references.html) · [🗃️ Datasets](datasets/README.md) · [📝 Release notes](CHANGELOG.md)

## 🔥 Start with GPT-1

From the repository root, install Python 3.12 and [uv](https://docs.astral.sh/uv/). The first command that fetches data downloads one TinyStories training shard and the official validation shard, roughly 259 MB. All runs use CPU by default.

```sh
uv venv --python 3.12 .venv-gpt
source .venv-gpt/bin/activate
uv pip install -r requirements-gpt.txt
python -m gpt.prepare tinystories
python -m unittest -v
python -m gpt.train --steps 500 --output runs/python
python -m gpt.generate runs/python "Once upon a time"
```

## 🦀 Train in Rust

Install a recent stable Rust toolchain. The Rust implementation uses the same LibTorch installation as Python. The Python text interface supplies BPE IDs and decodes the result.

```sh
source rust/env.sh
cargo build --locked --manifest-path rust/Cargo.toml
rust/target/debug/transformer-forge train --steps 500 --output runs/rust
python -m gpt.generate runs/rust "Once upon a time" --rust rust/target/debug/transformer-forge
python -m gpt.compare runs/rust
```

Both trainers write `config.json` and `weights.safetensors`. Pass `--weights` to initialize another run from either backend. This starts a fresh optimizer and schedule. Choose a new output directory for every run.

## 🧩 From a tiny model to GPT-1

| Configuration | Layers | Width | Heads | Context | Batch | Parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Smoke](configs/gpt1-smoke.json) | 2 | 64 | 4 | 32 | 4 | 2,692,608 |
| [Lab](configs/gpt1-lab.json) | 4 | 256 | 4 | 128 | 16 | 13,554,176 |
| [GPT-1](configs/gpt1.json) | 12 | 768 | 12 | 512 | 64 | 116,534,784 |

The full model follows the 2018 decoder architecture. Each block uses scaled causal attention with packed QKV, residual connections, post-layer normalization and a 4× GELU feed-forward network. The token embedding matrix doubles as the output projection. Learned positions, 0.1 dropout, Adam, warmup and cosine decay follow the paper's settings.

The published tokenizer has **40,000 merges and 40,478 entries**. We use the fast tokenizer's normalization, substitute accessible datasets for BooksCorpus and implement language-model pretraining. The original paper also evaluated supervised task adaptation.

```sh
python -m gpt.train --config configs/gpt1.json --steps 1 --micro-batch 1 --output runs/full-check
```

A full update processes 32,768 tokens. A smaller microbatch saves activation memory through gradient accumulation. The full model's FP32 weights occupy about 466 MB before gradients, Adam state and activations. Both trainers accept `--device cpu`, `--device mps` and `--device cuda` on supported systems. Omitting `--steps` determines the update budget from the available corpus and configured epochs. The full recipe specifies 100 epochs.

## 🗃️ Build the pretraining corpus

```sh
python -m gpt.prepare tinystories --all
python -m gpt.prepare wiki --shards 1
python -m gpt.train --config configs/gpt1-lab.json --sources tinystories wiki --steps 1000 --output runs/mix
```

The [dataset catalog](datasets/catalog.json) also includes English public-domain books and FineWeb-Edu, with both a 10B-token sample and the full collection. Use `--root` for external storage. The packer checks upstream hashes and streams Parquet batches into memory-mapped token files. See [storage, split policy and attribution](datasets/README.md) before preparing larger corpora.

## 📊 Verified runs

The full GPT-1 configuration completed a 512-token gradient check in Python and one update in Rust. Both backends returned identical logits on the full Rust checkpoint across eight input positions. The maximum absolute difference across 323,824 scores was zero.

The 2.69M-parameter model trained on the first TinyStories shard with seed 42. The 10,000-step CPU run processed 1.28 million tokens. Validation used 32 fixed windows of 32 targets each.

| Updates | 0 | 1,000 | 2,000 | 5,000 | 10,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Loss (nats/token) | 10.623 | 4.415 | 4.153 | 3.746 | 3.557 |
| Perplexity | 41,081 | 82.71 | 63.65 | 42.34 | 35.05 |

With the prompt `Once upon a time`, the checkpoint generated this opening at temperature 0.8 and top-k 40.

> once upon a time , there was a little girl named lily . she loved to explore the air and sing .

The fast tokenizer lowercases text and separates punctuation. This short run measures learning on a synthetic story corpus. The full-size configuration was checked for correctness with one update.

## 🧭 Explore the code

| Area | Python | Rust |
| --- | --- | --- |
| Causal attention and decoder | [gpt/model.py](gpt/model.py) | [rust/src/model.rs](rust/src/model.rs) |
| Token windows | [gpt/data.py](gpt/data.py) | [rust/src/data.rs](rust/src/data.rs) |
| Training and inference | [gpt/train.py](gpt/train.py) · [gpt/generate.py](gpt/generate.py) | [rust/src/main.rs](rust/src/main.rs) |
| Shared assets | [Configs](configs/) · [Tokenizer](gpt/tokenizer.py) | [Parity check](gpt/compare.py) |

**Next architecture.** Add a new configuration and model implementation behind the architecture selector. For GPT-2, study pre-normalization, a final normalization layer, byte-level BPE and residual initialization. Keep the data interface and validation harness, and give each tokenizer its own packed corpus.

## 🌐 Preview the documentation

The private repository includes a static site in `docs/`. GitHub Pages is disabled. Preview it locally from the repository root.

```sh
python -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Open [the local site](http://127.0.0.1:8000/). After making the repository public, enable Pages with **Settings → Pages → Deploy from a branch → main → /docs → Save**, or run this command once from the checkout.

```sh
gh api --method POST "repos/{owner}/{repo}/pages" -f "source[branch]=main" -f "source[path]=/docs"
```

GitHub serves the four pages directly from `docs/`. All assets and internal links use relative paths so the site works under the project URL. The `.nojekyll` file lets Pages serve the static files without a Jekyll build.

## 📖 Start with the fundamentals

[Lesson 1](lesson-01.md) uses a 119,424-parameter byte model and a generated corpus to show the attention mask explicitly. Run `python train.py` and `python generate.py "Ada found a"` for the original exercise.

Read [Attention Is All You Need](https://arxiv.org/abs/1706.03762), [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) and [OpenAI's original GPT-1 code](https://github.com/openai/finetune-transformer-lm). The [research guide](docs/references.html) links the relevant sections, tokenizer, optimization papers and dataset sources.

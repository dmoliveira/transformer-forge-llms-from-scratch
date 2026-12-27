<p align="center">
  <img src="docs/assets/forge.png" alt="Transformer Forge — language models from scratch" width="100%">
</p>

# Transformer Forge

**[▶ Try all 11 checkpoints in the browser](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html)** · [🤗 GPT-1 weights](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m) · [🤗 GPT-2 weights](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini) · [GPT-1 card](MODEL_CARD.md) · [GPT-2 card](GPT2_MODEL_CARD.md)

<p align="center">
  <a href="https://dmoliveira.github.io/transformer-forge-llms-from-scratch/"><img alt="GitHub Pages" src="https://img.shields.io/badge/Pages-Explore-117f91?style=flat-square&amp;logo=githubpages&amp;logoColor=white"></a>
  <a href="https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks.html"><img alt="Interactive benchmarks" src="https://img.shields.io/badge/Benchmarks-View_report-c65b13?style=flat-square&amp;logo=d3dotjs&amp;logoColor=white"></a>
  <a href="CHANGELOG.md"><img alt="Release notes v0.3.0" src="https://img.shields.io/badge/Release-v0.3.0-5368ac?style=flat-square"></a>
  <a href="gpt/"><img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776ab?style=flat-square&amp;logo=python&amp;logoColor=white"></a>
  <a href="rust/"><img alt="Rust with tch 0.27" src="https://img.shields.io/badge/Rust-tch_0.27-a34e2f?style=flat-square&amp;logo=rust&amp;logoColor=white"></a>
  <a href="requirements-gpt.txt"><img alt="LibTorch 2.15" src="https://img.shields.io/badge/LibTorch-2.15-cc4024?style=flat-square&amp;logo=pytorch&amp;logoColor=white"></a>
  <a href="configs/gpt1.json"><img alt="GPT-1 116.5M parameters" src="https://img.shields.io/badge/GPT--1-116.5M-116880?style=flat-square"></a>
</p>

Build a Transformer language model from scratch in **Python and Rust**. Start with a short byte-level lesson, then pretrain a GPT-1 decoder using the published BPE vocabulary and your own randomly initialized weights.

[📊 Benchmarks](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks.html) · [📖 Training guide](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/guide.html) · [🧠 Attention lab](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/) · [📚 References](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/references.html) · [🗃️ Datasets](datasets/README.md) · [📝 Release notes](CHANGELOG.md)

[🧪 Experiment sequence](EXPERIMENTS.md) · [📏 Measurement protocol](BENCHMARKS.md)

## 📚 Books, math and reasoning

[Build a training command](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/data.html#combined) · [Decision lab](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/decisions.html) · [Prepare a local copy](datasets/README.md) · [Source pins](datasets/extension.json)

- **214,308,279 new training tokens.** Eight collections contribute 174,134,748 tokens. A separate RuleTaker supplement adds 40,173,531. The original four 3M-token samples bring the [combined training directory](datasets/README.md#train-on-all-13-sources) to **226,308,279** tokens. Its links point to the mounted drive and its validation files exclude the test records.
- **Faster yes/no decisions.** Computing two output scores and batching 32 prompts delivered 5.18× the ordinary single-prompt rate in Python and 5.37× in Rust. The same frozen checkpoint made zero different choices on 1,024 questions. These are median CPU throughputs over three trials under variable load. Open-ended generation has a different cost.
- **An ordering shortcut.** Renaming the entities in order of appearance collapsed the familiar questions to four strings. All six trained replicas scored 100% on the usual wording and 0% when the premises were reversed. The decision page reports each seed and backend separately.

### 🧭 What changed after adding data?

[GPT-1 study](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks.html?experiment=paired-005) · [Python](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks-python.html?experiment=paired-005) · [Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks-rust.html?experiment=paired-005) · [JSON](docs/experiments/paired-005/report.json) · [Build proof traces](datasets/README.md#proof-steps)

Each of the eight GPT-1 Mini runs started from the same four-source checkpoint. We held the budget at 1,600 updates, or 204,800 training targets. Each test source supplied 4,096 targets.

| Training mixture | Python val | Rust val | Python test | Rust test | Top-1, both |
|---|---:|---:|---:|---:|---:|
| Original four | 6.269 | 6.269 | 6.418 | 6.418 | 13.46% |
| Add more books | 6.271 | 6.271 | 6.420 | 6.420 | 13.29% |
| Add math | 5.772 | 5.772 | 5.920 | 5.920 | 17.29% |
| Add logic and science | **5.589** | **5.589** | **5.743** | **5.743** | **18.78%** |

- **Both implementations selected the 12-source mix by validation loss.** Test loss fell by 1.878 nats per token on math and 0.998 on logic and science. It rose by 0.118 on the original four sources.
- **The frozen reasoning checks stayed at 50%.** Predicting the next word of a worked solution is a different task from checking the answer. See the [1,024 held-out decisions](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks.html?experiment=paired-005#diagnostics).
- **Proof steps are a separate training option.** A rule interpreter produced 121,548 deductions from 32,601 training theories. These traces reuse RuleTaker material and add 5,618,580 tokens in a [separate directory](datasets/README.md#proof-steps).

## 🧪 GPT-1 → GPT-2 Mini

[Six-stage report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks.html?experiment=paired-004) · [GPT-2 model card](GPT2_MODEL_CARD.md) · [Download Python and Rust checkpoints](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini) · [Try rotary positions](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rotary-rust)

- Fresh GPT-1 scored **7.321** test loss. Pre-norm reached **7.218** and scaling the residual initialization moved it to **7.226**. Rotary positions achieved the lowest validation loss and **7.185** test loss.
- A second pass raised test loss to **7.200**, while top-1 accuracy rose from 6.52% to 6.88%. The curriculum reached 51.17% on ordering and solved only **3 of 128** reversed pairs. There is no clear reasoning gain.
- Python and Rust matched **597 of 600** sampled continuations. Two pre-norm requests and one curriculum request differed. The largest test loss gap was 0.0000141 or less. The 12 runs took **16m 07s** of worker time under variable CPU load.

Each of these runs started from scratch and saw 51,200 training targets. Compare within this study. The GPT-1 continuation runs below had much more prior training.

## 🔬 [GPT-1 experiments](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks.html?experiment=paired-003)

**The control performed best on validation.** Test loss rose from 5.847 to 5.863 with rotary positions, then to 5.954 with a shared second pass and 6.040 after adding ordering examples. The curriculum scored 127/256. No variant got both directions right for any of the 128 pairs. This experiment found no reasoning gain.

Python and Rust matched all 400 sampled continuations. The eight runs took 18m 31s of measured worker time. Concurrent CPU load varied significantly, so these timings cannot rank the backends.

## 🌐 Four-source GPT-1 Mini

[Compare the training runs](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks.html?experiment=paired-002) · [Try the mixed checkpoint](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=mixed-python) · [Reproduce the experiments](EXPERIMENTS.md)

- Continuing the story model for 2,000 updates lowered loss from **7.889 to 5.841** on 16,384 held-out targets. Both backends reached **21.66%** top-1 accuracy.
- Books, Wikipedia and educational web text improved. For stories, the original checkpoint scored better (2.214 vs 2.527).
- These small models predict continuations. They can repeat phrases and invent facts.

## ⚡ Run a published model

From the repository root with Python 3.12, try the pretrained model without preparing a dataset.

```sh
python3.12 -m venv .venv-gpt
source .venv-gpt/bin/activate
python -m pip install -r requirements-gpt.txt
python -m gpt.generate hf:stories-10k "Once upon a time"
```

The `hf:` prefix selects a named [Hugging Face checkpoint](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/tree/main). The loader checks SHA-256 on first download and on every cached load. It stores each run under `runs/hub/<name>/`. Use `python -m gpt.download stories-10k` for download only.

[⬇ Download](https://github.com/dmoliveira/transformer-forge-llms-from-scratch/blob/main/gpt/download.py) · [🐍 Python inference](https://github.com/dmoliveira/transformer-forge-llms-from-scratch/blob/main/gpt/generate.py) · [🦀 Rust inference](https://github.com/dmoliveira/transformer-forge-llms-from-scratch/blob/main/rust/src/main.rs) · [Streaming server](https://github.com/dmoliveira/transformer-forge-llms-from-scratch/blob/main/gpt/playground.py)

## 🧠 Inside GPT-1 Mini

[![GPT-1 Mini decoder from token IDs through causal attention to the next token](docs/assets/decoder.svg)](docs/assets/decoder.svg)

Each of the two blocks has its own weights. A 32-token window passes through four causal attention heads per block. Both residual connections use **post-normalization**. The output projection reuses the token embedding matrix, which accounts for 2,590,592 of the 2,692,608 parameters.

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

## 🎛️ Stream GPT-1 Mini locally

Start with the 10,000-update TinyStories model. Each FP32 checkpoint has 2,692,608 parameters and occupies 10.77 MB. The four paired checkpoints cover two iterations and 1,200 total updates in 23m 40s of summed worker time. Both baselines reached 6.943 test loss. See the reports for the timing caveats.

After installing Python dependencies, skip dataset preparation and run the following. The Rust setup lines are optional.

```sh
source rust/env.sh
cargo build --locked --manifest-path rust/Cargo.toml
python -m gpt.generate hf:mixed-rust "Once upon a time" --rust rust/target/debug/transformer-forge
python -m gpt.playground hf:mixed-python hf:mixed-rust
```

Open [the local playground](http://127.0.0.1:8787/). Select the training checkpoint and inference engine separately. To load your own runs, pass their directories to `python -m gpt.playground runs/python runs/rust`. Use distinct folder names. The server listens only on loopback and runs one generation at a time.

GitHub Pages uses a JavaScript worker with verified weights, an English BPE tokenizer and a separate random sampler. Prompts stay in the browser. Native Python and Rust use the original tokenizer and LibTorch. All modes stream next-token completions and show setup-inclusive time, sampling speed and token counts. These small models can produce nonsense or unreliable answers.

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

## 📊 Python vs. Rust

The [interactive report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks.html) compares both backends and successive iterations on identical training budgets and test documents. Explore learning curves, token accuracy, perplexity, latency percentiles and resident memory. Each run links its configuration and raw observations.

[Compare Python and Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks.html) · [Python report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks-python.html) · [Rust report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks-rust.html)

Export a standalone HTML report with the Rust tool after building the workspace. The file opens directly in a browser and includes the charts and summary data.

```sh
rust/target/debug/benchmark-report --experiment paired-001 --view rust --output runs/paired-001/rust.html
```

The first suite used a 2.69M-parameter GPT-1 model, 300 updates and 32,768 held-out target tokens per run. Both backends reached the same test scores to the precision shown.

| Iteration | Backend | Peak LR | Final validation loss | Test loss | Top-1 | Top-5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | Python | 0.002 | 6.560 | 6.943 | 7.11% | 20.53% |
| Baseline | Rust | 0.002 | 6.560 | 6.943 | 7.11% | 20.53% |
| Lower LR | Python | 0.001 | 6.686 | 7.087 | 6.45% | 20.32% |
| Lower LR | Rust | 0.001 | 6.686 | 7.087 | 6.45% | 20.32% |

- Halving the peak learning rate increased test loss by 0.145 nats per token at this training budget.
- Baseline test loss was 5.586 on TinyStories and 8.299 on Wikipedia.
- The host was busy during measurement. The latency and memory tables describe these runs. Repeat the experiment on an idle machine to compare speed.

See the [benchmark protocol](BENCHMARKS.md) for the split policy, reproducible commands and definitions. Use a fresh output folder for each experiment.

```sh
uv pip install -r requirements-bench.txt
source rust/env.sh
cargo build --locked --manifest-path rust/Cargo.toml
python -m gpt.prepare tinystories --all
python -m gpt.prepare wiki --shards 1
python -m gpt.benchmark --output runs/paired-002
python -m gpt.report runs/paired-002
```

## 📈 Earlier experiments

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

**GPT-2 Mini.** [Study the pre-norm decoder](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/#gpt2) and [reproduce the six-stage comparison](EXPERIMENTS.md). This compact experiment retains GPT-1 tokenization to isolate changes to the network. [Andrej Karpathy’s full-size walkthrough](https://www.youtube.com/watch?v=l8pRSuU81PU) covers GPT-2 at 124M parameters.

![GPT-2 Mini architecture with normalization before each residual branch](docs/assets/gpt2.svg)

## 🌐 Preview the documentation

The [public site](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/) serves the static pages and benchmark JSON from `main` under `docs/`. To preview locally, run this command and open [the benchmark page](http://127.0.0.1:8000/benchmarks.html).

```sh
python -m http.server 8000 --bind 127.0.0.1 --directory docs
```

## 📖 Start with the fundamentals

[Lesson 1](lesson-01.md) uses a 119,424-parameter byte model and a generated corpus to show the attention mask explicitly. Run `python train.py` and `python generate.py "Ada found a"` for the original exercise.

Read [Attention Is All You Need](https://arxiv.org/abs/1706.03762), [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) and [OpenAI's original GPT-1 code](https://github.com/openai/finetune-transformer-lm). The [research guide](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/references.html) links the relevant sections, tokenizer, optimization papers and dataset sources.

### 🎥 Video walkthroughs

- [Transformers explained visually](https://www.youtube.com/watch?v=wjZofJX0v4M) and [Attention step by step](https://www.youtube.com/watch?v=eMlx5fFNoYc) by 3Blue1Brown. Follow a token through the network, then work through the attention weights.
- [Let’s build GPT from scratch](https://www.youtube.com/watch?v=kCc8FmEb1nY) by Andrej Karpathy. Build the decoder in Python and compare it with the first lesson.

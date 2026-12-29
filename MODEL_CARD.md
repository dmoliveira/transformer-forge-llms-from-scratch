---
language: [en]
pipeline_tag: text-generation
datasets:
- roneneldan/TinyStories
- wikimedia/wikipedia
- PleIAs/English-PD
- HuggingFaceFW/fineweb-edu
- openai/gsm8k
- allenai/ai2_arc
- MiniMaxAI/SynLogic
- HuggingFaceTB/finemath
- fla-hub/pg19
- nvidia/OpenMathInstruct-2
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

Start with **stories-10k** for a story, or try **blend12** to explore what changed after adding literature, mathematics and science. Each is a small next-token predictor. Expect imperfect continuations.

[Try in your browser](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html) · [Interactive report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks.html) · [Python and Rust source](https://github.com/dmoliveira/transformer-forge-llms-from-scratch)

[⬇ Download](https://github.com/dmoliveira/transformer-forge-llms-from-scratch/blob/main/gpt/download.py) · [🐍 Python inference](https://github.com/dmoliveira/transformer-forge-llms-from-scratch/blob/main/gpt/generate.py) · [🦀 Rust inference](https://github.com/dmoliveira/transformer-forge-llms-from-scratch/blob/main/rust/src/main.rs) · [Streaming server](https://github.com/dmoliveira/transformer-forge-llms-from-scratch/blob/main/gpt/playground.py)

## 🧮 Factored Adam · GPT-1 Mini

The [optimizer study](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/moment.html?family=gpt1&seed=137&arm=factored#memory) uses the same architecture and 32-token context. One 40,478 × 64 token matrix needs 2,590,592 values to remember its squared gradients. We replaced those values with 40,478 row means and 64 column means. The first moment stays dense.

**Selected seed 137.** Mean validation loss 5.70679 across trainers. Selection used 192 validation windows. The held-out results below cover 576 windows, 18,432 targets and 12 sources per scoring pass. Each fit used 48 updates of eight 32-token windows. The token IDs and parent were identical across trainers.

| Trainer | Train loss | Test loss | Perplexity | Top 1 | Top 5 | Weight bytes |
|---|---:|---:|---:|---:|---:|---:|
| [Python](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/moment.html?family=gpt1&seed=137&arm=factored&trainer=python&engine=python#compare) | 5.94883 | 5.77121 | 320.93 | 19.35% | 35.16% | 10,772,648 |
| [Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/moment.html?family=gpt1&seed=137&arm=factored&trainer=rust&engine=rust#compare) | 5.94883 | 5.77121 | 320.93 | 19.35% | 35.16% | 10,772,648 |

Across all three draws, mean test loss changed by +0.00023 nats/token vs dense Adam. Training stores 10,200,200 fewer optimizer bytes. The optimizer stays out of the inference file. Python and Rust produced identical selected weights.

Open the selected file in your browser or download it from the same page. [GPT-1 Python](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=adam-factored-python) · [GPT-1 Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=adam-factored-rust) · [Configuration and evidence](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/moment.html#records) · [Playground](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html#local-files)

## 🧮 Rank-eight projection · GPT-1 Mini

The [optimizer study](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/projection.html?family=gpt1&seed=137&arm=projected#memory) uses the same architecture and 32-token context. Projecting the 40,478 × 64 gradient to eight dimensions shrinks both Adam moments. The byte count includes the saved basis. The timed SVD still sees the full gradient.

**Selected seed 137.** Mean validation loss 5.71624 across trainers. Selection used 192 validation windows. The held-out results below cover 576 windows, 18,432 targets and 12 sources per scoring pass. Each fit used 48 updates of eight 32-token windows. The token IDs and parent were identical across trainers.

| Trainer | Train loss | Test loss | Perplexity | Top 1 | Top 5 | Weight bytes |
|---|---:|---:|---:|---:|---:|---:|
| [Python](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/projection.html?family=gpt1&seed=137&arm=projected&trainer=python&engine=python#compare) | 5.95518 | 5.77995 | 323.74 | 19.14% | 34.99% | 10,772,648 |
| [Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/projection.html?family=gpt1&seed=137&arm=projected&trainer=rust&engine=rust#compare) | 5.95518 | 5.77995 | 323.74 | 19.14% | 34.99% | 10,772,648 |

Across all three draws, mean test loss changed by +0.01029 nats/token vs dense Adam. Training stores 18,132,096 fewer optimizer bytes. The optimizer stays out of the inference file. Python and Rust produced identical selected weights.

**Experimental memory trade-off.** The retained directions captured 79.0% of squared gradient energy in GPT-1 and 93.5% in GPT-2, averaged over all refreshes. Test loss rose in every draw for both families. Inference still uses a full-size token table.

Open the selected file in your browser or download it from the same page. [GPT-1 Python](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=adam-projected-python) · [GPT-1 Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=adam-projected-rust) · [Configuration and evidence](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/projection.html#records) · [Playground](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html#local-files)

## 📚 Which documents should fill the training batch?

The [GPT-1 Mini selection study](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/dsir.html#quality) keeps 128 documents per source across twelve sources. One 33-token window per document gives 32 targets. The model has 2,692,608 parameters, two post-normalized blocks and learned positions, four heads, width 64, a tied 40,478-token table and a context of 32. Each trainer starts from the same twelve-source parent and takes **192 Adam updates** on 49,152 targets. The model predicts the next token. It has no chat template or instruction tuning.

**Validation selection.** Seed 211 had the lowest raw DSIR validation loss of four draws, 5.68172 nats/token over 192 windows, averaged across trainers and inference engines. We locked the selection before the test. The table reports average update loss and the 18,432 test targets. Inference with the same file gave identical test losses in Python and Rust.

| Trainer | Mean train | Test | Perplexity | Top 1 | Top 5 | Bytes |
|---|---:|---:|---:|---:|---:|---:|
| Python | 6.12503 | 5.74165 | 311.58 | 19.70% | 35.49% | 10,772,648 |
| Rust | 6.12503 | 5.74165 | 311.58 | 19.70% | 35.49% | 10,772,648 |

**How it compares.** Across all four draws, uniform selection scored 5.69249, raw DSIR 5.73999 and softened DSIR 5.71503. Lower is better. DSIR raised mean loss by 0.04750 versus uniform and improved 1/12 source averages. On the same test, the parent scored 5.80899 and the earlier BPE-dropout model 6.04530. Their training data or budgets differ. Historical data may contain similar passages. The study cannot establish an improvement in reasoning.

Try the selected weights in the browser ([Python](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=dsir-python) · [Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=dsir-rust)). The set spans both model families and both trainers. [Inspect training and generation times](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/dsir.html#timing) · [Run your local copy](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/dsir.html#records) · [Open the browser playground](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html#local-files) · [Get the configuration and full results](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/studies/dsir-001/report.json)

## 🧩 Seeded BPE-dropout pilot

The [BPE-dropout comparison](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/bpe.html) evaluates probability 0.1 with the existing vocabulary and deterministic test encoding. At equal targets, the equal-source mean test loss for GPT-1 rose by **0.1000 nats/token** versus ordinary BPE, while the equal-source mean loss on rare-word targets fell by **0.0458**. Averaged across both segmentation seeds and both trainers and inference runtimes, loss was **0.0651 nats lower** than the earlier mixed-replay checkpoint on the same two-source sample; the earlier checkpoint used different data and a different training objective. Ten of 128 test windows share exact spans with historical holdouts; the report includes a post-hoc 118-window sensitivity view. Pretraining exposure remains unknown.

The selected seed-137 candidate trains for **100 updates / 25,600 supervised targets**. On the original two-source test, its equal-source mean loss is **4.8698 nats/token**, averaged across both trainers and inference runtimes; rare-token top-1 is **one of 1,021**. Seed **137** was selected using language validation for the equal-target dropout candidate. Try the selected weights in the browser ([Python](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=bpe-dropout-python) · [Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=bpe-dropout-rust)). The seedable tokenizer is implemented in Python; Python and Rust trainers consume the same plans.

## 🪜 Automatic curriculum pilot

The [automatic curriculum report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/curriculum.html) compares a validation-gated schedule with fixed and shuffled controls in Python and Rust. The gate never advanced in either model family or data-order seed, so the adaptive training plan contained no harder arithmetic targets. All tested checkpoints scored **0/64** on a new operand-range test; original pretraining exposure is unknown. The 95-window, equal-source language-validation rule selected data-order seed **137** for the GPT-1 adaptive candidate. Across both seeds and both trainers and runtimes, its mean language loss rose by **0.0411 nats/token** versus the earlier mixed-replay checkpoints on the same 96-window sample. The older runs used a continuous optimizer and different arithmetic sampling, so this comparison does not isolate the gate.

Try the selected weights in the browser ([Python](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=curriculum-adaptive-python) · [Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=curriculum-adaptive-rust)). See the [lessons and failures](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/lessons.html#note-curriculum-stall) for the stalled rule and next check.

## 🔁 Experimental mixed-rehearsal checkpoints

These checkpoints continue the twelve-source GPT-1 parent for **800 updates** with 3,200 arithmetic targets and 3,200 language targets. The selected data-order seed is **73**, chosen before reviewing test results by the lowest equal-source language-validation loss averaged across both trainers and inference runtimes (5.6522 nats/token on 95 validation windows).

On a separate 96-window language sample, mean loss increased from **5.8833 to 5.9451 nats/token** (+0.0618) relative to the parent. This regression is smaller than under arithmetic-only practice, but the parent still scores better on the equal-source mean. TinyStories loss rose by about 0.0405 nats versus arithmetic-only adaptation in this seed.

Both checkpoints answer **2 of 64** repeated arithmetic questions correctly and **0 of 64** fresh range-shift questions. The two adaptation seeds share the same pretrained parent. Prior pretraining exposure for the generated sums is unknown; these small tests do not establish general arithmetic ability.

[Interactive comparison](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/rehearsal.html) · [Report JSON](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/rehearsal-001.json?download=true) · [Answer timings](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/rehearsal-001.csv?download=true) · [Source metrics](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/rehearsal-datasets.csv?download=true) · [Lessons and failures](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/lessons.html#note-rehearsal-shift)

| Training implementation | Weights | Config | Browser |
|---|---|---|---|
| Python | [Download](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/rehearsal-mixed-python.safetensors?download=true) | [JSON](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/rehearsal-mixed-python.json) | [Try](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=rehearsal-mixed-python) |
| Rust | [Download](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/rehearsal-mixed-rust.safetensors?download=true) | [JSON](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/rehearsal-mixed-rust.json) | [Try](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=rehearsal-mixed-rust) |

After installing the project, either checkpoint can run in either runtime:

```sh
python -m gpt.download rehearsal-mixed-python
python -m gpt.generate hf:rehearsal-mixed-python "Q: 8+7? A: 15. Q: 12+13? A:" --length 4 --kv-cache
source rust/env.sh
cargo build --locked --manifest-path rust/Cargo.toml
python -m gpt.generate hf:rehearsal-mixed-rust "Q: 8+7? A: 15. Q: 12+13? A:" --length 4 --kv-cache --rust rust/target/debug/transformer-forge
```

The experiment uses equal-length left-padded prompts; interactive prompts do not automatically reproduce that padding.

## 🧮 Experimental arithmetic-practice checkpoints

Two new checkpoints continue the twelve-source GPT-1 parent for **800 updates** on a single-answer-token objective. Python and Rust used the same starting weights and 6,400 sampled examples. On 64 held-out addition pairs, direct-answer accuracy changed from **0 to 2**; a constant chosen post hoc from the training-pair pool scored **2 of 64**. All direct answers became parseable.

The same adaptation increased equal-source mean language loss by **1.0527 nats per target** on 96 screened windows from twelve sources. All twelve sampled sources worsened. This is one seed and a short four-token output budget; it does not establish general arithmetic or reasoning ability. The generated questions were not screened against the original pretraining corpus. Keep the twelve-source parent for ordinary text.

[Interactive report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/practice.html) · [Training and evaluation JSON](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/practice-001.json?download=true) · [Answer timings CSV](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/practice-001.csv?download=true) · [Language-source CSV](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/practice-datasets.csv?download=true) · [Lessons and failures](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/lessons.html#note-practice-forgetting)

| Training implementation | Weights | Config | Browser |
|---|---|---|---|
| Python | [Download](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/practice-arithmetic-python.safetensors?download=true) | [JSON](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/practice-arithmetic-python.json) | [Try](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=practice-arithmetic-python) |
| Rust | [Download](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/practice-arithmetic-rust.safetensors?download=true) | [JSON](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/practice-arithmetic-rust.json) | [Try](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=practice-arithmetic-rust) |

Each checkpoint can run in either inference implementation after installing this repository:

```sh
python -m gpt.download practice-arithmetic-python
python -m gpt.generate hf:practice-arithmetic-python "Q: 8+7? A: 15. Q: 12+13? A:" --length 4 --kv-cache
source rust/env.sh
cargo build --locked --manifest-path rust/Cargo.toml
python -m gpt.generate hf:practice-arithmetic-rust "Q: 8+7? A: 15. Q: 12+13? A:" --length 4 --kv-cache --rust rust/target/debug/transformer-forge
```

The study uses equal-length left-padded prompts. Normal interactive inference does not add that experimental padding, so its output may differ from the reported benchmark.

## 🔎 Screened results for the twelve-source checkpoints

[Inspect the exclusions](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/holdouts.html#inspect) · [Recomputed scores](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/rescore-001.json?download=true) · [Row selection](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/window-audit-001.json?download=true)

We kept the weights chosen by validation loss and evaluated them again. The original test contained 115 repeated windows or exact matches in training or validation material. The table below uses the remaining **1,421 windows and 45,472 next-token predictions**. Each of the twelve sources has equal weight. Lower loss in nats per token is better.

| Training recipe | Python loss | Rust loss | Python top 1 | Rust top 1 |
|---|---:|---:|---:|---:|
| Original four | 6.4592 | 6.4592 | 13.16% | 13.16% |
| Add books | 6.4604 | 6.4604 | 12.98% | 12.98% |
| Add math | 5.9707 | 5.9707 | 16.93% | 16.93% |
| Add logic and science | 5.7825 | 5.7825 | 18.70% | 18.70% |

- **Twelve versus four sources.** Loss fell by 0.677 nats. The paired 95% interval for the change was −0.699 to −0.653, resampling test rows within each source at fixed weights.
- **Tradeoff.** Loss fell by 1.846 on math and 1.014 on logic and science. It rose by 0.102 on the original four streams and 0.027 on the extra books.
- **Reasoning.** Each runtime got 512 of 1,024 decisions and 0 of 512 complete pairs right on a separate two-choice test. Next-token prediction alone does not show that the model can solve math problems.

The earlier validation set included one window that matched 28 original test rows. None of the four continuation schedules drew a complete matching test sequence during training. This exact-match check cannot rule out shared fragments, paraphrases or earlier exposure. We preserved the original tables below so readers can follow the selection.

**[Lessons and failures](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/lessons.html)** · Follow the corrected evaluation, cases where model accuracy collapsed and the next tests. [Download the log](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/lessons.csv?download=true) or [inspect the evidence hashes](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/lessons.json?download=true).

### 🧪 Separate lesson on sampling

How much training material fits in a 256-token context? [Move a window](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/records.html) and [compare three sampling policies](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/sampling.html) across 36 short runs. These models start from scratch with 56 updates each. The weights available here come from the longer 32-token runs.

- **GPT-1 Mini.** Python and Rust averaged 9.86757 nats with proportional sampling, 9.80428 with four windows per stream and 9.79785 with complete task records, over three seeds. Test loss weights the 12 screened sources equally. The 14-stream validation results are separate.
- **What failed.** Every run in both families got 128 of 256 ordering decisions right and zero complete pairs. At seed 137, [GPT-2 changed every answer twice](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/lessons.html#note-answer-switch) while accuracy stayed at 50%.
- **Cost.** The 36 runs totaled 2,016 updates and 1h 21m 12s of worker time. [Break down the stages](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/sampling.html?family=gpt1#clocks) and compare training, test and generation latency, throughput and peak process memory.

[Download the 36-row CSV](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/sampling.csv?download=true) · [Source counts](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/coverage-001.json?download=true) · [Proportional and balanced](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/sampling-001.json?download=true) · [Whole records](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/whole-001.json?download=true) · [Preparation timings](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/packing-001.json?download=true)

### ⏱️ Test speed with frozen GPT-1 weights

Both the Python and Rust scorers loaded `blend12-python.safetensors`. We measured 96 windows, then all 1,421 screened windows. Each run used FP32, one CPU thread and the original 40,478-token vocabulary. The GPU used Apple Metal. There were 48 GPT-1 workers across the two sizes, with four trials per condition.

| Windows | Runtime | CPU 1 → 8, warm | CPU → GPU, warm | CPU → GPU, whole worker |
|---:|---|---:|---:|---:|
| 96 | Python | 1.76× | 2.63× | 1.05× |
| 96 | Rust | 1.58× | 2.45× | 1.14× |
| 1,421 | Python | 0.68× | 8.66× | 3.40× |
| 1,421 | Rust | 1.13× | 6.13× | 3.32× |

Ratios divide earlier time by new time in the same trial. Above 1× means the new setting took less time. We report the median of the four ratios. GPU comparisons use batch eight. The whole worker includes setup, warmup, scoring, output and shutdown. The host was shared.

- **Prediction check.** The ordered top five matched across methods and runtimes at all 45,472 positions. There were 8,346 first-choice hits and 15,403 top-five hits. Each position counts once.
- **Loss differences.** GPU scoring moved 1,984 individual target losses by more than 0.0001 nats. The largest gap was 0.0001968. No window mean moved by that much. The timing report pools positions. The language results above average sources equally.

[View GPT-1 trials, latency and memory](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/scoring.html?family=gpt1&study=scoring-002#timings) · [Check token losses](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/scoring.html?family=gpt1&study=scoring-002#precision) · [Dataset CSV](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/studies/scoring-002/datasets.csv) · [Short JSON](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/scoring-001.json?download=true) · [Short CSV](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/scoring-001.csv?download=true) · [Full JSON](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/scoring-002.json?download=true) · [Full CSV](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/scoring-002.csv?download=true)

## 📚 Twelve sources · paired-005

[Compare the recipes](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/mixtures.html) · [Every run and log](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks.html?experiment=paired-005#transfer) · [Results JSON](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/blob/main/paired-005.json) · [Source revisions and terms](https://github.com/dmoliveira/transformer-forge-llms-from-scratch/blob/main/datasets/extension.json)

| Download weights | Stream | Config | Validation | Original test | Original top 1 |
|---|---:|---:|---:|---:|---:|
| [blend12-python](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/blend12-python.safetensors?download=true) | [Run](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=blend12-python) | [JSON](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/blend12-python.json) | 5.5889 | 5.7427 | 18.78% |
| [blend12-rust](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/blend12-rust.safetensors?download=true) | [Run](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=blend12-rust) | [JSON](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/main/blend12-rust.json) | 5.5889 | 5.7427 | 18.78% |

**What changed?** Both implementations continued from the same `mixed-python` checkpoint after 12,000 earlier updates. We chose the twelve-source recipe by final validation loss. Each row below starts from that same parent with a fresh optimizer. The full eight-run comparison recorded 94.0 minutes of worker time across training, test and generation. Test loss is in nats per token, lower is better.

| Original evaluation | Python validation | Python test | Rust validation | Rust test |
|---|---:|---:|---:|---:|
| Original four | 6.269 | 6.418 | 6.269 | 6.418 |
| Add literature | 6.271 | 6.420 | 6.271 | 6.420 |
| Add math | 5.772 | 5.920 | 5.772 | 5.920 |
| Add logic and science | 5.589 | 5.743 | 5.589 | 5.743 |

- Each run used a pool of 4 million token IDs, with 1,600 Adam updates of 128 targets each. That is 204,800 sampled training targets. Seed 73, peak learning rate 0.001, five warmup steps, cosine decay and dropout 0.1.
- The final pool is 55% original data, 10% additional English-PD and PG-19 books, 25% FineMath, OpenMathInstruct-2 and GSM8K, and 10% SynLogic and ARC. Both ARC subsets count separately.
- The original test used 128 windows per stream for 49,152 targets, including the repeated windows. The table compares the twelve-source recipe with the four-source control on the same inputs. Negative values mean the model predicted the text better.

| Original test loss change | Python | Rust |
|---|---:|---:|
| Original four | +0.118 | +0.118 |
| Additional literature | +0.026 | +0.026 |
| Mathematics | -1.878 | -1.878 |
| Logic and science | -0.998 | -0.998 |
| All sources | -0.675 | -0.675 |

**Can it reason?** We used a two-answer readout on ordering, reversed premises, Boolean and addition questions without further training. The last column requires both related answers to be right.

| Checkpoint | Correct | Accuracy | Both in pair |
|---|---:|---:|---:|
| Python | 512 / 1,024 | 50.00% | 0.00% |
| Rust | 512 / 1,024 | 50.00% | 0.00% |

The two ARC subsets share a source card, as do the two English-PD samples. RuleTaker and the derived proof exercises are separate studies. Low language loss on math text does not establish arithmetic ability. The separate [decision studies](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/decisions.html) fine-tune classifiers. Their scores do not describe these downloadable language models.

### ⚡ Timing and inference

| Worker | Train time | Train RSS | p50 | p95 | p99 | Generated tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| Python | 1188.3 s | 401.0 MiB | 402.7 ms | 1265.3 ms | 3979.1 ms | 27.9 |
| Rust | 251.8 s | 201.0 MiB | 35.7 ms | 256.2 ms | 383.6 ms | 198.3 |

Training time includes initialization and saving. The percentiles time 100 requests with eight input tokens and 16 generated tokens. The CPU was shared, so variation in elapsed time can be large. For a separate test with the **parent** model, batch size 16 plus a KV cache reduced CPU time per generated token by factors of 5.99× in Python and 5.07× in Rust. All greedy tokens matched the uncached reference. [Generation study](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/speed.html) · [Training study](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/devices.html)

A separate 14-stream training test started from the parent checkpoint. With an effective batch and microbatch of 16, median Apple M5 Pro GPU throughput divided by the one-thread CPU rate was 15.70× in Python and 10.61× in Rust. These three-repeat measurements reflect a busy shared machine. The [trial ranges and validation checks](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/devices.html) show how much the rates varied. These speed tests do not change the downloadable weights.

After [installing the project](https://github.com/dmoliveira/transformer-forge-llms-from-scratch/blob/main/README.md), choose either checkpoint in either runtime. The project verifies the weights and config against SHA-256 before inference.

```sh
python -m gpt.download blend12-python
python -m gpt.generate hf:blend12-python "The first example" --length 16 --kv-cache
source rust/env.sh
cargo build --locked --manifest-path rust/Cargo.toml
python -m gpt.generate hf:blend12-rust "The first example" --length 16 --kv-cache --rust rust/target/debug/transformer-forge
python -m gpt.playground hf:blend12-python hf:blend12-rust
```

**Measurement files** · [decoding-001](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/blob/main/decoding-001.json) · [decoding-002](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/blob/main/decoding-002.json) · [devices-001](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/blob/main/devices-001.json)

## 📦 Earlier checkpoints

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
- A sliding window keeps the last 32 tokens. Each training update uses four windows of 32 targets. Adam, five warmup steps, cosine decay, gradient clipping at 1.0, dropout 0.1 and seed 42 for the initial runs. The twelve-source comparison uses seed 73.
- Each weights file is 10,772,648 bytes. Use config.json for stories-10k and both baselines, and lower-lr.json for both lower-rate runs. Each mixed and blend12 checkpoint uses its matching JSON file. SHA256SUMS covers the weights and configurations. Optimizer state and corpora are excluded.
- Inspired by [Radford et al., 2018](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf). These are independently trained educational models, distinct from the original 116M-parameter GPT.

## 🔎 Limitations and provenance

Use these models for teaching, sampling experiments and implementation checks. They have no instruction tuning, retrieval, factuality evaluation or safety filtering. They can repeat phrases, invent facts, reflect biases or reproduce training fragments. The short runs often produce incoherent text. Avoid sensitive prompts and consequential decisions.

[Dataset revisions and source terms](https://github.com/dmoliveira/transformer-forge-llms-from-scratch/blob/main/datasets/catalog.json) include CDLA-Sharing-1.0 for TinyStories and CC BY-SA 3.0 / GFDL for Wikipedia, public-domain material per English-PD, and ODC-By 1.0 for FineWeb-Edu. No separate weights license has been specified. Energy use and emissions were not measured.

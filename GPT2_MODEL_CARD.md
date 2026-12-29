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

**2,692,736 parameters · 10.77 MB per checkpoint · English text completion**

Compare the first 400 steps with a 1,600-step continuation on books, mathematics, science and logic. The newer models use rotary positions. All checkpoints use a small custom decoder and a 32-token context. Expect repetition and unreliable answers.

## 🎯 What did the confidence test measure?

The [confidence report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/calibration.html) covers **separate, task-adapted RuleTaker classifiers**. They use a 256-position context and choose between two labels. A temperature fitted on 384 fresh calibration questions lowered mean log loss from 0.69620 to 0.69307 on 512 held-out questions. Python and Rust both predicted no throughout. That gives 50% accuracy and zero complete pairs. A 50/50 forecast costs 0.69315 nats. This result provides no evidence of improved reasoning by the downloadable language models.

The [two-example check](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/contextual.html) used another 384 claims. Both orders left the adapted classifiers at 50% accuracy and zero complete pairs. When the label meanings were reversed, they still chose the token “no” on every claim. All 384 interpreted answers changed. A separate [real-question reference](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/contextual.html#bank) with no demonstrations gained 71 and lost 67 answers. Its net improvement of four answers remains uncertain. The downloaded decoders were never fine-tuned by these score transformations.

## 🧮 Factored Adam · GPT-2 Mini

The [optimizer study](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/moment.html?family=gpt2&seed=73&arm=factored#memory) uses the same architecture and 32-token context. One 40,478 × 64 token matrix needs 2,590,592 values to remember its squared gradients. We replaced those values with 40,478 row means and 64 column means. The first moment stays dense.

**Selected seed 73.** Mean validation loss 6.13906 across trainers. Selection used 192 validation windows. The held-out results below cover 576 windows, 18,432 targets and 12 sources per scoring pass. Each fit used 48 updates of eight 32-token windows. The token IDs and parent were identical across trainers.

| Trainer | Train loss | Test loss | Perplexity | Top 1 | Top 5 | Weight bytes |
|---|---:|---:|---:|---:|---:|---:|
| [Python](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/moment.html?family=gpt2&seed=73&arm=factored&trainer=python&engine=python#compare) | 6.37686 | 6.20265 | 494.06 | 12.80% | 29.33% | 10,773,320 |
| [Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/moment.html?family=gpt2&seed=73&arm=factored&trainer=rust&engine=rust#compare) | 6.37686 | 6.20265 | 494.06 | 12.80% | 29.33% | 10,773,320 |

Across all three draws, mean test loss changed by +0.00013 nats/token vs dense Adam. Training stores 10,200,200 fewer optimizer bytes. The optimizer stays out of the inference file. Python and Rust produced identical selected weights.

Open the selected file in your browser or download it from the same page. [GPT-2 Python](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rotary-adam-factored-python) · [GPT-2 Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rotary-adam-factored-rust) · [Configuration and evidence](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/moment.html#records) · [Playground](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html#local-files)

## 🧮 Rank-eight projection · GPT-2 Mini

The [optimizer study](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/projection.html?family=gpt2&seed=137&arm=projected#memory) uses the same architecture and 32-token context. Projecting the 40,478 × 64 gradient to eight dimensions shrinks both Adam moments. The byte count includes the saved basis. The timed SVD still sees the full gradient.

**Selected seed 137.** Mean validation loss 6.16029 across trainers. Selection used 192 validation windows. The held-out results below cover 576 windows, 18,432 targets and 12 sources per scoring pass. Each fit used 48 updates of eight 32-token windows. The token IDs and parent were identical across trainers.

| Trainer | Train loss | Test loss | Perplexity | Top 1 | Top 5 | Weight bytes |
|---|---:|---:|---:|---:|---:|---:|
| [Python](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/projection.html?family=gpt2&seed=137&arm=projected&trainer=python&engine=python#compare) | 6.37315 | 6.22520 | 505.32 | 12.58% | 28.91% | 10,773,320 |
| [Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/projection.html?family=gpt2&seed=137&arm=projected&trainer=rust&engine=rust#compare) | 6.37315 | 6.22520 | 505.32 | 12.58% | 28.91% | 10,773,320 |

Across all three draws, mean test loss changed by +0.01752 nats/token vs dense Adam. Training stores 18,132,096 fewer optimizer bytes. The optimizer stays out of the inference file. Python and Rust produced identical selected weights.

**Experimental memory trade-off.** The retained directions captured 79.0% of squared gradient energy in GPT-1 and 93.5% in GPT-2, averaged over all refreshes. Test loss rose in every draw for both families. Inference still uses a full-size token table.

Open the selected file in your browser or download it from the same page. [GPT-2 Python](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rotary-adam-projected-python) · [GPT-2 Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rotary-adam-projected-rust) · [Configuration and evidence](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/projection.html#records) · [Playground](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html#local-files)

## 📚 Which documents should fill the training batch?

The [GPT-2 Mini selection study](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/dsir.html#quality) keeps 128 documents per source across twelve sources. One 33-token window per document gives 32 targets. The model has 2,692,736 parameters, two pre-normalized blocks, rotary positions and a final normalization, four heads, width 64, a tied 40,478-token table and a context of 32. Each trainer starts from the same twelve-source parent and takes **192 Adam updates** on 49,152 targets. The model predicts the next token. It has no chat template or instruction tuning.

**Validation selection.** Seed 137 had the lowest raw DSIR validation loss of four draws, 6.12305 nats/token over 192 windows, averaged across trainers and inference engines. We locked the selection before the test. The table reports average update loss and the 18,432 test targets. Inference with the same file gave identical test losses in Python and Rust.

| Trainer | Mean train | Test | Perplexity | Top 1 | Top 5 | Bytes |
|---|---:|---:|---:|---:|---:|---:|
| Python | 6.48998 | 6.18535 | 485.58 | 12.80% | 29.47% | 10,773,320 |
| Rust | 6.48998 | 6.18535 | 485.58 | 12.80% | 29.47% | 10,773,320 |

**How it compares.** Across all four draws, uniform selection scored 6.13735, raw DSIR 6.18751 and softened DSIR 6.15420. Lower is better. DSIR raised mean loss by 0.05016 versus uniform and improved 3/12 source averages. On the same test, the parent scored 6.24326 and the earlier BPE-dropout model 6.42846. Their training data or budgets differ. Historical data may contain similar passages. The study cannot establish an improvement in reasoning.

Try the selected weights in the browser ([Python](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rotary-dsir-python) · [Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rotary-dsir-rust)). The set spans both model families and both trainers. [Inspect training and generation times](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/dsir.html#timing) · [Run your local copy](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/dsir.html#records) · [Open the browser playground](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html#local-files) · [Get the configuration and full results](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/studies/dsir-001/report.json)

## 🧩 Seeded BPE-dropout pilot

The [BPE-dropout comparison](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/bpe.html) evaluates probability 0.1 with the existing vocabulary and deterministic test encoding. At equal targets, the equal-source mean test loss for GPT-2 rose by **0.0802 nats/token** versus ordinary BPE, while the equal-source mean loss on rare-word targets fell by **0.0989**. Averaged across both segmentation seeds and both trainers and inference runtimes, loss was **0.2713 nats lower** than the earlier mixed-replay checkpoint on the same two-source sample; the earlier checkpoint used different data and a different training objective. Ten of 128 test windows share exact spans with historical holdouts; the report includes a post-hoc 118-window sensitivity view. Pretraining exposure remains unknown.

The selected seed-137 candidate trains for **100 updates / 25,600 supervised targets**. On the original two-source test, its equal-source mean loss is **5.9936 nats/token**, averaged across both trainers and inference runtimes; rare-token top-1 is **zero of 1,021**. Seed **137** was selected using language validation for the equal-target dropout candidate. Try the selected weights in the browser ([Python](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rotary-bpe-dropout-python) · [Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rotary-bpe-dropout-rust)). The seedable tokenizer is implemented in Python; Python and Rust trainers consume the same plans.

## 🪜 Automatic curriculum pilot

The [automatic curriculum report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/curriculum.html) compares a validation-gated schedule with fixed and shuffled controls in Python and Rust. The gate never advanced in either model family or data-order seed, so the adaptive training plan contained no harder arithmetic targets. All tested checkpoints scored **0/64** on a new operand-range test; original pretraining exposure is unknown. The 95-window, equal-source language-validation rule selected data-order seed **73** for the GPT-2 adaptive candidate. Across both seeds and both trainers and runtimes, its mean language loss rose by **0.0653 nats/token** versus the earlier mixed-replay checkpoints on the same 96-window sample. The older runs used a continuous optimizer and different arithmetic sampling, so this comparison does not isolate the gate.

Try the selected weights in the browser ([Python](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rotary-curriculum-adaptive-python) · [Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rotary-curriculum-adaptive-rust)). See the [lessons and failures](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/lessons.html#note-curriculum-stall) for the stalled rule and next check.

## 🔁 Experimental mixed-rehearsal checkpoints

These checkpoints continue the twelve-source GPT-2 parent for **800 updates** with 3,200 arithmetic targets and 3,200 language targets. The selected data-order seed is **73**, chosen before reviewing test results by the lowest equal-source language-validation loss averaged across both trainers and inference runtimes (6.1870 nats/token on 95 validation windows).

On a separate 96-window language sample, mean loss increased from **6.2909 to 6.4149 nats/token** (+0.1240) relative to the parent. This regression is smaller than under arithmetic-only practice, but the parent still scores better on the equal-source mean. On the repeated bank, the mixed checkpoint lost two correct answers and gained one relative to arithmetic-only adaptation.

Both checkpoints answer **2 of 64** repeated arithmetic questions correctly and **0 of 64** fresh range-shift questions. The two adaptation seeds share the same pretrained parent. Prior pretraining exposure for the generated sums is unknown; these small tests do not establish general arithmetic ability.

[Interactive comparison](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/rehearsal.html) · [Report JSON](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/rehearsal-001.json?download=true) · [Answer timings](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/rehearsal-001.csv?download=true) · [Source metrics](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/rehearsal-datasets.csv?download=true) · [Lessons and failures](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/lessons.html#note-rehearsal-shift)

| Training implementation | Weights | Config | Browser |
|---|---|---|---|
| Python | [Download](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/gpt2-rotary-rehearsal-mixed-python.safetensors?download=true) | [JSON](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/gpt2-rotary-rehearsal-mixed-python.json) | [Try](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rotary-rehearsal-mixed-python) |
| Rust | [Download](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/gpt2-rotary-rehearsal-mixed-rust.safetensors?download=true) | [JSON](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/gpt2-rotary-rehearsal-mixed-rust.json) | [Try](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rotary-rehearsal-mixed-rust) |

After installing the project, either checkpoint can run in either runtime:

```sh
python -m gpt.download gpt2-rotary-rehearsal-mixed-python
python -m gpt.generate hf:gpt2-rotary-rehearsal-mixed-python "Q: 8+7? A: 15. Q: 12+13? A:" --length 4 --kv-cache
source rust/env.sh
cargo build --locked --manifest-path rust/Cargo.toml
python -m gpt.generate hf:gpt2-rotary-rehearsal-mixed-rust "Q: 8+7? A: 15. Q: 12+13? A:" --length 4 --kv-cache --rust rust/target/debug/transformer-forge
```

The experiment uses equal-length left-padded prompts; interactive prompts do not automatically reproduce that padding.

## 🧮 Experimental arithmetic-practice checkpoints

Two new checkpoints continue the twelve-source GPT-2 parent for **800 updates** on a single-answer-token objective. Python and Rust used the same starting weights and 6,400 sampled examples. On 64 held-out addition pairs, direct-answer accuracy changed from **0 to 3**; a constant chosen post hoc from the training-pair pool scored **2 of 64**. All direct answers became parseable.

The same adaptation increased equal-source mean language loss by **1.1508 nats per target** on 96 screened windows from twelve sources. All twelve sampled sources worsened. This is one seed and a short four-token output budget; it does not establish general arithmetic or reasoning ability. The generated questions were not screened against the original pretraining corpus. Keep the twelve-source parent for ordinary text.

[Interactive report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/practice.html) · [Training and evaluation JSON](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/practice-001.json?download=true) · [Answer timings CSV](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/practice-001.csv?download=true) · [Language-source CSV](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/practice-datasets.csv?download=true) · [Lessons and failures](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/lessons.html#note-practice-forgetting)

| Training implementation | Weights | Config | Browser |
|---|---|---|---|
| Python | [Download](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/gpt2-rotary-practice-arithmetic-python.safetensors?download=true) | [JSON](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/gpt2-rotary-practice-arithmetic-python.json) | [Try](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rotary-practice-arithmetic-python) |
| Rust | [Download](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/gpt2-rotary-practice-arithmetic-rust.safetensors?download=true) | [JSON](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/gpt2-rotary-practice-arithmetic-rust.json) | [Try](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rotary-practice-arithmetic-rust) |

Each checkpoint can run in either inference implementation after installing this repository:

```sh
python -m gpt.download gpt2-rotary-practice-arithmetic-python
python -m gpt.generate hf:gpt2-rotary-practice-arithmetic-python "Q: 8+7? A: 15. Q: 12+13? A:" --length 4 --kv-cache
source rust/env.sh
cargo build --locked --manifest-path rust/Cargo.toml
python -m gpt.generate hf:gpt2-rotary-practice-arithmetic-rust "Q: 8+7? A: 15. Q: 12+13? A:" --length 4 --kv-cache --rust rust/target/debug/transformer-forge
```

The study uses equal-length left-padded prompts. Normal interactive inference does not add that experimental padding, so its output may differ from the reported benchmark.

## 🔎 Screened results for the twelve-source checkpoints

[Inspect the exclusions](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/holdouts.html#inspect) · [Recomputed scores](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/rescore-001.json?download=true) · [Row selection](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/window-audit-001.json?download=true)

We kept the weights chosen by validation loss and evaluated them again. The original test contained 115 repeated windows or exact matches in training or validation material. The table below uses the remaining **1,421 windows and 45,472 next-token predictions**. Each of the twelve sources has equal weight. Lower loss in nats per token is better.

| Training recipe | Python loss | Rust loss | Python top 1 | Rust top 1 |
|---|---:|---:|---:|---:|
| Original four | 6.8521 | 6.8521 | 8.59% | 8.59% |
| Add books | 6.8519 | 6.8519 | 8.37% | 8.37% |
| Add math | 6.3339 | 6.3339 | 10.51% | 10.51% |
| Add logic and science | 6.2097 | 6.2097 | 12.20% | 12.20% |

- **Twelve versus four sources.** Loss fell by 0.642 nats. The paired 95% interval for the change was −0.664 to −0.620, resampling test rows within each source at fixed weights.
- **Tradeoff.** Loss fell by 1.914 on math and 0.884 on logic and science. It rose by 0.155 on the original four streams and 0.033 on the extra books.
- **Reasoning.** Each runtime got 508 of 1,024 decisions and 15 of 512 complete pairs right on a separate two-choice test. Next-token prediction alone does not show that the model can solve math problems.

The earlier validation set included one window that matched 28 original test rows. None of the four continuation schedules drew a complete matching test sequence during training. This exact-match check cannot rule out shared fragments, paraphrases or earlier exposure. We preserved the original tables below so readers can follow the selection.

**[Lessons and failures](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/lessons.html)** · Follow the corrected evaluation, cases where model accuracy collapsed and the next tests. [Download the log](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/lessons.csv?download=true) or [inspect the evidence hashes](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/lessons.json?download=true).

### 🧪 Separate lesson on sampling

How much training material fits in a 256-token context? [Move a window](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/records.html) and [compare three sampling policies](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/sampling.html) across 36 short runs. These models start from scratch with 56 updates each. The weights available here come from the longer 32-token runs.

- **GPT-2 Mini.** Python and Rust averaged 9.70794 nats with proportional sampling, 9.64997 with four windows per stream and 9.65837 with complete task records, over three seeds. Test loss weights the 12 screened sources equally. The 14-stream validation results are separate.
- **What failed.** Every run in both families got 128 of 256 ordering decisions right and zero complete pairs. At seed 137, [GPT-2 changed every answer twice](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/lessons.html#note-answer-switch) while accuracy stayed at 50%.
- **Cost.** The 36 runs totaled 2,016 updates and 1h 21m 12s of worker time. [Break down the stages](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/sampling.html?family=gpt2#clocks) and compare training, test and generation latency, throughput and peak process memory.

[Download the 36-row CSV](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/sampling.csv?download=true) · [Source counts](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/coverage-001.json?download=true) · [Proportional and balanced](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/sampling-001.json?download=true) · [Whole records](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/whole-001.json?download=true) · [Preparation timings](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/packing-001.json?download=true)

### ⏱️ Test speed with frozen GPT-2 weights

Both the Python and Rust scorers loaded `gpt2-rotary-blend12-python.safetensors`. We measured 96 windows, then all 1,421 screened windows. Each run used FP32, one CPU thread and the original 40,478-token vocabulary. The GPU used Apple Metal. There were 48 GPT-2 workers across the two sizes, with four trials per condition.

| Windows | Runtime | CPU 1 → 8, warm | CPU → GPU, warm | CPU → GPU, whole worker |
|---:|---|---:|---:|---:|
| 96 | Python | 0.86× | 3.30× | 0.92× |
| 96 | Rust | 1.31× | 3.35× | 0.89× |
| 1,421 | Python | 1.00× | 6.18× | 2.64× |
| 1,421 | Rust | 1.23× | 5.62× | 3.64× |

Ratios divide earlier time by new time in the same trial. Above 1× means the new setting took less time. We report the median of the four ratios. GPU comparisons use batch eight. The whole worker includes setup, warmup, scoring, output and shutdown. The host was shared.

- **Prediction check.** The ordered top five matched across methods and runtimes at all 45,472 positions. There were 5,556 first-choice hits and 12,797 top-five hits. Each position counts once.
- **Loss differences.** GPU scoring moved 673 individual target losses by more than 0.0001 nats. The largest gap was 0.0001853. No window mean moved by that much. The timing report pools positions. The language results above average sources equally.

[View GPT-2 trials, latency and memory](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/scoring.html?family=gpt2&study=scoring-002#timings) · [Check token losses](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/scoring.html?family=gpt2&study=scoring-002#precision) · [Dataset CSV](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/studies/scoring-002/datasets.csv) · [Short JSON](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/scoring-001.json?download=true) · [Short CSV](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/scoring-001.csv?download=true) · [Full JSON](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/scoring-002.json?download=true) · [Full CSV](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/scoring-002.csv?download=true)

## 📚 Twelve sources · paired-006

[Compare the recipes](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/mixtures.html) · [Every run and log](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks.html?experiment=paired-006#transfer) · [Results JSON](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/blob/main/paired-006.json) · [Source revisions and terms](https://github.com/dmoliveira/transformer-forge-llms-from-scratch/blob/main/datasets/extension.json)

| Download weights | Stream | Config | Validation | Original test | Original top 1 |
|---|---:|---:|---:|---:|---:|
| [gpt2-rotary-blend12-python](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/gpt2-rotary-blend12-python.safetensors?download=true) | [Run](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rotary-blend12-python) | [JSON](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/gpt2-rotary-blend12-python.json) | 6.0525 | 6.1769 | 12.43% |
| [gpt2-rotary-blend12-rust](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/gpt2-rotary-blend12-rust.safetensors?download=true) | [Run](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rotary-blend12-rust) | [JSON](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/main/gpt2-rotary-blend12-rust.json) | 6.0525 | 6.1769 | 12.43% |

**What changed?** Both implementations continued from the same `gpt2-rotary-python` checkpoint after 400 earlier updates. We chose the twelve-source recipe by final validation loss. Each row below starts from that same parent with a fresh optimizer. The full eight-run comparison recorded 85.7 minutes of worker time across training, test and generation. Test loss is in nats per token, lower is better.

| Original evaluation | Python validation | Python test | Rust validation | Rust test |
|---|---:|---:|---:|---:|
| Original four | 6.690 | 6.824 | 6.690 | 6.824 |
| Add literature | 6.687 | 6.824 | 6.687 | 6.824 |
| Add math | 6.171 | 6.298 | 6.171 | 6.298 |
| Add logic and science | 6.053 | 6.177 | 6.053 | 6.177 |

- Each run used a pool of 4 million token IDs, with 1,600 Adam updates of 128 targets each. That is 204,800 sampled training targets. Seed 73, peak learning rate 0.001, five warmup steps, cosine decay and dropout 0.1.
- The final pool is 55% original data, 10% additional English-PD and PG-19 books, 25% FineMath, OpenMathInstruct-2 and GSM8K, and 10% SynLogic and ARC. Both ARC subsets count separately.
- The original test used 128 windows per stream for 49,152 targets, including the repeated windows. The table compares the twelve-source recipe with the four-source control on the same inputs. Negative values mean the model predicted the text better.

| Original test loss change | Python | Rust |
|---|---:|---:|
| Original four | +0.166 | +0.166 |
| Additional literature | +0.032 | +0.032 |
| Mathematics | -1.946 | -1.946 |
| Logic and science | -0.885 | -0.885 |
| All sources | -0.647 | -0.647 |

**Can it reason?** We used a two-answer readout on ordering, reversed premises, Boolean and addition questions without further training. The last column requires both related answers to be right.

| Checkpoint | Correct | Accuracy | Both in pair |
|---|---:|---:|---:|
| Python | 508 / 1,024 | 49.61% | 2.93% |
| Rust | 508 / 1,024 | 49.61% | 2.93% |

The two ARC subsets share a source card, as do the two English-PD samples. RuleTaker and the derived proof exercises are separate studies. Low language loss on math text does not establish arithmetic ability. The separate [decision studies](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/decisions.html) fine-tune classifiers. Their scores do not describe these downloadable language models.

### ⚡ Timing and inference

| Worker | Train time | Train RSS | p50 | p95 | p99 | Generated tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| Python | 1014.9 s | 417.2 MiB | 42.5 ms | 172.1 ms | 255.6 ms | 249.5 |
| Rust | 713.1 s | 230.2 MiB | 43.3 ms | 317.2 ms | 452.0 ms | 163.4 |

Training time includes initialization and saving. The percentiles time 100 requests with eight input tokens and 16 generated tokens. The CPU was shared, so variation in elapsed time can be large. For a separate test with the **parent** model, batch size 16 plus a KV cache reduced CPU time per generated token by factors of 6.66× in Python and 5.87× in Rust. All greedy tokens matched the uncached reference. [Generation study](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/speed.html) · [Training study](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/devices.html)

A separate 14-stream training test started from the parent checkpoint. With an effective batch and microbatch of 16, median Apple M5 Pro GPU throughput divided by the one-thread CPU rate was 14.06× in Python and 13.65× in Rust. These three-repeat measurements reflect a busy shared machine. The [trial ranges and validation checks](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/devices.html) show how much the rates varied. These speed tests do not change the downloadable weights.

After [installing the project](https://github.com/dmoliveira/transformer-forge-llms-from-scratch/blob/main/README.md), choose either checkpoint in either runtime. The project verifies the weights and config against SHA-256 before inference.

```sh
python -m gpt.download gpt2-rotary-blend12-python
python -m gpt.generate hf:gpt2-rotary-blend12-python "The first example" --length 16 --kv-cache
source rust/env.sh
cargo build --locked --manifest-path rust/Cargo.toml
python -m gpt.generate hf:gpt2-rotary-blend12-rust "The first example" --length 16 --kv-cache --rust rust/target/debug/transformer-forge
python -m gpt.playground hf:gpt2-rotary-blend12-python hf:gpt2-rotary-blend12-rust
```

**Measurement files** · [decoding-001](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/blob/main/decoding-001.json) · [decoding-002](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/blob/main/decoding-002.json) · [devices-001](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/blob/main/devices-001.json) · [decisions-001](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/blob/main/decisions-001.json) · [decisions-002](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/blob/main/decisions-002.json) · [active-001](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/blob/main/active-001.json) · [rules-001](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/blob/main/rules-001.json) · [steps-001](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/blob/main/steps-001.json) · [arithmetic-001](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/blob/main/arithmetic-001.json) · [arithmetic-002](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/blob/main/arithmetic-002.json) · [Optimizer comparison](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/blob/main/arithmetic-comparison.json)

The [arithmetic repeat](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/arithmetic.html#precision) matched all 6,144 Python and Rust decisions after aligning optimizer operations. These are task-specific results from three fine-tuning seeds. [RuleTaker](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/rules.html) and [proof steps](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/proofs.html) are separate reasoning experiments. Neither stream enters the published language checkpoints.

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
- Each run in paired-004 starts from scratch with seed 73, batch size 4, dropout 0.1 and 400 Adam updates. Learning rate warms up for five updates to 0.001 and then decays by cosine. Total exposure is 51,200 targets per run.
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

English next-token prediction only. The models may generate incorrect, biased or offensive material. The short runs, small context, bounded samples and single seed limit generalization. No chat tuning, safety training or production evaluation was performed. Review source licenses and attribution requirements before redistribution.

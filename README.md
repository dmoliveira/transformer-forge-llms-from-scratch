<p align="center">
  <img src="docs/assets/forge.png" alt="Transformer Forge — language models from scratch" width="100%">
</p>

# Transformer Forge

[🧭 Technique atlas](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/techniques.html) · [🗂️ Data atlas](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/corpora.html) · [Prioritized experiments](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/techniques.html#queue) · [Research issues](https://github.com/dmoliveira/transformer-forge-llms-from-scratch/issues?q=is%3Aissue%20label%3Aresearch)

**[▶ Try 39 published checkpoints in the browser](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html)** · [🤗 GPT-1 weights](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m) · [🤗 GPT-2 weights](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini) · [GPT-1 card](MODEL_CARD.md) · [GPT-2 card](GPT2_MODEL_CARD.md)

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

[📊 Benchmarks](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks.html) · [📖 Training guide](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/guide.html) · [🧠 Attention lab](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/#mask) · [📚 References](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/references.html) · [🗃️ Datasets](datasets/README.md) · [📝 Release notes](CHANGELOG.md)

[📓 Lessons and failures](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/lessons.html) · [🧪 Experiment sequence](EXPERIMENTS.md) · [📏 Measurement protocol](BENCHMARKS.md)

### 🎬 Learn with a worked example

[Inside one prediction](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/workshop.html) follows a single word through masking, attention, loss and cache reuse. Watch the [48-second animation](docs/lessons/one-prediction.mp4), try the four exercises, then [check the benchmark](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/workshop.html#evidence) where better average loss hides a regression on stories.

[19 video lessons](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/references.html#watch) · [Search 153 sources and export BibTeX](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/references.html#bibliography) · [Animation source](media/README.md)

## 📚 Books, math and reasoning

[Explore the library](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/data.html) · [Try 56 matched steps](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/data.html?lesson=balanced-56#combined) · [Build a training command](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/data.html#combined) · [Set up the drive](datasets/README.md#train-on-all-13-sources) · [Reproduce the studies](EXPERIMENTS.md#4--books-math-and-logic)

- **226,308,279 training tokens** across 13 streams. The original four contribute 12 million. More English-PD and PG-19 books, FineMath, OpenMathInstruct-2, GSM8K, SynLogic, ARC Easy and Challenge, and RuleTaker add 214,308,279.
- **An optional 14th stream** expresses 32,601 RuleTaker training theories as 121,548 checked deductions. Its 5,618,580 tokens reuse the same facts. The [offline lesson](datasets/README.md#offline-lesson) gives every stream equal time in a 56-step run.
- **Start small.** A 144,080-byte file holds the exact windows for that lesson. Build it once, then disconnect the drive and replay the same input in both trainers.

### 🔎 What leaks into a longer context?

[Inspect every start](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/context-screen.html#map) · [Compare Python and Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/context-screen.html#cost) · [Reproduce the screen](CONTEXT_SCREEN.md)

- All **1,013** possible logic windows in the expansion test file matched expanded validation. Of those, **368** also matched planned training. We excluded the source from the long-context sample.
- We retained **124 windows from 23 record fragments** for comparing identical targets at 32, 64 and 128 tokens. This screens the specific training plans and held-out panels. Full-corpus overlap remains open.
- Direct and rolling checks agreed on every start. The latter needs 35,134 lookups per pass, down from 3,083,934. [Download counts by dataset](docs/studies/context-screen-001/sources.csv).

### 📊 What did the extra data change?

[🔎 Screened results](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/holdouts.html) · [Original mixtures](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/mixtures.html) · [GPT-1 runs](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks.html?experiment=paired-005) · [GPT-2 runs](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks.html?experiment=paired-006) · [Python](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks-python.html?experiment=paired-006) · [Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks-rust.html?experiment=paired-006)

The separate [10B-token plan](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/data.html#next-steps) now has **900M packed training IDs** across nine sources. We verified all 96 input files and [recovered an empty reasoning split](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/data.html#pack-recovery). The two collections overlap. Keep their totals separate. The numbers below use the completed 12-source runs.

Each recipe starts from the same parent within its family. Every run took 1,600 updates and saw 204,800 targets. We chose the 12-source models by validation loss. The table shows **screened test loss** in nats per token across 45,472 predictions. Each source gets equal weight. Lower is better.

| Training mixture | GPT-1 Python | GPT-1 Rust | GPT-2 Python | GPT-2 Rust |
|---|---:|---:|---:|---:|
| Original four | 6.459 | 6.459 | 6.852 | 6.852 |
| Add books | 6.460 | 6.460 | 6.852 | 6.852 |
| Add math | 5.971 | 5.971 | 6.334 | 6.334 |
| Add logic and science | **5.782** | **5.782** | **6.210** | **6.210** |

- **Why the scores changed.** We excluded 115 rows that repeated or appeared in training or validation material. One validation window matched 28 original test rows. No complete test sequence matched a sampled window in the four continuations. [Inspect every exclusion](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/holdouts.html#inspect) or [download the 20 evaluations](docs/studies/rescore-001/report.json).
- **Biggest gain on math text.** Four to twelve sources reduced math loss by 1.846 for GPT-1 and 1.914 for GPT-2. Loss rose on the original four by 0.102 and 0.155. Compare within a family because the parent models had different training budgets.
- **Reasoning remains difficult.** The 12-source models scored 512/1,024 and 508/1,024 on separate yes/no questions. Only 0 and 15 of 512 pairs had both answers right. Examine [ordering shortcuts](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/decisions.html), [arithmetic](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/arithmetic.html), [RuleTaker](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/rules.html) and [missing premises](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/proofs.html).
- **Python and Rust matched 800/800 sampled continuations** across the two studies. Download the validation-selected weights or [try GPT-1](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=blend12-python) and [GPT-2](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rotary-blend12-rust) in the browser.

### 🧪 What fits in 56 steps?

Each run started from scratch. We sampled 14,336 targets from the same 14 streams and scored 45,472 held-out targets across 12 sources. Each cell averages seeds 73, 137 and 211. Lower loss is better.

| Mean test loss | Proportional | Balanced | Δ vs proportional | Whole records | Δ vs balanced |
|---|---:|---:|---:|---:|---:|
| GPT-1 · Python | 9.86757 | 9.80428 | −0.0633 | 9.79785 | −0.0064 |
| GPT-1 · Rust | 9.86757 | 9.80428 | −0.0633 | 9.79785 | −0.0064 |
| GPT-2 · Python | 9.70794 | 9.64997 | −0.0580 | 9.65837 | +0.0084 |
| GPT-2 · Rust | 9.70794 | 9.64997 | −0.0580 | 9.65837 | +0.0084 |

Moving 39 starts raised complete task coverage from 45/84 to 84/84. With the same source allocation, mean test loss fell by 0.0064 nats on GPT-1 and rose by 0.0084 on GPT-2. Both runtimes agreed on the direction at every seed. The 36 runs totaled 2,016 updates and 1h 21m 12s of worker time.

[Compare all 36 runs](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/sampling.html) · [Where the time went](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/sampling.html#clocks) · [See complete records](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/records.html) · [Download the CSV](docs/studies/sampling.csv) · [Repeat the study](BENCHMARKS.md#three-ways-to-spend-56-updates)

### 🧩 Can a worked example help?

We tested the same 64 generated sums with an answer-only, worked or unrelated example. The six early 256-position checkpoints produced no digits in 2,304 continuations. On the more extensively trained 32-position GPT-2 checkpoint, the answer-only prompt produced 29 parseable numbers out of 64 and none was correct. The worked example changed all 64 continuations but produced no parseable answers. Python and Rust matched on all 1,536 paired sequences across both studies.

The early checkpoints had only 56 training updates. The 32-position models used a four-token output budget, which can cut off a derivation. These generated sums have not been individually screened against pretraining. [Inspect both tests and their raw numeric logs](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/prompting.html) · [Read the failure notes](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/lessons.html#note-prompt-collapse)

### 🧮 Factoring Adam’s second moment

**Run or download the selected file** · [GPT-1 Python](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=adam-factored-python) · [GPT-1 Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=adam-factored-rust) · [GPT-2 Python](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rotary-adam-factored-python) · [GPT-2 Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rotary-adam-factored-rust)

Both trainers wrote identical weights within each family. The playground lists one checkpoint per family for this study. Choose the training file to open its download and experiment record. The browser can also [verify a renamed copy offline](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html#local-files).

[Explore the report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/moment.html#quality) · [Memory](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/moment.html#memory) · [Dataset losses](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/moment.html#learning) · [Python and Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/moment.html#compare) · [Timing](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/moment.html#timing) · [Design](MOMENT_PLAN.md)

One 40,478 × 64 token matrix needs 2,590,592 values to remember its squared gradients. We replaced those values with 40,478 row means and 64 column means. The first moment stays dense. The change saved **10,200,200 bytes of optimizer state** in each model. The measured process peaks include the rest of training as well.

| Family | Optimizer bytes | Dense validation | Factored validation | Dense test | Factored test | Test Δ |
|---|---:|---:|---:|---:|---:|---:|
| GPT-1 Mini | 21,540,864 → 11,340,664 | 5.70836 | 5.70879 | 5.76923 | 5.76946 | +0.00023 |
| GPT-2 Mini | 21,525,504 → 11,325,304 | 6.14382 | 6.14297 | 6.20675 | 6.20688 | +0.00013 |

- **Budget.** 24 runs × 48 updates. Each sees 12,288 targets from the same 12 sources. The table averages three draws. Lower loss is better.
- **Source sensitivity.** GPT-2 improved on both ARC sets. Test loss rose on all ten other sources. [Change the scoring weights](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/moment.html#sensitivity) without retraining.
- **Implementation check.** 12/12 matched pairs ended with identical parameters. All update losses agreed exactly in 12/12 pairs.
- **Time.** Training 15m 40s · Scoring 48m 37s · Generation 59m 32s. The 120 workers took 2h 03m 49s in total on a shared host. Their process CPU time totaled 10m 40s. Avoid speed rankings from this run.

### 🧩 Can a small adapter learn arithmetic?

[Explore all eight answers](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/adapter.html#groups) · [Compare 12 sources](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/adapter.html#retention) · [Timings](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/adapter.html#timing) · [Watch LoRA explained by Edward Hu](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/references.html#watch-adapter)

**No method solved all eight questions for any held-out operand group in either model family.** The task uses two output choices. Eight correct answers on the same operands count as one solved group. Each mean spans three orders of the same training rows. An always-yes answer earns 50% accuracy and solves zero groups. LoRA preserved language performance best among the three updates. It raised mean language loss by 0.00274 for GPT-1 and 0.00575 for GPT-2.

[Why accuracy stayed near 50%](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/adapter.html#opposite-answers) · When ‘more’ changed to ‘less’, LoRA kept the same answer on 346/384 GPT-1 and 329/384 GPT-2 in-range pairs. On larger addends the counts rose to 375 and 366. Counts pool three orders once each.

| Decoder | Updated weights | In-range accuracy | All eight /32 | Larger addends /32 | Language loss |
|---|---|---:|---:|---:|---:|
| GPT-1 | Frozen | 50.0% | 0.00 | 0.00 | 5.80899 |
| GPT-1 | Dense Q/V | 50.7% | 0.00 | 0.00 | 5.84795 |
| GPT-1 | LoRA | 50.5% | 0.00 | 0.00 | 5.81173 |
| GPT-1 | Transformer body | 49.9% | 0.00 | 0.00 | 6.06598 |
| GPT-2 | Frozen | 49.2% | 0.00 | 0.00 | 6.24326 |
| GPT-2 | Dense Q/V | 51.3% | 0.00 | 0.00 | 6.33285 |
| GPT-2 | LoRA | 50.7% | 0.00 | 0.00 | 6.24901 |
| GPT-2 | Transformer body | 50.4% | 0.00 | 0.00 | 6.81649 |

- **Training cost.** Rank four updates 2,048 query and value parameters across both blocks. Updating the same slices directly takes 16,384. An adapter stores 8,192 bytes of FP32 values and needs the original model to run.
- **Uncertainty.** Paired differences in the percentage of groups solved were +0.00 pp [+0.00, +0.00] for GPT-1 and +0.00 pp [+0.00, +0.00] for GPT-2. Brackets give 95% percentile intervals across operand groups.
- **Reproducibility.** Python and Rust produced matching final weights in 18/18 pairs and identical losses through every step in 18/18. For the 20 distinct files, the engines disagreed on 0/10,240 answers and 0/11,520 greedy continuations. The largest absolute differences were 0 for answer margins and 0 for 368,640 per-token losses.
- **Time.** The 36 fits used 900 updates each. The 156 workers took 20m 7s of combined wall time and 10m 24s of process CPU time. Peak sampled memory reached 303.9 MiB. Worker totals exclude setup of the study, verification pilots and offline analysis. The supervised files stay local. [Download the evidence](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/adapter.html#records) or [reproduce the comparison](BENCHMARKS.md#query-and-value-adapters).

### 🧮 Projecting the tied token gradient

**Stream or download the validation selection** · [GPT-1 Python](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=adam-projected-python) · [GPT-1 Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=adam-projected-rust) · [GPT-2 Python](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rotary-adam-projected-python) · [GPT-2 Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rotary-adam-projected-rust)

Each pair produced identical bytes. Select the training file to see its own record while keeping the inference engine independent.

[Explore the report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/projection.html#quality) · [Memory](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/projection.html#memory) · [Dataset losses](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/projection.html#learning) · [Python and Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/projection.html#compare) · [Timing](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/projection.html#timing) · [Design](PROJECTION_PLAN.md)

**Keep dense Adam as the quality control.** The retained directions captured 79.0% of squared gradient energy in GPT-1 and 93.5% in GPT-2, averaged over all refreshes. Test loss rose in every draw for both families. The three decompositions per projected run accounted for 46.1% of GPT-1 optimizer CPU time and 45.4% of GPT-2 optimizer CPU time.

Projecting the 40,478 × 64 gradient to eight dimensions shrinks both Adam moments. The byte count includes the saved basis. The timed SVD still sees the full gradient. The change saved **18,132,096 bytes of optimizer state** in each model. The measured process peaks include the rest of training as well.

| Family | Optimizer bytes | Dense validation | Projected validation | Dense test | Projected test | Test Δ |
|---|---:|---:|---:|---:|---:|---:|
| GPT-1 Mini | 21,540,864 → 3,408,768 | 5.70836 | 5.71876 | 5.76923 | 5.77951 | +0.01029 |
| GPT-2 Mini | 21,525,504 → 3,393,408 | 6.14382 | 6.16172 | 6.20675 | 6.22427 | +0.01752 |

- **Source sensitivity.** The original four sources averaged -0.00344 nats per token for GPT-1 and -0.00247 for GPT-2. The eight additional sources averaged +0.01715 and +0.02752. The two ARC sets had the largest increases in both families.

- **Budget.** 24 runs × 48 updates. Each sees 12,288 targets from the same 12 sources. The table averages three draws. Lower loss is better.
- **Implementation check.** 12/12 matched pairs ended with identical parameters. All update losses agreed exactly in 12/12 pairs.
- **Time.** Training 41m 27s · Scoring 04m 22s · Generation 03m 20s. The 120 workers took 49m 09s in total on a shared host. Their process CPU time totaled 09m 04s. Avoid speed rankings from this run.

### 📚 Does matching educational text help?

[Compare the 48 runs](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/dsir.html#quality) · [Training data](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/dsir.html#sampler) · [Python and Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/dsir.html#runs) · [Timing](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/dsir.html#timing) · [Download CSV](docs/studies/dsir-001/runs.csv)

We gave all 12 sources the same number of places in a training run. Uniform sampling filled them at random. DSIR favored documents that looked like FineWeb-Edu. Softening the weights made that preference less extreme. Each run used **192 updates and 49,152 targets**. Lower test loss is better.

| Mean test loss | Uniform | DSIR | Softened | DSIR − uniform |
|---|---:|---:|---:|---:|
| GPT-1 · Python | 5.69249 | 5.73999 | 5.71503 | +0.04750 |
| GPT-1 · Rust | 5.69249 | 5.73999 | 5.71503 | +0.04750 |
| GPT-2 · Python | 6.13735 | 6.18751 | 6.15420 | +0.05016 |
| GPT-2 · Rust | 6.13735 | 6.18751 | 6.15420 | +0.05016 |

- **Closer text, higher loss.** DSIR lowered the average feature distance to a separate education sample from 0.4929 to 0.4292. Uniform sampling beat raw DSIR on all four draws in both families. FineWeb-Edu loss fell by 0.0013 and 0.0132, while SynLogic loss rose by 0.1380 and 0.2134 respectively.
- **Same files, same results.** On identical weights, Python and Rust matched all 995,328 target losses and 31,104 greedy continuations, including the parent and earlier checkpoints. The two trainers produced slightly different weights.
- **Time and scope.** 9,216 updates took 11m 12s in training workers. All 360 workers took 2h 44m 23s in total, including setup, validation, test scoring and generation. The host was busy. Each cell averages four draws and both inference engines on the same 18,432 test targets. [See the limits](BENCHMARKS.md#twelve-source-importance-resampling).

### 🎯 Did calibration improve reasoning?

- [Temperature scaling](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/calibration.html#quality) reduced binary log loss from **0.69620 to 0.69307** on 512 questions. The 256-position GPT-2 Mini classifiers kept saying “no.” A constant 50/50 forecast scored 0.69315.
- [Two labeled examples](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/contextual.html#orders) left accuracy at **50%** on 384 new claims. The Python and Rust models picked the same token after we reversed the label meanings. All 384 interpreted answers changed. Neither model got both claims right on any theory.
- [A separate reference bank](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/contextual.html#bank) moved the no-example result from **192 to 196 correct** and **0 to 19 complete pairs**. It gained 71 answers and lost 67. The paired 95% interval includes zero. This exploratory result needs replication.

All three checks use fixed weights. The reports separate confidence, independent answers, paired outcomes and the cost of extra predictions. [Watch a calibration lesson](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/references.html#watch-calibration) or [recompute the results](BENCHMARKS.md#frozen-confidence-calibration).

### 🔍 Choose a checkpoint and measure a run

In the [playground](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html), choose a model from the menu. Choose **Browse** to filter by family, trainer or seed. Try `gpt-2 dsir`, choose a checkpoint, then generate twice with the same settings to compare a first download with a warm run. Expand **Per token after setup** to inspect latency and save a JSON trace without prompt text, generated text or local filenames. The percentiles describe this one request. The study reports cover repeated measurements.

### 📂 Open a trained model from disk

[Open the browser playground](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html#local-files). Choose a published Forge Mini `.safetensors` file or a validation-selected checkpoint from the curriculum, BPE-dropout or DSIR study. The page checks the file’s SHA-256 digest and identifies the architecture, trainer and study even if the file has been renamed. You can also choose the pinned `datasets/tokenizer.json` to avoid downloading model assets. The page and inference worker still need to load.

The browser runs a JavaScript decoder locally. Weights and prompts stay on the device. For native inference with the same files, place `weights.safetensors` and its matching `config.json` in a run directory and start `python -m gpt.playground runs/my-checkpoint` after building Rust and sourcing `rust/env.sh`. [Open the local page](http://127.0.0.1:8787/) to select Python or Rust. Both views stream completions and display model size, input and output tokens, first-token time, generation speed and total elapsed time.

### 🧩 What did BPE-dropout change?

[Explore the BPE-dropout report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/bpe.html). At **25,600 targets**, dropout raised equal-source mean test loss versus ordinary BPE by **0.1000 nats for GPT-1** and **0.0802 for GPT-2**, while the equal-source mean loss on rare-word targets fell by **0.0458** and **0.0989**. Rare-token top-1 remained at one of 1,021 for GPT-1 dropout and zero for GPT-2; both controls scored zero. Both segmentation seeds share one pretrained parent per family. On the same selected source text, ordinary BPE took **222 updates** and dropout took **271–272**. A later audit found historical overlaps in ten of 128 test windows; the report retains the original sample and adds a separate 118-window sensitivity view. The paper's translation results do not establish the outcome for this small language-model pilot. [Watch a tokenizer lesson](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/references.html#watch-tokenizer).

The [GPT‑1](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m) and [GPT‑2](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini) model cards include direct weight and configuration downloads for both trainers. The Python client verifies each file against the pinned Hub revision. After setup, run the selected BPE-dropout models side by side with either inference engine.

```sh
source .venv-gpt/bin/activate
source rust/env.sh
python -m gpt.playground \
  hf:bpe-dropout-python hf:bpe-dropout-rust \
  hf:gpt2-rotary-bpe-dropout-python hf:gpt2-rotary-bpe-dropout-rust
```

Open [the local playground](http://127.0.0.1:8787/) to switch engines. Try the other selections directly in the browser with [GPT‑1 curriculum](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=curriculum-adaptive-python) or [GPT‑2 importance resampling](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rotary-dsir-rust). The selection uses validation loss. Several experimental updates hurt held-out performance.

### 🪜 Did an automatic curriculum help?

[Explore the automatic curriculum report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/curriculum.html). The validation gate **never advanced** in either model family or data-order seed, leaving the adaptive runs without hard arithmetic targets. Every tested checkpoint scored **0/64** on a new range-shift bank; prior pretraining exposure is unknown. On the same 96 language windows, mean adaptive loss increased by **0.0411 nats/token for GPT-1** and **0.0653 for GPT-2** versus the earlier mixed-replay run. That historical comparison also changes optimizer restarts and sampling. The report records per-question gains and losses, 800 updates per worker, and matched Python/Rust timing and memory.

### 🔁 Can language rehearsal reduce forgetting?

[Explore the matched replay report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/rehearsal.html). Across two data-order seeds, mixing half language examples reduced the mean language-loss increase versus the parent from **0.996 to 0.076 nats/token** for GPT-1 and **1.166 to 0.141** for GPT-2, on 96 screened windows. All arms still scored **0/64** on fresh range-shift sums. GPT-1 TinyStories loss worsened slightly versus arithmetic-only practice at one seed. Both training and inference runtimes produced the same tested continuations. [Try the validation-selected GPT-1](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=rehearsal-mixed-python) or [GPT-2](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rotary-rehearsal-mixed-python) checkpoint.

### 🧮 What did arithmetic practice change?

[Explore the matched training report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/practice.html): on 64 held-out addition pairs, GPT-1 improved from **0 to 2 correct** and GPT-2 from **0 to 3**. A post-hoc constant selected from training pairs scored **2 of 64**. On a small 96-window sample, mean language loss rose by **1.0527** and **1.1508 nats per target**, respectively. Both trainers and inference runtimes agreed on generated answers. This one-seed test shows a tradeoff, not a demonstrated general reasoning gain.

### 📓 When the same score hides a failure

At seed 137, GPT-2 answered yes to every ordering question, then no to every question, then yes to every question again. Each change lost 128 previously correct answers and gained 128 others in both Python and Rust. Accuracy stayed at 50%. No run solved even one of the 128 pairs in both directions.

[Inspect the changed answers](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/sampling.html?family=gpt2&seed=137#ordering) · [Browse lessons and failures](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/lessons.html) · [CSV](docs/studies/lessons.csv) · [Evidence hashes](docs/studies/lessons.json)

### ⏱️ Does faster scoring save time?

Testing took 44 of 81 minutes in the sampling study. We froze the released twelve-source checkpoints and compared three settings. Both runtimes loaded the same weights. The **96 fresh workers** took **1h 1m 59s** in total. The two test sizes overlap.

| Windows | Model | CPU 1 → 8, warm | CPU → GPU, warm | CPU → GPU, whole worker |
|---:|---|---:|---:|---:|
| 96 | GPT-1 | 1.76× / 1.58× | 2.63× / 2.45× | 1.05× / 1.14× |
| 96 | GPT-2 | 0.86× / 1.31× | 3.30× / 3.35× | 0.92× / 0.89× |
| 1,421 | GPT-1 | 0.68× / 1.13× | 8.66× / 6.13× | 3.40× / 3.32× |
| 1,421 | GPT-2 | 1.00× / 1.23× | 6.18× / 5.62× | 2.64× / 3.64× |

Each cell shows **Python / Rust**. Values divide prior time by new time within each trial. The median of four ratios is shown. Above 1× means less time. Device comparisons hold the batch at eight.

- **A smaller job got slower.** On 96 windows, GPU scoring more than tripled GPT-2’s warmed rate in both runtimes. With loading, warmup and output included, both worker ratios fell below 1×. On all 1,421 windows the whole-worker GPT-2 ratios rose to 2.64× in Python and 3.64× in Rust. These measurements reflect a shared machine.
- **The rankings held.** Both runtimes returned the same ordered top five at all 45,472 positions per model in the full test. GPU losses moved by over 0.0001 nats at 1,984 GPT-1 positions and 673 GPT-2 positions. No 32-target window mean crossed that marker.

[Inspect batches and peak memory](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/scoring.html?study=scoring-002#timings) · [Check each source](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/scoring.html?study=scoring-002#precision) · [Inspect the latency spike](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/scoring.html?family=gpt2&trace-policy=single&trace-trial=4&batch=58#trace) · [Dataset CSV](docs/studies/scoring-002/datasets.csv) · [Repeat the tests](BENCHMARKS.md#timing-frozen-checkpoint-evaluation)

### ⚡ Where did the compute savings come from?

| Workload | Change | Python | Rust |
|---|---|---:|---:|
| GPT-1 Mini generation | KV cache + batch 16 | 5.99× | 5.07× |
| GPT-2 Mini generation | KV cache + batch 16 | 6.66× | 5.87× |
| Two-answer fine-tuning | Train 68 active token rows | 1.34× | 1.56× |

These factors divide baseline CPU time by optimized CPU time per generated token or per training question. Generation uses the parent checkpoints, 96 eight-token prompts and 16 greedy tokens per request. Every token matched. All six active-row comparisons restored identical model parameters. The row reduction requires a known, closed vocabulary. Batching improves throughput when requests can run together. A single browser request uses caching and rebuilds state when the context slides.

**Preparing shared inputs.** One sweep cut training-file reads for six plans from 68 to 14. Median process CPU time fell from 2.046 to 0.353 seconds (5.79×) and median elapsed time from 9.996 to 1.584 seconds (6.31×). All 48 plan hashes matched. This [preparation study](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/sampling.html#efficiency) used a local copy and a common reader for both trainers.

**What about Apple Silicon?** On the shared M5 Pro with a microbatch of 16, GPU throughput ranged from 6,281 to 8,584 training targets/s across four model and runtime medians. The one-thread CPU medians ranged from 460 to 809. The paired ratios were 10.61× to 15.70×. See all three repeats per setting before planning a run. The busiest trial can have a very different result.

[Estimate whole-job savings](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/speed.html#budget) · [Generation and cache study](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/speed.html) · [CPU and Apple GPU training](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/devices.html) · [Fine-tuning cost](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/decisions.html#active-cost) · [Measurement protocol](BENCHMARKS.md)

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

To try the 12-source models, activate the same environment. Either implementation can run either checkpoint.

```sh
python -m gpt.generate hf:blend12-python "A small robot" --length 16 --kv-cache
source rust/env.sh
cargo build --locked --manifest-path rust/Cargo.toml
python -m gpt.generate hf:gpt2-rotary-blend12-rust "A small robot" --length 16 --kv-cache --rust rust/target/debug/transformer-forge
```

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
source rust/env.sh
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

### 🔎 From paper to evidence

Follow [rotary position embeddings](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/techniques.html#position-check) from [RoFormer §3.2](https://arxiv.org/abs/2104.09864) to the [Python and Rust code](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/techniques.html#t-B06). With 400 updates in each run, the switch raised test loss by 0.0154 nats/token in the GPT-1 continuation and lowered it by 0.0407 in GPT-2 training from scratch. Both runtimes agreed to four decimals. The two suites use the same test inputs, but their starting points and training pools differ. The result cannot establish which family benefits more.

The [atlas](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/techniques.html#catalog) separates 40 measured entries, 15 other components in code and 100 planned experiments, including 20 with pilots. Open any row for the source, control and limitations. The linked source snapshot documents the implementation at review time. Use the [revision audit](BENCHMARKS.md#study-source-revisions) for historical reruns. The [bibliography](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/references.html#bibliography) distinguishes method papers, background readings and API guides. Download the filtered list in BibTeX or CSV.

### 🧭 Choose an experiment

Use the [experiment planner](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/strategies.html) to start with a question. Each of the [20 research plans](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/techniques.html#studies) connects a conference paper to a Forge baseline, a controlled comparison and a Python–Rust consistency check. Download a plan as JSON or collect the [25 papers](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/references.html#study-sources) as BibTeX.

| Question | First comparison | What to check |
|---|---|---|
| [Can we trust the confidence?](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/strategies.html#plan-83) | Temperature scaling on frozen yes/no scores | Accuracy should stay fixed while calibration can change. |
| [Can training use less memory?](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/strategies.html#plan-85) | Factor one Adam statistic on the tied embedding | Measure peak memory as well as optimizer state. |
| [Will a longer input help?](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/strategies.html#plan-89) | ALiBi at several clue distances | Check visible length and retrieval alongside loss. |
| [Can we shrink the cache?](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/strategies.html#plan-94) | KIVI with a full-precision residual region | Count packed slots, metadata and output drift. |
| [Do extra steps help?](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/strategies.html#plan-98) | Least-to-most decomposition | Count every call and require all subproblems to pass. |

One reason to check multiple outcomes comes from [balanced sampling](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/sampling.html#quality). Across three seeds, the 56-update comparison lowered equal-source test loss in both language families while top-1 accuracy fell. The [DSIR experiment](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/dsir.html) holds the source allocation fixed to isolate document selection within each stream.

### 🎥 Video walkthroughs

The [learning library](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/references.html) connects lessons to experiments. Start with a visual explanation or dive into the [sparse attention](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/references.html#routing) and [JEPA](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/references.html#latent) reading notes.

- [Transformers explained visually](https://www.youtube.com/watch?v=wjZofJX0v4M) and [Attention step by step](https://www.youtube.com/watch?v=eMlx5fFNoYc) by 3Blue1Brown. Follow a token through the network, then work through the attention weights.
- [Let’s build GPT from scratch](https://www.youtube.com/watch?v=kCc8FmEb1nY) by Andrej Karpathy. Build the decoder in Python and compare it with the first lesson.

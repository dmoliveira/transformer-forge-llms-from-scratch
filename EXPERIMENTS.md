# Transformer Forge experiment sequence

[Search lessons and failures](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/lessons.html) · [Record a new result](BENCHMARKS.md#publishing-lessons-and-failures)

Start with the [worked comparison](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/workshop.html#evidence) for a source-by-source reading. The [research index](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/references.html#bibliography) links the methods to the code and the [measurement protocol](BENCHMARKS.md) defines each metric.

Run these from the root after installing the benchmark requirements and sourcing `rust/env.sh`. Use fresh output IDs. Each paired suite retains the original logs and test IDs locally. Only publish reviewed summaries, configs and measurements. All reported model choices use validation, including when test rankings disagree.

## 1 · GPT-1 Mini continued training

Use the [bounded data recipe](datasets/README.md) and the [four-source protocol](BENCHMARKS.md). Evaluate the same frozen TinyStories parent after creating the suite.

```sh
python -m gpt.parent_eval runs/paired-002
python -m gpt.report runs/paired-002
```

The initial checkpoint saw 1,280,000 TinyStories targets. The continuation adds 256,000 targets sampled from an eight-million-token pool. A single seed cannot establish that the higher learning rate is generally better. The two-source results from paired-001 use different documents.

## 2 · GPT-1 Mini controlled variants

```sh
python -m gpt.benchmark --root runs/mix-balanced --config configs/gpt1-variants.json --output runs/paired-003
python -m gpt.report runs/paired-003
```

Each variant starts independently from the same four-source weights, with a fresh optimizer and 400 steps. Compare adjacent rows. Re-seeding each step keeps sample indices aligned when added passes consume additional dropout randomness. A single microbatch fills each update.

| Stage | One change from previous | Measurement |
| --- | --- | --- |
| Control | Continue training the selected checkpoint | Language loss and accuracy |
| Rotary | Replace the learned position input with [RoPE](https://arxiv.org/abs/2104.09864) on query/key pairs | Position sensitivity at the same 32-token context |
| Loop | Apply the two shared decoder blocks twice | Quality vs additional latency at fixed parameter count |
| Ordering | Replace the first quarter of each training stream with repeated, balanced comparison examples | Both-direction accuracy and language forgetting |

The stored position matrix stays in rotary checkpoints for compatibility but is inactive. The loop is a small shared-weight experiment inspired by [recurrent depth](https://arxiv.org/abs/2502.05171). It does not reproduce that paper’s training algorithm. Equal update counts do not equalize compute.

The ordering probe tests whether the model rates “yes” above “no” for two facts such as A taller than B and B taller than C. We test both A versus C and C versus A. Half the pairs reverse fact order. Synthetic training uses 18 letters and the probe uses the remaining eight. The 256 questions share 128 premises, so treat paired accuracy as the stronger diagnostic. Template shortcuts are possible. The probe does not measure open-ended reasoning.

Playground support for experimental native variants uses explicit local paths, for example `python -m gpt.playground runs/paired-003/loop-rust`. The browser supports the published learned-position and rotary checkpoints. For the looped models, use the native server.

## 3 · Fresh GPT-1 to GPT-2 Mini

[Open the report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks.html?experiment=paired-004) · [Architecture](docs/assets/gpt2.svg) · [GPT-2 paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)

```sh
python -m gpt.mix --output runs/mix-extended --budget 3000000
python -m gpt.benchmark --root runs/mix-extended --config configs/gpt2-variants.json --output runs/paired-004
python -m gpt.report runs/paired-004
rust/target/debug/benchmark-report --experiment paired-004 --view compare --output runs/paired-004/compare.html
```

Each row starts from scratch at seed 73. The training pool grows to 12 million IDs, three million per source. Every backend sees 400 batches of four 32-token windows, or 51,200 targets. The test split stays fixed. Use the fresh post-norm row for comparisons. The 003 runs already had 12,000 updates before their first measurement.

| Row | Change since the row above |
| --- | --- |
| postnorm | Fresh GPT-1 control, 2,692,608 parameters |
| prenorm | Normalize before attention and MLP, then once before readout. The final 64 gains and 64 biases bring the total to 2,692,736. |
| control | GPT-2 Mini. Scale each residual output projection by 1/√(2 × layers) at initialization, reducing the standard deviation from 0.02 to 0.01. |
| rotary | Replace the learned position input with rotary queries and keys. |
| loop | Repeat the complete stack with shared weights before the final norm. |
| ordering | Add the same synthetic training intervention as in 003. |

Python constructs one initial state per normalization and scaling choice and shares it with Rust. See `metadata.starts` for the individual hashes and parameter counts. The four stages starting with control share one initial state. GPT-2 Mini keeps GPT-1 BPE and the short context to preserve matched targets. It cannot load original GPT-2 weights. The native and browser demos support the learned-position control and the rotary models. The 400-step budget is an architecture exercise and is insufficient for useful free-form answers.

## 4 · Books, math and logic

[Review the screened results](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/holdouts.html) · [Recompute from the public logs](BENCHMARKS.md#held-out-window-review)

We found 115 repeated or overlapping test rows. The original figures below document the selection. With the same weights and 1,421 screened windows, GPT-1 top-1 accuracy rose from 13.16% on four sources to 18.70% on twelve. GPT-2 rose from 8.59% to 12.20%. The 95% paired intervals for the loss changes span −0.699 to −0.653 and −0.664 to −0.620 nats respectively. They describe resampling of test rows within sources at fixed weights.

[Compare the original mixtures](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/mixtures.html) · [GPT-1 results](docs/experiments/paired-005/report.json) · [GPT-2 results](docs/experiments/paired-006/report.json) · [Commands](BENCHMARKS.md#twelve-source-mixtures)

**Question.** Under a fixed training budget, does replacing some of four familiar sources help on new ones? Each family has one parent. GPT-1 starts after 12,000 earlier updates and GPT-2 rotary after 400. Both trainers receive the same starting tensors at every stage, restart Adam, and sample the same 6,400 windows. These stages are separate experiments. Do not continue training from one row into the next.

| Replace part of the original data | GPT-1 validation | GPT-2 validation | GPT-1 test top 1 | GPT-2 test top 1 |
|---|---:|---:|---:|---:|
| Keep original four | 6.269 | 6.690 | 13.46% | 8.66% |
| Add books | 6.271 | 6.687 | 13.29% | 8.40% |
| Add math | 5.772 | 6.171 | 17.29% | 10.62% |
| Add science and logic | 5.589 | 6.053 | 18.78% | 12.43% |

Values agree at the displayed precision in Python and Rust. The 12-source validation winners trade a small loss on the original material for larger gains on math and science. Uncertainty bands resample the same held-out records in both conditions. One training seed cannot tell us how much the results vary across initializations.

**Did reasoning transfer?** Freeze the selected weights. Score both answer logits on the same 1,024 questions. GPT-1 scored 50.00% and GPT-2 scored 49.61%. This is why the next experiments measure correct answers directly. RuleTaker and its derived traces are available separately. They were excluded from these 12-source training runs.

## 5 · Controlled reasoning tests

The following are task-specific studies on the small GPT-2 architecture. Each changes the readout, input representation or supervised examples. Their scores do not describe the text-completion checkpoints.

| Study | What to inspect | Main observation |
|---|---|---|
| [Ordering](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/decisions.html) | Rename the characters, then reverse the order of the facts | The four familiar strings scored 100%. Reversing the premises dropped accuracy to 0%. Varying training order removed that narrow failure on the two seen formats. |
| [RuleTaker](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/rules.html) | Increase context and count the complete theories that fit | More context alone left accuracy at 50%. A separate grammar-based interpreter serves as a reference. |
| [Proof steps](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/proofs.html) | Remove a required fact or add unrelated information | A model that solved the clean examples fell to 50% with a distractor. Training with distractors helped on this small set of templates. |
| [Arithmetic](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/arithmetic.html) | Compare sums, then test larger addends | Explicit numerical features help in range. Larger values still expose errors. Matching Adam operations removed discrepancies between backends. |

Keep the number of distinct templates, answer balance and model calls beside each score. Swapping two unequal sums lets one infer the second answer by negating the first. That shortcut uses a known relationship between the questions.

## 6 · Where performance changes

1. [Decode](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/speed.html) with a full prefix, then enable caching, batching and both. Compare every greedy token. When the context slides, the cache is rebuilt to preserve the original calculation.
2. [Train a constrained answer task](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/decisions.html#active-cost) with the full token table, then retain only active rows during optimization. Check the restored full state against the full-table control. This cannot replace the full decoder vocabulary during free text generation.
3. [Compare devices](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/devices.html) with the same private windows, initial tensors, 16 sequences per step and 56 updates. Vary the microbatch first, then the device at fixed microbatch. Read every validation result back on CPU. Report wall time, CPU time and process memory separately.
4. [Replay a lesson](datasets/README.md#offline-lesson) at context 256. This 56-step introductory exercise uses one sequence per update. The device study uses context 32 and 16 sequences per update. Their timings describe different workloads.

### Reading the device results

All 48 runs completed 56 updates. Combined worker time was 43m 41s. Timed throughput excludes the first eight steps. Compare each row across devices with the same batch and microbatch of 16. All rates are median training targets per second over three trials. The CPU used one software thread.

| Model and implementation | CPU | Apple GPU | GPU / CPU | GPU trial range |
|---|---:|---:|---:|---:|
| GPT-1 · Python | 532 | 8,357 | 15.70× | 4,471–10,405 |
| GPT-1 · Rust | 809 | 8,584 | 10.61× | 6,616–13,564 |
| GPT-2 · Python | 494 | 6,944 | 14.06× | 2,632–8,830 |
| GPT-2 · Rust | 460 | 6,281 | 13.65× | 6,099–6,980 |

Validation rescoring on CPU differed from the worker loss by at most 0.00000345 nats per token. The M5 Pro was shared and CPU load varied. In particular, small microbatches could lose the GPU advantage. At a microbatch of four the GPT-2 Python median was 811 targets/s on GPU and 939 on CPU. Compare the individual trials and the per-source scores in the [interactive study](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/devices.html).

## 7 · Sampling and complete questions

[Compare the runs](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/sampling.html) · [Audit coverage](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/records.html) · [Reproduction instructions](BENCHMARKS.md#three-ways-to-spend-56-updates) · [Machine-readable CSV](docs/studies/sampling.csv)

Start from random weights for each seed. Allocate 56 windows in proportion to valid starts, then four per stream, then move only clipped task windows. Each draw predicts 256 tokens. Use the final step for every run. The mean below averages the 12 sources equally, then the three seeds. The Python and Rust runs are paired implementations of the same three trials.

| Mean test loss | Proportional | Balanced | Δ vs proportional | Whole records | Δ vs balanced |
|---|---:|---:|---:|---:|---:|
| GPT-1 · Python | 9.86757 | 9.80428 | −0.0633 | 9.79785 | −0.0064 |
| GPT-1 · Rust | 9.86757 | 9.80428 | −0.0633 | 9.79785 | −0.0064 |
| GPT-2 · Python | 9.70794 | 9.64997 | −0.0580 | 9.65837 | +0.0084 |
| GPT-2 · Rust | 9.70794 | 9.64997 | −0.0580 | 9.65837 | +0.0084 |

- **Coverage.** Moving 39 starts raised complete task coverage from 45/84 to 84/84. With the same source allocation, mean test loss fell by 0.0064 nats on GPT-1 and rose by 0.0084 on GPT-2. Both runtimes agreed on the direction at every seed. GPT-1 improved on all three seeds. GPT-2 improved on one. These small differences describe early training.
- **Ordering.** Each of 36 runs got 128 of 256 decisions right and zero complete pairs. At seed 137, GPT-2 switched from always choosing yes to always choosing no and back. [Inspect the individual gains and losses](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/sampling.html?comparison=whole&family=gpt2&seed=137#ordering). There were no extra calls.
- **Implementation agreement.** Python and Rust matched 1,800 of 1,800 sampled continuations and 4,608 of 4,608 decisions. The largest absolute gap in mean test loss was 1.44e-07 nats. Both engines used identical training plans. The original interrupted Rust pilot is documented in the [failure log](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/lessons.html#note-short-tests).
- **Cost.** The 36 runs totaled 2,016 updates and 1h 21m 12s of worker time. Training, including validation, took 1,025.0 s, testing 2,654.7 s, ordering 462.2 s and generation 730.1 s. The [stage breakdown](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/sampling.html#clocks) includes process startup and excludes setup between workers. The third policy reuses existing controls. Differences in shared host load limit timing comparisons.

## 8 · Can we make testing cheaper?

[Open the timing lab](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/scoring.html) · [Protocol](BENCHMARKS.md#timing-frozen-checkpoint-evaluation) · [96-window CSV](docs/studies/scoring-001/runs.csv) · [1,421-window CSV](docs/studies/scoring-002/runs.csv)

Keep the released twelve-source model weights frozen. Score 32 targets in each window with one CPU thread. First batch eight windows together. Then run eight on the Apple GPU. Read every triple as **CPU single → CPU batch 8 → GPU batch 8**. Medians cover four trials per model, runtime and setting. Scoring excludes warmup. Worker time includes setup, warmup, output and shutdown.

| Windows | Family | Runtime | Scoring s | Worker s | CPU µs/target | Sampled peak RSS MiB |
|---:|---|---|---:|---:|---:|---:|
| 96 | GPT-1 | Python | 1.04 → 0.62 → 0.18 | 4.62 → 4.02 → 4.02 | 192.69 → 146.22 → 13.63 | 231.76 → 300.82 → 373.04 |
| 96 | GPT-1 | Rust | 1.25 → 0.82 → 0.41 | 2.70 → 1.69 → 1.65 | 182.33 → 150.21 → 13.38 | 141.03 → 214.73 → 282.79 |
| 96 | GPT-2 | Python | 0.62 → 0.76 → 0.19 | 2.51 → 4.10 → 3.07 | 190.66 → 151.08 → 15.42 | 232.07 → 301.84 → 373.11 |
| 96 | GPT-2 | Rust | 0.72 → 0.59 → 0.17 | 1.21 → 1.01 → 1.30 | 178.67 → 147.54 → 13.07 | 141.95 → 216.80 → 282.95 |
| 1,421 | GPT-1 | Python | 72.03 → 84.02 → 10.98 | 92.28 → 105.50 → 30.21 | 181.01 → 150.28 → 15.56 | 224.11 → 295.38 → 370.89 |
| 1,421 | GPT-1 | Rust | 74.84 → 57.91 → 11.54 | 82.39 → 63.17 → 18.92 | 174.58 → 148.65 → 14.03 | 133.14 → 206.05 → 277.52 |
| 1,421 | GPT-2 | Python | 83.77 → 106.75 → 17.82 | 108.33 → 131.70 → 48.10 | 193.42 → 154.63 → 19.08 | 221.27 → 291.46 → 367.60 |
| 1,421 | GPT-2 | Rust | 85.70 → 71.94 → 14.43 | 91.89 → 77.69 → 25.11 | 184.93 → 153.68 → 16.51 | 133.83 → 211.34 → 278.00 |

For the cross-runtime comparison, divide warmed Python time by Rust time in each trial. Above 1× means the Rust trial took less time. The table reports the median of those four ratios. The spread on this shared host makes a general ranking unreliable.

| Windows | Family | CPU single | CPU batch 8 | GPU batch 8 |
|---:|---|---:|---:|---:|
| 96 | GPT-1 | 1.03× | 0.77× | 0.62× |
| 96 | GPT-2 | 0.78× | 1.20× | 1.15× |
| 1,421 | GPT-1 | 0.83× | 1.26× | 1.06× |
| 1,421 | GPT-2 | 1.03× | 1.12× | 1.12× |

- **Time budget.** The short suite took 2m 20s and the full suite 59m 39s. Their sum is 1h 1m 59s of worker time. The 96-window sample is contained in the larger set. Each of the 96 workers operated on a fixed checkpoint with no training updates.
- **What failed.** On short GPT-2 jobs, the warmed GPU ratios were 3.30× / 3.35× in Python / Rust, and the complete workers returned 0.92× / 0.89×. The short run had only twelve timed batches at batch eight. The full GPT-2 worker ratios were 2.64× / 3.64×. [See how much time fell outside them](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/scoring.html?family=gpt2&study=scoring-001#worker-stages).
- **Single batch spikes.** In the fourth GPT-2 trial, [batch 58](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/scoring.html?family=gpt2&trace-policy=single&trace-trial=4&batch=58#trace) took 233.61 ms in Rust but consumed 6.13 ms of CPU work. Both figures are retained. Measure on an idle machine before attributing the delay to an implementation.
- **Precision.** CPU batching preserved every per-position loss at FP32 resolution. Across devices, 1,984 GPT-1 and 673 GPT-2 losses moved more than 0.0001 nats in the full evaluation. The largest single-position gaps were 0.0001968 and 0.0001853 nats. No window average crossed that marker. Both runtimes matched the ordered top five for each target, with no lost or gained hits, retries or extra predictions. This test measures agreement on frozen inputs. It cannot establish better language quality or reasoning.

## 9 · Worked examples and short contexts

[Explore the paired prompting report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/prompting.html) · [Protocol and controls](EXPERIMENT_PLAN.md) · [256-position CSV](docs/studies/prompt-001/runs.csv) · [32-position CSV](docs/studies/prompt-002/runs.csv)

The first study tested three prompt conditions on 64 synthetic sums with 256-position models from three training seeds. Each had completed 56 updates. The second used the 32-position twelve-source models and one training seed. All prompts were padded to 28 tokens. Output budgets were 12 and four tokens respectively. A four-token continuation can miss an otherwise valid multi-step answer. The different checkpoint sets and output budgets prevent a causal comparison between studies.

| Checkpoint set | Python and Rust | Answer-only | Worked example | Unrelated example |
|---|---|---:|---:|---:|
| GPT-1 · 256 positions | Three seeds | 0/64 each | 0/64 each | 0/64 each |
| GPT-2 · 256 positions | Three seeds | 0/64 each | 0/64 each | 0/64 each |
| GPT-1 · 32 positions | One seed | 0/64 | 0/64 | 0/64 |
| GPT-2 · 32 positions | One seed | 0/64 | 0/64 | 0/64 |

The 256-position models emitted no decimal digits in 2,304 continuations. For each checkpoint the full 12-token output was identical across all questions and conditions. On 32-position GPT-2, 29/64 answer-only continuations began with a parseable number, none correct. Switching to a worked example changed all 64 outputs and left none parseable. Every Python output matched its Rust counterpart. The models made one call per question, with identical budgets across the three conditions. No conclusion about general arithmetic ability follows from these short prompts and early models.

## Arithmetic practice after the prompting pilots

[Interactive report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/practice.html) · [Protocol](EXPERIMENT_PLAN.md) · [Measurement details](BENCHMARKS.md#arithmetic-practice)

A fixed 800-update, one-answer-token objective starts each Python and Rust run from the same family-specific twelve-source parent. The same 6,400 training examples are drawn from 692 unique pairs; 64 validation and 64 test pairs are disjoint from training, including reversed operands. All conditions use one call, 28 input tokens and four generated tokens. The test pairs were not screened against pretraining.

| Family | Direct correct, parent → practice | Training-pair constant (post hoc) | Mean twelve-source language loss change |
|---|---:|---:|---:|
| GPT-1 Mini | 0 → 2 / 64 | 2 / 64 | +1.0527 nats per target |
| GPT-2 Mini | 0 → 3 / 64 | 2 / 64 | +1.1508 nats per target |

All direct answers became parseable. Python and Rust produced identical continuations on all 1,536 matched outputs. Switching the practiced GPT-1 from a direct to a worked example lost two correct answers and gained two; GPT-2 lost three and gained three. Equal totals do not imply the answers were the same. These are single-seed results, and the language check samples 96 screened windows rather than the full held-out set. Mean language loss increased on all twelve sampled sources. Retain the original parent models, and test mixed language rehearsal plus new seeds and held-out questions before claiming an improvement.

## Language rehearsal at a fixed budget

[Interactive report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/rehearsal.html) · [Protocol](EXPERIMENT_PLAN.md#language-rehearsal--completed-batch) · [Measurement details](BENCHMARKS.md#language-rehearsal)

Each of 24 Python and Rust workers begins from the same family-specific twelve-source parent and performs 800 updates with eight single-target windows per update. The three arms use arithmetic only, half arithmetic and half language, or language only. Two adaptation data-order seeds share each pretrained parent; they are not independently pretrained models. The repeated 64-pair bank was used previously. A separate 64-pair bank shifts one operand outside the original training range.

| Family | Seed | Repeated correct: arithmetic → mixed | Fresh correct: arithmetic → mixed | Language loss increase: arithmetic → mixed |
|---|---:|---:|---:|---:|
| GPT-1 | 73 | 2 → 2 / 64 | 0 → 0 / 64 | +1.0527 → +0.0618 |
| GPT-1 | 137 | 2 → 2 / 64 | 0 → 0 / 64 | +0.9401 → +0.0905 |
| GPT-2 | 73 | 3 → 2 / 64 | 0 → 0 / 64 | +1.1508 → +0.1240 |
| GPT-2 | 137 | 2 → 5 / 64 | 0 → 0 / 64 | +1.1815 → +0.1570 |

The language figures are equal-source mean loss changes in nats per target on 96 screened windows, using the Python-trained checkpoint and Python inference; matched Rust results are recorded separately. The 50/50 mix improved that mean against arithmetic-only practice for both seeds and families, although GPT-1 TinyStories loss rose by 0.0405 nats at seed 73. On the repeated bank, unchanged GPT-1 totals hid one correct answer lost and one gained at seed 73, and two lost and two gained at seed 137. A training-pool constant scored 2/64 repeated and 0/64 fresh as a post-hoc diagnostic. Neither synthetic bank was screened against pretraining.

One of 96 language-validation windows shared an exact 29-token span with the selected language test and was removed. Before reviewing test results, the lower equal-source validation-loss rule selected seed 73 for both mixed checkpoints. Exact-span checks do not guarantee document-level independence.

## 10 · Automatic curriculum and BPE-dropout

The [curriculum comparison](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/curriculum.html) started with 800 updates and a fixed validation rule. Neither model crossed the first gate. Harder arithmetic did not enter the adaptive plan. All tested checkpoints got zero of 64 fresh answers right.

In the [BPE-dropout pilot](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/bpe.html), stochastic training segmentation raised equal-source loss by 0.1000 nats for GPT-1 and 0.0802 for GPT-2 at equal target counts. Rare-word loss fell by 0.0458 and 0.0989. Inspect both the full and screened populations. Ten windows overlapped historical holdouts. Different tokenization also changes the amount of text covered by a fixed number of training targets.

## 11 · Document selection at fixed source quotas

[DSIR design](DSIR_PLAN.md) · [Report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/dsir.html) · [Reproduction](BENCHMARKS.md#twelve-source-importance-resampling)

| Mean test loss | Uniform | DSIR | Softened | DSIR − uniform |
|---|---:|---:|---:|---:|
| GPT-1 · Python | 5.69249 | 5.73999 | 5.71503 | +0.04750 |
| GPT-1 · Rust | 5.69249 | 5.73999 | 5.71503 | +0.04750 |
| GPT-2 · Python | 6.13735 | 6.18751 | 6.15420 | +0.05016 |
| GPT-2 · Rust | 6.13735 | 6.18751 | 6.15420 | +0.05016 |

Each cell averages four orders and two inference engines. Each source contributes 128 training windows per draw, 16 validation windows and 48 test windows. The two inference engines scored the same 18,432 test targets on each file. Both trainers show the same regression. The largest loss increase came on SynLogic, +0.1380 for GPT-1 and +0.2134 for GPT-2.

The earlier two-source BPE-dropout selections scored 6.0453 and 6.4285 on this test. They used 100 updates. The current 192-update runs change both the data and the budget, so they give a historical comparison only. A separate validation rule identified raw DSIR seed 211 for GPT-1 and 137 for GPT-2 before test scoring. Those checkpoints make the intervention reproducible. The uniform control was better on this test.

## 12 · Confidence and independent answers

Reuse the same adapted GPT-2 Mini and parent checkpoints in both engines. Both studies score two possible next tokens. Neither trains a new language model.

| Comparison | Questions | Result |
|---|---:|---|
| [Temperature scaling](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/calibration.html#quality) | 512 | Full-context log loss fell from 0.69620 to 0.69307. Every answer stayed at no. |
| [Two examples, ordinary labels](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/contextual.html#quality) | 384 fresh | Both orders stayed at 192 correct, with 0/192 complete pairs for both trained models. The parent flipped every decision while staying at 50%. |
| [Earlier questions as reference](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/contextual.html#bank) | Same 384, no examples | The full reference moved 192 correct answers to 196 and 0 complete pairs to 19. It gained 71 and lost 67. The paired accuracy interval includes zero. |

The reference replay was exploratory. It assumes a balanced reference sample and costs 48 source batches when starting without prior scores. Compare the previous temperature and unadjusted no-example predictions on identical claims in the [same-input table](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/contextual.html#compare). Comparing different banks directly would confound the method and the sample. See the [reproduction steps](BENCHMARKS.md#frozen-confidence-calibration).

## 13 · Factoring Adam’s second moment

[Explore the report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/moment.html#quality) · [Memory](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/moment.html#memory) · [Dataset losses](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/moment.html#learning) · [Python and Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/moment.html#compare) · [Timing](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/moment.html#timing) · [Design](MOMENT_PLAN.md)

| Family | Optimizer bytes | Dense validation | Factored validation | Dense test | Factored test | Test Δ |
|---|---:|---:|---:|---:|---:|---:|
| GPT-1 Mini | 21,540,864 → 11,340,664 | 5.70836 | 5.70879 | 5.76923 | 5.76946 | +0.00023 |
| GPT-2 Mini | 21,525,504 → 11,325,304 | 6.14382 | 6.14297 | 6.20675 | 6.20688 | +0.00013 |

Factored Adam changed mean validation loss by +0.00043 on GPT-1 and -0.00085 on GPT-2. Test changes were +0.00023 and +0.00013 nats per token. The earlier uniform run used 192 updates on Metal. Its numbers give historical context. Use the 48-update CPU control to measure the effect of factoring. Each seed chooses 32 windows per source in a fixed order. Use one thread for both CPU trainers, checkpoint only by final validation and test every file under both engines. The two inference engines compared 442,368 target losses per matched set of files with a maximum difference of 0 nats. They disagreed on 0 of 13,824 greedy continuations.

- **Across sources.** Sources with lower mean test loss · GPT-1 4/12 · GPT-2 2/12. Largest increases were edu (+0.00275) in GPT-1 and tinystories (+0.00537) in GPT-2.
- **Storage.** Saved 10,200,200 optimizer bytes in each family. The mean sampled training RSS changed by -6.73 MiB and -9.43 MiB respectively. The highest sampled peak across all workers was 418.61 MiB.
- **Cost.** Training 15m 40s · Scoring 48m 37s · Generation 59m 32s. Combined worker time was 2h 03m 49s. Process CPU totaled 10m 40s. The independent first-update checks and vocabulary probe are outside these totals. Compare [all paired outcomes](docs/studies/moment-001/contrasts.csv), including lost and gained correct predictions.

## 14 · Projecting the tied token gradient

[Explore the report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/projection.html#quality) · [Memory](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/projection.html#memory) · [Dataset losses](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/projection.html#learning) · [Python and Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/projection.html#compare) · [Timing](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/projection.html#timing) · [Design](PROJECTION_PLAN.md)

| Family | Optimizer bytes | Dense validation | Projected validation | Dense test | Projected test | Test Δ |
|---|---:|---:|---:|---:|---:|---:|
| GPT-1 Mini | 21,540,864 → 3,408,768 | 5.70836 | 5.71876 | 5.76923 | 5.77951 | +0.01029 |
| GPT-2 Mini | 21,525,504 → 3,393,408 | 6.14382 | 6.16172 | 6.20675 | 6.22427 | +0.01752 |

Rank-eight projection changed mean validation loss by +0.01040 on GPT-1 and +0.01790 on GPT-2. Test changes were +0.01029 and +0.01752 nats per token. Study 85 used identical 48-update CPU plans. We ran dense Adam again and kept both earlier optimizer arms as separate history. Each seed chooses 32 windows per source in a fixed order. Use one thread for both CPU trainers, checkpoint only by final validation and test every file under both engines. The two inference engines compared 442,368 target losses per matched set of files with a maximum difference of 0 nats. They disagreed on 0 of 13,824 greedy continuations.

- **Across sources.** Sources with lower mean test loss · GPT-1 4/12 · GPT-2 4/12. Largest increases were arc_easy (+0.04853) in GPT-1 and arc_easy (+0.10352) in GPT-2.
- **Storage.** Saved 18,132,096 optimizer bytes in each family. The mean sampled training RSS changed by -17.10 MiB and -13.93 MiB respectively. The highest sampled peak across all workers was 419.23 MiB.
- **Cost.** Training 41m 27s · Scoring 04m 22s · Generation 03m 20s. Combined worker time was 49m 09s. Process CPU totaled 09m 04s. The independent first-update checks and vocabulary probe are outside these totals. Compare [all paired outcomes](docs/studies/projection-001/contrasts.csv), including lost and gained correct predictions.

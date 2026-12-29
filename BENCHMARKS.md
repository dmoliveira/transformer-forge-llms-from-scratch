# Benchmark protocol

The [report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks.html) loads public JSON from `docs/experiments/`. Each experiment is a paired comparison with a baseline and at least one candidate. Earlier byte-level and GPT-1 runs have partial measurements only. Keep them as historical context.

## Reproduce from the repository root

```sh
source .venv-gpt/bin/activate
uv pip install -r requirements-bench.txt
source rust/env.sh
cargo build --locked --manifest-path rust/Cargo.toml
python -m gpt.prepare tinystories --all
python -m gpt.prepare wiki --shards 1
python -m unittest -v
python -m gpt.benchmark --output runs/paired-002
python -m gpt.report runs/paired-002
python -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Open [the local report](http://127.0.0.1:8000/benchmarks.html). Use a fresh, sortable ID. To change an experiment, copy [the benchmark recipe](configs/benchmark.json), change the intended factor and pass `--config`. The default compares peak learning rates 0.002 and 0.001. The runner alternates backend order between iterations. Both backends use LibTorch on CPU, with four threads and FP32. Record the actual binary and library versions. The default Rust binary is the Cargo dev build. A release build requires the corresponding `--binary` path.

## HTML reports

Use the [comparison](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks.html), [Python](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks-python.html) or [Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks-rust.html) view. The pages share the same data and chart code. After editing the comparison HTML, refresh the two backend pages from the project root.

```sh
cargo build --locked --manifest-path rust/Cargo.toml --bin benchmark-report
rust/target/debug/benchmark-report --pages
rust/target/debug/benchmark-report --experiment paired-001 --view rust --output runs/paired-001/rust.html
```

Open the exported HTML directly in a browser. It embeds the experiment summary, historical data, D3 and styles. Use the view switcher to compare backends offline. Links to individual raw logs and model settings point to the published site. Select `--view python` or `--view compare` for a different starting view.

## Publishing lessons and failures

[Browse the experiment log](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/lessons.html) · [Download CSV](docs/studies/lessons.csv) · [Reviewed entries and evidence hashes](docs/studies/lessons.json)

A result can be useful even when the intervention fails. Keep the original attempt and state what failed, how the next attempt differed, which inputs and measurements matched, and which question remains open. Leave an interrupted trial out of timing totals and explain the exclusion. Include any new failure mode in the relevant report.

1. Finish and verify the study. Choose a stable ID and save the reviewed summary at `docs/studies/<id>/report.json` or `docs/experiments/<id>/report.json`. The report ID forms the evidence link. For a failed attempt without a report, link the later reproduction and a regression test or code fix. Never export local paths, training examples or credentials.
2. Add a row under `entries` in `docs/studies/lessons.json`. Use a unique lowercase ID, a short topic, an outcome, a title, and the required `observed`, `response`, `next` and `studies` fields. **Open** describes an unresolved issue. **Tradeoff** means the result depends on the metric or condition. **Corrected** requires a demonstrated fix. **Measured gain** describes an improvement on the stated workload.
3. Check the previous iteration and the paired implementation. Use the same split, seed, hardware and budget for a causal comparison. Record adverse effects and mismatches. If a metric hides a regression, preserve the item-level comparison, including correct answers lost, correct answers gained and any extra model calls.
4. For a new study page, register its URL in `gpt/lessons.py` and place the same two HTML comment markers as `docs/records.html` at the summary location. The generator writes searchable cards, contextual excerpts and a spreadsheet-friendly CSV. The benchmark template selects its excerpt by experiment ID. Rust embeds those excerpts in standalone reports.
5. Generate both runtime views, run the checks and inspect mobile and desktop layouts. The verifier compares every recorded SHA-256 with the local report, checks coverage and will reject unreviewed changes to existing evidence. Prefer a new run ID when measurements change. For a justified correction, preserve the old record, explain the revision, review every affected lesson and explicitly update its evidence reference.

```sh
python -S -m gpt.lessons --write
rust/target/debug/benchmark-report --pages
python -S -m gpt.lessons
python -S -m unittest test_lessons test_lesson_evidence test_review_samples
```

**Worked example.** [GPT-2 at seed 137](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/sampling.html?family=gpt2&seed=137&backend=python#ordering) answered yes to all 256 questions, then no to all 256, then [yes to all 256 again](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/sampling.html?comparison=whole&family=gpt2&seed=137#ordering). Each change lost 128 correct decisions and gained 128 in each runtime. All three policies used one 18-token input per question. Accuracy stayed at 50% throughout.

The [whole-job estimate](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/speed.html#budget) applies a measured factor to a user-selected share of an illustrative budget. Read it as a scenario. Do not multiply speed ratios from different devices, clocks or workloads.

## Data and matching

- Pin source revisions, tokenizer, shard checksums and split sizes. The first suite uses all four TinyStories training shards and the first English Wikipedia shard. Uniform sampling across packed window starts weights training by corpus size.
- Divide each held-out shard in half by document count using the GPT-1 newline separator. Train on the original train split. Validation uses 32 fixed windows from the first half. The second half supplies 512 evenly spaced eligible documents per source. Score one 32-target window from each selected document. The aggregate test gives the sources equal weight. The split is disjoint by document position. It does not guarantee deduplication across corpora.
- Use one initial SafeTensors file and reset the training seed after model loading. Both trainers use the same random window sampler and dropout stream. Compare the loss trajectory and output IDs before attributing performance differences to language or implementation.
- The test set is held out from these experiments. It was derived from existing validation data and is not an independent external benchmark. Earlier exploratory training used the unsplit validation pool. Do not use its scores for a matched comparison.
- The full GPT-1 model has 116.5M parameters. The default 2.69M-parameter benchmark is a short learning experiment. Do not extrapolate its quality or latency to full-scale GPT-1.

## Measurements

| Metric | Definition |
| --- | --- |
| Training loss | Mean next-token cross-entropy across updates, plus mean of the final 25. Plot non-overlapping 25-step averages. |
| Validation loss | Cross-entropy on fixed windows with dropout disabled at step zero and every 25 updates. |
| Test loss | Token-weighted mean cross-entropy on the held-out test windows, by source and overall. |
| Perplexity / bits | exp(loss) and loss divided by ln(2). Lower is better for both. |
| Top-1 / top-5 | Percentage of true next tokens included in the highest-scoring one or five predictions. |
| Training latency | One optimizer update including batch selection, forward/backward, gradient clipping and Adam. Excludes validation and saving. |
| Validation latency | One complete validation pass over the fixed windows. |
| Test latency | Forward pass and cross-entropy for four windows. Excludes top-k quality accounting. |
| Inference latency | One warmed, in-process generation request. Eight input IDs, 16 sampled tokens, temperature 0.8 and top-k 40. Excludes tokenizer, CLI and load time. Three warmups are discarded. |
| Throughput | Tokens divided by the sum of timed observations for that phase. |
| Memory | Maximum sampled resident set size (RSS) of the worker process, in MiB. Sampling targets 10 ms intervals. Includes runtime and model, and can miss brief peaks. Training includes validation. Test workers run separately by source. |
| Percentiles | Nearest rank, using the observations at ceil(p × n) in ascending order. Show sample count. Small samples make tails noisy. |

Run repeated alternating trials on an otherwise idle host for performance claims. The first suite ran under heavy concurrent load. It is a record of observed latency and memory, with no controlled speed ranking.

## First suite notes

The first Rust sampling pass consumed random values during model construction. We reset the seed after loading weights and repeated baseline generation with the corrected binary. The report uses the corrected observations. The original Rust inference log and phase measurements are retained alongside the seeded rerun. The training and test measurements are from the original runs.

The early public suites include reviewed generated token IDs, scalar measurements and hashes of the source and test files. It excludes input token sequences. Each run has a complete model configuration. Shared settings and data provenance appear in the report JSON.

## Artifacts and checks

`runs/<id>/` contains input snapshots, initial weights, output checkpoints, runtime settings, stdout and JSONL logs. Never publish this directory. `python -m gpt.report` exports only reviewed per-run configurations, phase summaries, metric observations, generated IDs and aggregate JSON to `docs/experiments/<id>/`. The report index lists completed suites. No retraining is needed to regenerate a report from a complete local run.

Before publishing, check `git diff --check`, the model tests, the Rust build, the public artifact list, and a secret scan. Verify that the report loads and that Python/Rust and previous/current comparisons use the same evaluation inputs. Check public URLs after Pages builds.

## Wall time and interactive generation

Sum the selected run's recorded worker wall times once per phase. Include validation inside training and use the corrected inference phase for seeded reruns. A sum of worker durations excludes gaps and setup outside workers. Iterations count settings, runs count setting/backend combinations, and updates count optimizer steps.

The playground reports interactive sampling speed from model readiness to the current token. Total time starts at request handling and includes loading. Browser mode includes weight fetch and verification. Do not mix these measurements with warmed benchmark requests. Check matching Python and Rust streams with fixed seeds after changing either sampler. Browser sampling uses a separate RNG.

## Continued training

```sh
python -m gpt.mix
python -m gpt.benchmark --root runs/mix-balanced --config configs/four-source.json --output runs/paired-002
python -m gpt.report runs/paired-002
```

Use a new output ID for repeats. The four-source runs start at the published 10k TinyStories checkpoint and reset Adam. They share the same training pool of eight million IDs, distinct validation and test documents, and seed. Compare learning rates within this suite. The previous two-source test set is different.

See [the experiment sequence](EXPERIMENTS.md) for the four-source parent comparison and positional, recurrent and ordering experiments. Use `python -m gpt.publish docs/experiments/<id>/report.json` to produce a model-card table. Add `--run runs/<id>/<run> --name <public-name>` to stage verified weights and configuration under the ignored export directory. Review the files and checksums separately before uploading. Never upload the whole working directory.

## Twelve-source mixtures

The fixed [library manifest](datasets/extension.json) and [sampling notes](datasets/README.md) define the new data. Use the benchmark environment and named HF checkpoints as above. The source snapshots and benchmark output directories must be different. Choose fresh run IDs for repeats.

```sh
python -m gpt.mix --output runs/mix-extended --budget 3000000
python -m gpt.library --root runs/library --tasks
python -m gpt.blend --library runs/library --output runs/blend-data
python -m gpt.benchmark --root runs/blend-data --config configs/gpt1-blend.json --output runs/paired-005
python -m gpt.parent_eval runs/paired-005
python -m gpt.report runs/paired-005
python -m gpt.benchmark --root runs/blend-data --config configs/gpt2-blend.json --output runs/paired-006
python -m gpt.parent_eval runs/paired-006
python -m gpt.report runs/paired-006
```

Each stage restarts Adam from the same parent within its suite. GPT-1 Mini continues the four-source Python checkpoint. GPT-2 Mini continues the Python rotary model, whose earlier training budget was much smaller. Compare changes within a family. Differences between families cannot isolate an architectural effect.

| Stage | Core | Extra books | Math | Logic and science |
|---|---:|---:|---:|---:|
| Base | 100% | 0% | 0% | 0% |
| Literature | 90% | 10% | 0% | 0% |
| Math | 65% | 10% | 25% | 0% |
| Logic | 55% | 10% | 25% | 10% |

The 4,000,000-ID pool starts with interleaved blocks of 5,000 IDs. Each intervention replaces a distinct contiguous slice and removes equal shares from the four core streams. The final pool has 13.75% each from TinyStories, Wikipedia, the first English-PD shard and FineWeb-Edu. New English-PD and PG-19 each contribute 5%. FineMath and OpenMath contribute 10% each, GSM8K 5%, SynLogic 6.5%, ARC Easy 2.5% and ARC Challenge 1%.

- Each run draws 6,400 windows for 204,800 training targets. A window may cross a block or document boundary. The report replays CPU sampling with the recorded Torch version and per-step seeds. Counts follow the source of each target ID, including boundary crossings. The replay records the hash of all starting offsets.
- Validation uses eight fixed windows per source. Choose a mixture by final validation loss before reading test outcomes. Every test uses 128 held-out records per source and 32 next-token targets per record. We also score the unchanged parent on exactly those windows. The four original test files match paired-004 byte for byte.
- No ordering examples enter these pools. The ordering probe scores the same 256 decisions as paired-004. A lower loss on the end of worked solutions does not establish arithmetic accuracy.
- The full planned run order is GPT-1 then GPT-2, alternating backend order on successive stages. One CPU thread, FP32, seed 73, 1,600 steps, four sequences per step. At 200-step intervals the trainers evaluate 96 windows. The parent evaluation has separate wall times. Public charts exclude the parent from training totals.

## Held-out window review

The [interactive audit](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/holdouts.html) compares original and screened next-token scores. The simplest way to verify the numbers requires only the Python standard library, the repository and its public JSON files.

```sh
python -m gpt.review_holdouts
```

The check reads the [frozen screen](docs/studies/window-audit-001/report.json), verifies the log hashes, reconstructs all exclusions from their reasons and recomputes per-source loss, top-1 and top-5, pooled scores, equal-source averages and the four-to-twelve change for both implementations. It verifies the arithmetic on the published records. Repeating the data scan or model forward passes also requires local artifacts.

1. **Detect exact matches.** For each original test row, look for all 33 consecutive IDs at any start within every listed token file. Verify all IDs after filtering candidates. The screen removes 114 training matches, 48 validation matches and 38 repetitions after their first occurrence. These groups overlap. Their union is 115 rows. Earlier batches and the full 49,152-target test remain in the original reports.
2. **Separate exposure from availability.** Replay all 6,400 draws per recipe against the recorded hash of training starts. Zero full-window training matches occurred in those four continuations. One of the 96 fixed validation windows actually used matched 28 English-PD rows. The original choice used validation loss and remains unchanged. This exact-match screen cannot rule out shorter shared phrases, paraphrases or prior exposure.
3. **Replay fixed weights.** Score the parent and all four recipes per model and runtime on one CPU thread. Reconstruct all original source losses to within 0.0001 nats before applying the same row list to every run. The largest discrepancy was 0.000000194. Each of 1,421 retained windows contributes 32 targets. Report the equal mean of the 12 source losses and the pooled score separately. The interval resamples paired rows within each source 4,000 times at seed 73. It treats rows as independent, which can understate uncertainty for multiple excerpts from a book.
4. **Keep timing visible.** Each test log keeps one forward pass plus cross-entropy time per row. Worker time includes startup and the top-k calculation. The 20 CPU workers took 1,198.7 seconds in total on a shared host.

For an exact rerun, retain the full local TinyStories snapshot, 14-stream inventory, paired-002 and paired-006 data, and the original paired-005 and paired-006 checkpoints. The Hub provides the selected weights. The intermediate runs and raw corpora stay local. A new training run can change weight hashes, so give it its own report and input references. Preserve the existing study IDs.

```sh
python -m gpt.window_audit --output runs/check-screen.json
cmp runs/check-screen.json docs/studies/window-audit-001/report.json
python -m gpt.rescore --output runs/rescore-001
python -m gpt.screen_report runs/rescore-001 --site runs/reproduced
```

## Three ways to spend 56 updates

[Compare the runs](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/sampling.html) · [Explore record lengths](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/records.html) · [Settings](configs/sampling.json) · [Flat data](docs/studies/sampling.csv)

**From the public logs.** Run these checks from the repository root using Python 3.11 or newer. They use the standard library. The second command compares the existing CSV text or creates it if missing.

```sh
python -S -m gpt.review_holdouts
python -S -m gpt.review_samples --csv docs/studies/sampling.csv
```

Each row describes one worker run. Compare the same model, seed and policy across runtimes using `delta_python_loss` (Rust minus Python). Compare the same model, seed and runtime across adjacent policies using `delta_previous_loss` (next minus previous). The ordering columns count correct decisions lost and gained against those same baselines. Blank comparison cells have no baseline. The validator reads all four observation logs for each run. It checks step and question counts, recomputes losses, nearest-rank p50, p95 and p99, recounts correct decisions and compares generation hashes.

**From local training data.** Set up [the linked training library](datasets/README.md#add-the-proof-steps-to-a-mixed-run) first. Keep the original twelve test tensors, ordering pairs and prompts in `runs/paired-006`. If using the private offline bundle instead, copy its `evaluation` folder to `runs/lesson-evaluation` and add `--reference runs/lesson-evaluation` to the `gpt.sampling_study` command only. The runner checks all 14 input digests against the earlier report. Use the same Rust binary throughout. The following example uses Apple Metal on a Mac. To run on CPU, change **both** training commands to `--device cpu` and keep the results separate. Use fresh output directories. The published run used a checksum-matched local copy of the linked data to avoid timing the removable drive.

```sh
source rust/env.sh
cargo build --locked --manifest-path rust/Cargo.toml --bin transformer-forge
python -m gpt.sampling_study --device mps --output runs/sampling-001
python -m gpt.screen_report runs/sampling-001 --site runs/reproduced
python -m gpt.packing_study --reference runs/sampling-001/metadata.json --output runs/packing-001
python -m gpt.checked_plans --output runs/whole-plans
python -m gpt.whole_study --device mps --control runs/reproduced/sampling-001/report.json --output runs/whole-001
python -m gpt.screen_report runs/whole-001 --site runs/reproduced
```

For a fresh build, choose a `runs/whole-plans` path that does not exist yet. An existing folder must contain the verified plans. The whole-study runner also needs its local `records.json`. The offline bundle stores a copy of the public length profile beside the plans for that purpose.

1. **Hold the budget fixed.** Each model starts from scratch at seeds 73, 137 and 211. The same initial weights, training slots and 14 fixed validation windows go to both implementations. Each of 56 updates predicts 256 tokens, for 14,336 targets. Evaluate validation at step zero and every 14 steps. Compare the final checkpoint of every trial. The larger continuations above have different contexts, training histories and budgets.
2. **Vary source exposure.** A proportional draw samples uniformly among legal training starts. A balanced draw assigns four windows per stream and shuffles the slots. The first 24 runs compare these policies. Report how often each stream was seen. A proof trace and its RuleTaker theory can teach the same fact.
3. **Vary alignment.** Keep all balanced assignments. In the seven task streams, if a draw contains no complete record, shift it to the closest legal start that fits one. Break ties toward earlier text. A record ends with token 40477. A window holds 257 IDs including the final target. Fragments can still appear at either end. This favors short examples. Long problems can remain entirely out of reach. The 12 new workers reuse the balanced controls and keep their earlier timings separate.
4. **Check the inputs and outcomes.** Reject any complete screened test sequence appearing anywhere in a training or validation draw. Score the same 1,421 windows across 12 streams, with equal weight per source for the main loss. Include pooled scores. The two RuleTaker streams have validation results only. Compare the two logits for each of 256 ordering questions in one call. Count each answer and each complete reversed pair separately. No ordering labels are used to update the models.
5. **Account for timing.** Sum train, test, ordering and generation worker wall times including startup once per run. Exclude the first eight training updates from steady throughput. Score each CPU test window separately. Time 100 eight-token prompts with 16 sampled outputs each after three warmups. Persist only counts, timings and checksums for completions. Sample peak process RSS every 10 ms. GPU allocations and short peaks may be missed. Measurements on a shared host cannot establish a runtime ranking.
6. **Measure preparation separately.** Compare six independent extractions with one combined sweep of the same training files. Exclude the common validation read, use one combined warmup and alternate the order across four pairs. Include selection, checksum verification and serialization in memory. Require all 48 plan hashes to match. Logical file bytes can be served by the operating system cache. The whole-record scan is outside this comparison.

## Closed-choice decisions

The [decision lab](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/decisions.html) uses a separate supervised objective. The binary loss is cross-entropy after selecting the yes and no logits. It is on a different scale from language loss.

```sh
python -m gpt.choice_study --data runs/library/tasks --output runs/decisions-001
python -m gpt.choice_report runs/decisions-001 --data runs/library/tasks
python -m gpt.adapt --data runs/library/tasks --output runs/decisions-002
python -m gpt.choice_report runs/decisions-002 --data runs/library/tasks
```

1. **Lock the tasks.** The ordering split reserves different names at test time. Its 256 original test prompts are byte-identical to the earlier paired ordering probe. Reversed questions replace both premises with the opposite relation, flip the target and preserve the final question. For Boolean gates, reserve complete six-bit, five-gate expressions. For addition, reserve unordered operand pairs. Questions on the same premises stay together. Each answer pair contains one yes and one no. Inputs exclude both choice IDs and the target.
2. **Time decisions.** The first study starts with three trials of full-vocabulary projection, two-row projection, then two-row projection with 32 questions per batch. Rotate method order and alternate backends. Each worker loads the frozen GPT-2 Mini rotary checkpoint. The clock starts after three warmup batches per task. Compare 1,024 predictions against the first full projection. Count changed signs, ties and maximum margin gaps. The median throughputs are decisions per second. Measurements of the larger batch include 32 batches per trial, so p99 is the maximum.
3. **Compare fine-tuning.** The first study freezes the token table and cycles between ordering, Boolean gates and addition for 2,400 steps. A step contains 32 examples from one task. The first two methods differ only in projection. The third renames entities in order of first appearance before both training and evaluation. This maps ordinary ordering examples to four familiar question patterns. Exact renaming transfer cannot establish reasoning generalization.
4. **Study active rows.** Run the renamed method with peak LR 0.0005 instead of 0.002. Unfreeze the tied vocabulary. Next, gather only rows needed for training and validation. The row map excludes test inputs and label bits. Unused rows receive zero gradient in full-table Adam. Restore compact weights into the parent table before testing. Verify agreement after restoration. Then remove dropout and finally switch both premises for 25% of training pairs. That last method sees the reversed wording during training. Its test names remain held out.
5. **Keep seeds and compute visible.** Both studies use seeds 73, 137 and 211, a single CPU thread, Adam, global gradient clipping, 60 warmup updates and cosine decay. Evaluate validation sets every 300 steps. Report the final fixed-budget checkpoint for every seed, including failures. Exploratory validation trials informed the lower rate and row adaptation. Raw test margins and timing logs are separate from training traces. The report counts predictions by seed, engine and method.
6. **Keep the scoring rules distinct.** Single accuracy scores one question at a time. Both-correct requires both independent predictions to be right. Joint scoring assigns yes to the higher margin of two known opposites and penalizes ties. That uses two prompts for one original decision. When both questions are already requested it reuses their scores. Reversals are a separate stress test. The mean test loss shown in the quality table uses the three regular tasks equally.

A clock measurement is a local observation. Concurrent work and differences in process startup can affect the wall times substantially. Do not use these data for a hardware ranking. Training compares examples per second over timed updates. Test and inference use warmed batches. RSS is sampled in the worker. Compact vocabulary preparation and final row restoration run in the parent process and are excluded from worker timing.

## Frozen decision transfer

After finishing each mixture, run `python -m gpt.blend_probe runs/paired-005 --data runs/library/tasks` and regenerate that report. Repeat for paired-006. Each stage and its unchanged parent use the exact same 1,024 questions before any supervised adaptation. Use the original names. Record both answer logits as a margin, binary loss, batch latency and RSS. Compare top-1 decisions with the matching backend and preceding stage. Evaluate the stress wording separately. The decision timings are additional worker phases, excluded from language-training totals.

## Uncertainty in the mixture comparison

Use the same 32 batches of four documents for each model on each source. Subtract the loss on matched batches, resample those batches with replacement within each source, then average over the desired sources. The 2.5th and 97.5th percentiles of 4,000 draws with seed 73 give the reported intervals. Each of the 12 sources has equal weight in the overall score. These intervals describe sampling variation in this test set. They exclude training-seed uncertainty and do not adjust for multiple comparisons.

Training continues from a single common checkpoint in each family. Within a stage, compare Python and Rust. Within a backend, compare successive mixtures and the final mixture with the four-source control. Record the parent separately to distinguish continued training from a change of source weights. For paired-005 and paired-006 the public inference records contain times, output counts and SHA-256 digests of compact JSON lists of IDs. Full output IDs remain local.

## Autoregressive generation

```sh
python -m gpt.decode_study --source runs/paired-005 --output runs/decoding-001
python -m gpt.decode_study --output runs/decoding-001 --report-only
python -m gpt.decode_study --source runs/paired-005 --cpu-clock --output runs/decoding-002
python -m gpt.generate hf:gpt2-rotary-python "A small robot" --kv-cache
python -m gpt.generate hf:gpt2-rotary-python "A small robot" --kv-cache --rust rust/target/debug/transformer-forge
```

[Generation speed](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/speed.html) compares ordinary full-prefix decoding, KV caching, batching 16 prompts and combining both. For each model and backend, rotate the four methods across four trials and reverse engine order. Use the same first 96 held-out prompts from paired-005. Exactly eight come from each of the 12 sources. Generate 16 tokens by greedy argmax on the entire vocabulary. Discard three warmups per worker.

- Record time to the first appended ID and time through the final appended ID. Input loading, tokenization, checkpoint loading and serialization happen outside the timers. A single slow batch can dominate p95 and p99. At batch size 16 there are six timed observations per trial.
- Report median throughput, ranges and medians of per-trial latency percentiles. Throughput counts all output tokens in the batch. Check every output token against the first ordinary Python trial for the corresponding model. Keep generated IDs local and publish hashes and mismatch counts.
- Allocate one cache per request batch and per layer application, including separate slots on repeated passes through shared blocks. A single new query attends to the prefix plus itself. RoPE and learned positions both advance by the stored length. When the context slides, discard the cache and run the full cropped window.
- The calculator counts decoder positions and estimated matrix multiply–accumulates. It counts the last-position output projection once per token. Keep arithmetic estimates separate from measured performance. GPU memory, general hardware cost and production queue latency are outside this experiment.

The second measurement records elapsed process CPU time in addition to monotonic wall time. Both durations cover the same timed generation loop. Sum CPU microseconds across batches and divide by all output tokens before taking the median across four trials. The ratio compares ordinary cost with each alternative on the same engine. Process CPU time largely excludes waiting for a busy machine and can still depend on scheduling, processor speed and contention. The cost excludes serving queues, tokenization, memory allocation outside the timers and energy. See [the Stanford inference lecture](https://www.youtube.com/watch?v=EfM546A79aM) and [how caching works](https://huggingface.co/docs/transformers/en/cache_explanation).

## RuleTaker context experiment

```sh
python -m gpt.deduction --root runs/rules
python -m gpt.rule_study --data runs/rules --output runs/rules-001
python -m gpt.rule_report runs/rules-001
python -m gpt.proof_check --study runs/rules-001 --data runs/rules
```

The [deduction lab](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/rules.html) asks a yes/no question about a theory. We use the training shard of [RuleTaker](https://huggingface.co/datasets/tasksource/ruletaker), a template-based task with a closed-world assumption. Each split has disjoint normalized theories. Remove duplicate theory–claim combinations. Among the theories with both labels and complete prompts of at most 256 tokens, select 8,192 training, 128 validation and 256 test theories. Draw one positive and one negative claim per theory in shuffled order. These can be different claims, so joint ranking of presumed opposites is inappropriate.

- Each condition sees the same rows. At widths 32 and 128, keep the rightmost part of the prompt. At width 256 the full facts, claim and final question fit. Left padding is a visible newline token. No label is part of the input.
- The GPT-2 Mini rotary parent uses relative rotations. To load the wider settings, pad its unused learned position table with zeros. Score the unchanged parent before training at each width.
- Use the same training and validation vocabulary at every width. Take 600 Adam steps, eight sampled questions per step with replacement, one seed, no dropout and learning rate 0.0005 at peak. Reconstruct all 40,478 token rows before testing. The final 512 questions include 256 positive and 256 negative claims.
- Compare with an exact whole-sentence lookup in the available full facts. Score both claims correct per theory, separate explicit and other positive claims, and report how many prompts fit. Use 2,000 paired bootstrap samples over complete theories. These data cover one training seed.

## Comparing sums

```sh
python -m gpt.arithmetic_study --data runs/library/tasks --output runs/arithmetic-001
python -m gpt.arithmetic_report runs/arithmetic-001
```

The [arithmetic lab](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/arithmetic.html) isolates four methods using one frozen vocabulary table per method, the GPT-2 Mini rotary parent and a two-score classification head. Train all four methods from the parent for 900 steps each, with 32 prompts per step, Adam at peak rate 0.001 and seeds 73, 137 and 211. Inspect validation each 100 steps. Validation pilots informed the encoding and budget. Score the final checkpoint for every run.

1. Train with both “more” and “less” for each sum and threshold.
2. Keep “more” only. For two known non-equal numbers, the opposite inequality has the opposite answer. Negate the model margin for the second question. The input count drops from 512 to 256 across both tests. This shortcut breaks at equality.
3. Map numbers 0–48 to equally spaced positions. Take the first four numeric token vectors in the parent, use QR to create orthonormal axes and multiply by the mean norm of the 49 original vectors. For an addend use the first direction plus `(n/24 − 0.5)` times the second. For the threshold use the third direction plus `(n/24 − 1)` times the fourth. Reserved threshold rows never appear among the original task IDs. The encoder observes only the three numbers and their roles.
4. Add training questions with thresholds four or eight units from the sum when the threshold remains within 0–48. Keep the optimizer budget fixed.

Hold out entire unordered operand pairs. The regular test has 32 unseen pairs of numbers in 1–23. The stress test has 32 pairs involving a larger addend in 24–39 and a second in 1–7. All thresholds are one or two units from the correct sum. Score the eight questions about a given pair together for the strict metric and resample those groups for per-seed 95% intervals. The two mirrored answers are dependent. This task does not measure free-form calculation.

### Isolating numerical drift

```sh
python -m gpt.arithmetic_study --data runs/library/tasks --config configs/arithmetic-aligned.json --output runs/arithmetic-002
python -m gpt.arithmetic_report runs/arithmetic-002
python -m gpt.precision_report runs/arithmetic-001 runs/arithmetic-002
```

The [optimizer comparison](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/arithmetic.html#precision) is a follow-up to the observed disagreement in the first experiment. It reuses the evaluation sets and makes no model selection. The optional `--aligned-adam` flag sorts trainable parameters by name, applies the same global gradient clipping calculation and executes the two Adam moment updates and bias corrections in the same operation order. It requires CPU FP32 parameters. A small unit test compares 100 updates with ordinary PyTorch Adam.

- Check config, software, token table, model source, training, validation and evaluation hashes before comparing results. The optimizer, worker code and binary can differ. Score the full final parameter arrays, the maximum discrepancy in training loss, and the first update with an absolute loss discrepancy greater than 0.0001. Each plotted point is a maximum over 15 successive updates.
- The counts cover four methods × three seeds × 512 answers. A shared answer reused in the opposite direction still counts as two questions. These counts do not represent independent statistical observations.
- Matching parameters on this host gives a reproducibility check. The [PyTorch numerical accuracy note](https://docs.pytorch.org/docs/2.15/notes/numerical_accuracy.html) explains why other backends, releases and operation orders can differ. We did not isolate any single floating-point operation as the cause.

## One-step proof questions

```sh
python -m gpt.proof_data --source runs/rules --output runs/proofs
python -m gpt.step_study --data runs/proofs --output runs/steps-001
python -m gpt.step_report runs/steps-001
```

The [proof exercise](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/proofs.html) uses a different task from full RuleTaker. A deterministic interpreter reads the theory column. It identifies the 91 distinct unordered pairs of same-subject properties required by eligible two-condition deductions in the training partition. No original test claims or labels enter this exercise.

1. Assign 59 requirement pairs to training, 16 to validation and 16 to the test with seed 1627. Generate short, balanced prompts. The answer reports whether both required properties occur. Each test set includes 16 questions per held-out requirement pair. A second set adds an irrelevant property.
2. Start from the same rotary GPT-2 Mini parent. Compare ordinary words, then rename properties by appearance, then include irrelevant properties in training. Each method uses 750 updates, 16 examples per update, 14 tokens per prompt, three seeds and both engines. Restore the entire vocabulary before scoring.
3. Score individual decisions, both sides of a pair, all 16 questions per requirement and the separate missing-property and supported-property subsets. Resample by requirement for uncertainty. Renaming creates just six distinct simple inputs and 18 with a distractor. A perfect score can come from recognizing templates.
4. Keep the deterministic interpreter score on the full 512 RuleTaker questions separate from every neural result. It knows the formal rule grammar and the closed-world assumptions used in this dataset. Its output is a reference check.

## CPU cost of active vocabulary rows

```sh
python -m gpt.adapt --config configs/active-cost.json --data runs/library/tasks --output runs/active-001
python -m gpt.choice_report runs/active-001 --data runs/library/tasks
```

[Active rows](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/decisions.html#active-cost) compares a trainable vocabulary of 40,478 rows with the 68 rows needed to handle all training and validation tokens. Its two-score decision head and Adam without weight decay leave every unused row unchanged. A full vocabulary language-model loss uses all rows. Each test operates on a reconstructed full-size checkpoint.

In decisions-002 each method runs for 2,400 updates. The separate timing repeat retains its seeds, initial weights, questions, batch size 32 and peak rate 0.0005, with an abbreviated 240-update cosine schedule. Rotate the method and engine order. Record wall and process CPU time for each update, including sample selection, forward pass, loss, backward pass, clipping and Adam. Exclude the first 12 updates from the timing repeat's ratios. Report CPU microseconds per question, elapsed throughput, nearest-rank percentiles and sampled worker RSS. For each seed, compare full with compact under the same budget and then take the median ratio. Do not compare final quality across the two budgets as an isolated row effect.

## Training on an Apple GPU

Prepare the [optional proof links](datasets/README.md#add-the-proof-steps-to-a-mixed-run) first. This separate experiment needs an [MPS-capable PyTorch build](https://docs.pytorch.org/docs/2.15/notes/mps.html). The language comparison and inference benchmarks remain CPU measurements.

```sh
python -m gpt.device_study --data datasets/with-proofs --output runs/devices-001
python -m gpt.device_report runs/devices-001
```

The [device study](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/devices.html) compares two devices and two microbatch sizes in a factorial design. Use the same effective batch, one CPU thread per worker, three timing repeats and one seed. The GPT-1 parent is mixed-python. The GPT-2 parent is gpt2-rotary-python. Use a fresh Adam optimizer with peak rate 0.0002, cosine decay and no dropout. These are timing trials with an independent validation check. The selected download checkpoints come from paired-005 and paired-006.

- For each stream, select 64 training starts and eight validation starts without replacement. Adjacent windows can overlap. Sample from separate train and validation files. With 14 streams this gives 896 training and 112 validation windows of 33 IDs each. Shuffle the training windows once. The plan contains no benchmark test windows by design. The same questions may occur in related sources, and the proof presentation deliberately reuses RuleTaker training theories.
- The optional `--batch-plan` interface in both trainers takes a private SafeTensors file. Store int64 `train[updates, batch, context + 1]` and `validation[windows, context + 1]` arrays. Set `--steps` and `--eval-windows` to their exact sizes. The plan replaces corpus sampling. The worker verifies tensor names, sizes, type and ID range. The study verifies the complete input and initial checkpoint hashes before every run.
- Each of 56 updates uses 16 sequences of 32 targets. Either process the full 16 at once, or divide each group of four's loss by four before accumulating gradients. Clip once and take one Adam step. Total targets per run are 28,672, with 24,576 counted in steady-state throughput. The first eight updates remain in the published trace. Evaluation occurs at the start and every 14 steps.
- Include input transfer in the rate. Stop the timer after MPS work has completed, using torch.mps.synchronize in Python and a scalar read after the update in Rust. Both wait on the device. CPU wall measurements use the original synchronous path. Summarize each repeat's rates and report medians and ranges. The p99 over 48 timed updates equals the slowest observed update.
- Check every final model against a common CPU validation pass, broken down by source. Reject absolute disagreement above 0.0001 nats per token. Rescoring happens after training, outside the measured worker. Record the end-to-end worker duration and sample process RSS at a requested 10 ms interval. RSS is not a measure of total GPU memory. Neither clock measures electrical power.

## Verifying the released site

Run in the activated Python environment from the [setup guide](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/guide.html#setup). On macOS, if Cargo cannot load LibTorch after the build, use the guide’s command-scoped fallback path for the test runner.

```sh
source rust/env.sh
cargo build --locked --manifest-path rust/Cargo.toml
python -m gpt.checkpoints
python -m unittest -v
cargo fmt --manifest-path rust/Cargo.toml --check
cargo test --locked --manifest-path rust/Cargo.toml
node --test test_browser_cache.cjs test_speed_budget.cjs test_strategy_plans.cjs
rust/target/debug/benchmark-report --pages
python -m http.server --directory docs 8080
```

Check both mobile and desktop layouts. Exercise every model, engine, study and seed selector. Verify the hosted measurements against the reviewed summaries, verify all Hugging Face weights against the registry, and confirm a streamed generation with caching on and off. Keep the private plans, prompt IDs, generated IDs and local checkpoints outside Git.

## Timing frozen checkpoint evaluation

[Inspect the timings](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/scoring.html) · [Check individual losses](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/scoring.html?study=scoring-002#precision) · [Settings](configs/scoring.json) · [Python scorer](gpt/score_windows.py) · [Rust scorer](rust/src/score.rs)

Testing took 54.5% of worker time in the [36 short training runs](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/sampling.html#clocks). To test two possible changes, freeze the released twelve-source GPT-1 Mini and rotary GPT-2 Mini checkpoints. Both backends load the same Python-trained file for each model. This isolates evaluation costs from training and model selection. These checkpoints differ from the models used in the sampling experiment.

| Fixed input | Short test · scoring-001 | Full test · scoring-002 |
|---|---:|---:|
| Distinct test windows | 96 | 1,421 |
| Targets per model per trial per setting | 3,072 | 45,472 |
| Timed batches for one CPU window at a time | 96 | 1,421 |
| Timed batches of eight on CPU or GPU | 12 | 178 |
| Windows in the last batch of eight | 8 | 5 |
| Warmup windows, excluded from scoring rates | 8 | 8 |
| Workers, including both runtimes | 48 | 48 |

1. Verify the checksums of the twelve original test files against [the screen](docs/studies/window-audit-001/report.json). Draw eight retained windows per source without replacement using seed 73. For the full test, keep each prefix of eight and append that source’s remaining rows in their original order. Warm up on the first eight windows and score them again as part of the timed pass. Count each distinct target once in the quality analysis.
2. Keep FP32 weights, evaluation mode, a single CPU thread and the 40,478-token vocabulary. Compare one CPU window with a batch of eight. Next, keep eight windows and move from CPU to the Apple GPU. Use the same inputs and task in both runtimes. Run four fresh processes per condition. The schedule reverses model and runtime order and rotates the starting method. The trials share a host, so read the ranges before comparing medians.
3. **Timed scoring** starts at input transfer. It includes the forward pass, full log-softmax, target loss, top-five selection and both blocking transfers back to CPU. The timer stops before converting results to lists and writing JSONL. **Worker time** starts before launch and ends when the launcher observes exit. This includes loading, warmup, output and waiting. Report warmup separately. The remaining time cannot identify process startup on its own.
4. **Process CPU time** counts work consumed by the scoring process. GPU execution and energy use need separate instruments. **Peak RSS** is sampled every 10 ms across the worker lifetime. A sample can miss a short peak or a GPU allocation. The launcher’s file verification between runs falls outside worker time.
5. For each setting, pool timed batches across four trials to calculate nearest-rank p50, p95 and p99. Keep the incomplete final batch. Compare matched trial numbers by dividing the prior value by the new one and taking the median of those four ratios. For the runtime comparison use Python divided by Rust. A ratio above 1 means less time or memory for the new case. Ratios of unrelated medians and estimates for a hypothetical longer job answer different questions.
6. For each target, compare the loss in nats, the preferred token and the ordered list of five predictions. Check top-one and top-five hits against the actual target. Keep the maximum absolute difference and count differences strictly above 0.0001 nats at both token and window level. The marker is diagnostic. A small mean gap cannot certify token-level equivalence. The [PyTorch accuracy notes](https://docs.pytorch.org/docs/2.15/notes/numerical_accuracy.html) discuss floating-point differences across devices and batch shapes.
7. The timing page pools all selected targets. In the [language comparison](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/holdouts.html#sensitivity), every source has equal weight. The full screen leaves unequal source sizes. Use the same weighting for a score comparison. The short sample is part of the full set. Do not add the two counts or treat four timing repeats as four fresh tests.

### Verify using only the public traces

```sh
python -S -m gpt.scoring_report --study scoring-001
python -S -m gpt.scoring_report --study scoring-002
python -S -m unittest -v test_scoring_report
node --test test_speed_budget.cjs
```

For each study, `report.json` records the configuration, runtime versions, weight digests, selected positions, worker order, trial details, group summaries and comparisons. `runs.csv` provides one row per worker. The [short](docs/studies/scoring-001/datasets.csv) and [full](docs/studies/scoring-002/datasets.csv) dataset tables provide one row per model, runtime, setting and source. Each loss or hit delta is current minus baseline. A blank cell means no earlier setting or matching Python baseline applies. An exact zero means those measurements agreed. Timing repeats do not count as extra examples. A batch may span two sources, so the CSV keeps time at the worker level. `observations.jsonl` includes each timed batch and warmup. `scores.jsonl` stores one copy of each distinct score profile. Each row of a profile records the source, zero-based position in the original test file, 32 losses, hit counts and SHA-256 digests of the first choices and ordered top five. A profile must repeat exactly in all four trials for a condition. The public review recomputes the estimates, hit totals and change counts. Recreating the predictions or authenticating the hits from scratch needs the private inputs.

### Repeat with the original private test files

Start from the benchmark environment above. The [offline archive](datasets/README.md#keep-a-whole-task-in-view) can supply `evaluation` in place of `runs/paired-006`. Pass its location with `--reference`. The first run downloads two pinned model files and their configs. The Rust binary must match the local PyTorch build. The original jobs used the Cargo debug build, including the native LibTorch kernels.

```sh
source .venv-gpt/bin/activate
source rust/env.sh
cargo build --manifest-path rust/Cargo.toml --locked --bin transformer-forge
export OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
python -m gpt.scoring_study --output runs/short-replay
python -m gpt.scoring_study --all-windows --output runs/full-replay
mkdir runs/timing-review
cp -R docs/studies/window-audit-001 docs/studies/rescore-001 runs/timing-review/
python -m gpt.scoring_report --site runs/timing-review --export runs/short-replay
python -m gpt.scoring_report --site runs/timing-review --export runs/full-replay
```

On hosts without Apple GPU support, pass `--cpu-only` to both collection commands. That produces only the CPU comparison. Use fresh folders for every repeat. Keep raw predictions and token tensors under `runs/`. Export and review metrics in a staging directory, then assign a new ID for any public rerun. The historical folders must remain unchanged.

## Prompting with a worked example

[View the results](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/prompting.html) · [Predeclared plan](EXPERIMENT_PLAN.md)

The `prompt-001` study loads each of six 56-update, 256-position checkpoints in both inference runtimes. `prompt-002` loads one twelve-source checkpoint per family in both runtimes. The same 64 synthetic additions, balanced by carry, are used throughout. Each pair of operands appears once. The demonstration uses different operands. These questions were not screened against the original pretraining corpus.

Within each study, direct, worked and unrelated examples have exactly 28 input tokens after left-padding with period tokens. The budgets are 12 output tokens for `prompt-001` and four for `prompt-002`. All generation is greedy on CPU, with a batch of eight, three warmup batches and a KV cache. Each question receives one call with no retry. The short output budget limits the derivation check. Evaluate the studies separately because the checkpoints, training history, context and output limits differ.

The parser accepts an explicit numeric answer or a leading standalone integer. It verifies generated equations independently. A complete derivation must solve the original sum. Unparseable and truncated continuations remain in the denominator. Numeric outcomes and SHA-256 output fingerprints are public. Prompt IDs, answer keys and decoded outputs remain in the ignored run folder.

```sh
python -m gpt.prompt_audit --site docs/studies/prompt-001
python -m gpt.prompt_audit --site docs/studies/prompt-002
python -m unittest -v test_prompt_study
```

To repeat, use fresh folders and the original checkpoints. The private input generator and scoring code are in `gpt/prompt_study.py`. These commands need the matching local checkpoints, tokenizer and Rust binary. Record a new ID for a published rerun.

```sh
source .venv-gpt/bin/activate
source rust/env.sh
python -m gpt.prompt_study --config configs/prompt-001.json --output runs/prompt-replay-001
python -m gpt.prompt_study --config configs/prompt-001.json --output runs/prompt-replay-001 --report runs/prompt-review-replay-001
python -m gpt.prompt_study --config configs/prompt-002.json --output runs/prompt-replay-002
python -m gpt.prompt_study --config configs/prompt-002.json --output runs/prompt-replay-002 --report runs/prompt-review-replay-002
```

## Interpreting evidence in the atlas

The [experiment planner](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/strategies.html) exports a proposal as JSON. Record an actual run with its own ID and effective configuration. Preserve the proposal, source selection, tokenizer, seeds, update budget and both execution paths. The planner’s calculations explain a cost or probability under stated assumptions. They supply no performance estimates for these checkpoints.

For a new plan, add its control, primary paper and section, comparison across runtimes, measurement and failure case to [the catalog](docs/research/techniques.json). Connect it to a [goal](docs/research/strategies.json), a [related issue](docs/research/work.json) and [suitable inputs](docs/research/sources.json). Keep follow-up studies distinct from the original method. Add measured status only after reviewing linked reports and recording failures. Run `python -S -m unittest test_learning test_atlas` and `node --test test_strategy_plans.cjs` to validate the links and calculations.

[Technique entries](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/techniques.html#catalog) use two kinds of source links. A paper describes a method or supplies context. A repository link identifies the reviewed code. For an empirical claim, use the associated run JSON and the study’s own recorded revision. A component can participate in a run without having an isolated measurement.

For example, in [paired-003](docs/experiments/paired-003/report.json) and [paired-004](docs/experiments/paired-004/report.json), subtract the control test loss from the rotary test loss separately for each runtime. Both suites use identical test and tokenizer digests. The first starts from a checkpoint with an 8M-token training pool. The second trains from scratch with a 12M-token pool. Each run actually consumes 51,200 training targets. The plot uses the original next-token loss, with the signed change calculated before rounding. Agreement across the two implementations checks consistency on a shared experiment. Repeating with independently trained seeds would answer a different question.

The [reading index](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/references.html#bibliography) cites the first posting year for arXiv. Use the upstream card or pinned inventory for dataset counts. The companion paper can describe a different corpus, model or protocol. Run `python -m unittest test_atlas test_learning` to check links, citation roles and claims about the published data without retraining.

## Study source revisions

Run `python -m gpt.audit_sources` from a full Git clone. It reads file contents from the local Git object store and compares SHA-256 digests with the reviewed reports. No historical checkout or data access is required.

| Study | Source revision | What the record covers |
|---|---|---|
| decisions-001 | `831765b` | Original closed-choice study |
| decisions-002 | `0286b80` | Active rows, regularization and premise order |
| rules-001 | `701d191` | Context sweep |
| steps-001 and arithmetic-001 | `86ddac2` | Missing premises and number comparisons |
| arithmetic-002 | `f59449e` | Matched Adam operations |
| active-001 | `003085d` | Process CPU time for active rows |
| decoding-001 | `bcb04cf` | Greedy output equality and wall time |
| decoding-002 | `53f3e53` | Process CPU time per output |
| devices-001 | `9bb5592` | CPU and Metal, accumulated and full batches |
| window-audit-001 | `7fae1cd` | Exact row screen and replay of training draws |
| rescore-001 | `7fae1cd` | Single-window CPU evaluation |
| packing-001 | `a31a511` | Separate and combined training file reads |
| coverage-001 | `7b110e4` | Record boundaries and adjusted training starts |
| sampling-001 | `a8438ff` | Proportional and balanced runs after the shorter-test fix |
| whole-001 | `4081292` | Whole-record runs using the original balanced controls |
| scoring-001 | `45eb589` | 96 test windows, batched CPU and Apple GPU |
| scoring-002 | `a89d6b5` | All 1,421 retained windows and the partial final batch |
| prompt-001 | `6b8c51d` | Worked arithmetic examples |
| prompt-002 | `69f7264` | Short-context prompt replay |
| practice-001 | `13c3ed7` | Disjoint arithmetic training |
| rehearsal-001 | `f35a9ed` | Language rehearsal |
| curriculum-001 | `f10d523` | Validation-gated schedule |
| bpe-001 | `38df778` | Seeded segmentation plans |
| dsir-001 | `0f424ff` | Twelve-source selection and matched training |
| calibration-001 | `2fd2f49` | Frozen margin inference and independent fits |
| contextual-001 | `d9f8eeb` | Neutral estimates, demonstrations and both label mappings |
| prior-001 | `cebc523` | Earlier-question estimates and matched replay |
| moment-001 | `baa6d8d` | Factored Adam for the tied table |
| projection-001 | `58fef24` | Rank-eight projection and native SVD checks |
| adapter-001 | `0e5fd71` | Rank-four adaptation on grouped arithmetic and language retention |

All 464 source entries across 29 studies and the two scripts for screening and coverage match the recorded revisions. For paired-005, all 30 files match `831765b`. For paired-006, 31 of 39 match `68b879f`, including the Python and Rust model, trainer, measurement code and benchmark runner. Eight reporting, diagnostic and other experiment modules were in progress outside that base revision. The audit lists each one. The original hashes remain in the report. Reproduce the language model with the recorded settings and use this release for the additional reports. Do not assume that a checkout of the paired-006 base reproduces the entire analysis directory.

When comparing methods, count each model query, including the second question in joint scoring. The matched efficiency check flagged examples where individual successes regressed despite higher aggregate accuracy in the arithmetic and ordering studies. Optimizer alignment is a numerical reproducibility result. A two-question score can consume two calls for one decision. The active-table change kept the call count and all outputs fixed.

## Arithmetic practice

[Inspect the study](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/practice.html). Four fixed-budget runs start from the original twelve-source parents. Each trains for 800 updates on an identical plan of 6,400 answer targets sampled from 692 disjoint training pairs. The 64 validation pairs control no checkpoint selection; the final checkpoint is evaluated on 64 test pairs. Pair reversals remain in the same split. The synthetic questions were not screened against the original pretraining corpus.

Each of 24 generation workers scores three equal-length conditions with both training implementations and inference runtimes. Eight additional workers score 96 screened language windows, eight per source; the equal-source mean is not the complete test-set loss. Reported p50, p95 and p99 are batch-level measurements. Worker wall times include setup, while generation throughput excludes setup; sampling overhead and contention on the shared host limit runtime comparisons. Training process CPU time was not recorded. The original progress display printed 256 context tokens instead of eight supervised targets per update. Those logs remain intact; both trainers now display the latter, and the report computes target throughput from measured update times.

A post-hoc diagnostic chooses the most common sum in the unique training-pair pool, breaking ties toward the smaller sum; no test answer is used to choose it. Its 2/64 test score is a check made after seeing the main outcomes, not a preregistered comparison. One seed and a short output budget limit conclusions.

```sh
python -S -m gpt.practice_audit --site docs/studies/practice-001
python -m unittest -v test_practice_study test_target_position
```

To repeat with the original local parent checkpoints, tokenizer, prompt-study questions and Rust binary, use a fresh directory. The result depends on the recorded seeds, configuration, device and training plan; do not overwrite the historical runs.

```sh
source .venv-gpt/bin/activate
source rust/env.sh
python -m gpt.practice_study --output runs/practice-replay-001 --mode prepare
python -m gpt.practice_study --output runs/practice-replay-001 --mode train
python -m gpt.practice_study --output runs/practice-replay-001 --mode evaluate
python -m gpt.practice_report --input runs/practice-replay-001 --output runs/practice-review-replay-001
python -m gpt.practice_audit --site runs/practice-review-replay-001 --raw runs/practice-replay-001
```

The recorded source revision for this run is 13c3ed7. The progress-label correction was made afterward, without changing the saved weights or original measurements.

## Language rehearsal

[Inspect the study](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/rehearsal.html). Two data-order seeds share one pretrained parent per family. Twenty-four matched workers each run 800 FP32 Apple GPU updates on eight supervised targets, with identical initialization, optimizer schedule, arithmetic-validation rows and saved plans in Python and Rust. Arithmetic-only consumes 6,400 arithmetic targets; mixed consumes 3,200 arithmetic and 3,200 language targets; language-only consumes 6,400 language targets. The mix changes both composition and arithmetic exposure at a fixed update budget.

Language examples are drawn from the recorded 4M-token twelve-source parent mixture. Source-boundary crossings are rejected. Each candidate is screened against every 29-token span of all 1,536 historical test rows and the original language-validation stream. Six and five candidates respectively matched held-out spans for the two seeds. A separate exact-span screen removed one of 96 language-validation windows that overlapped the selected test sample. These checks do not establish document-level independence or remove pretraining exposure.

One hundred evaluation workers score the same two 64-question banks and the 96-window language sample in both inference runtimes. The fresh bank uses one operand outside the arithmetic training range. Inputs are 28 padded tokens and generation is greedy for four tokens. Both banks remain potentially exposed during earlier pretraining. A post-hoc constant is chosen solely from unique practice-training pairs; it consumes no model calls. Report exact answers, parse coverage, per-question gains and losses, and per-source language loss separately.

Twenty additional validation workers score the 95 remaining language-validation windows. A rule committed before test review picks the mixed-arm seed with the lowest equal-source mean averaged over both trainers and inference runtimes; it selected seed 73 in each family. Validation and test each weight the twelve sources equally, despite the validation set containing seven SynLogic windows and eight for every other source. The original test sample has eight per source.

Worker times include startup and shutdown. Batch p50/p95/p99 exclude setup; generation throughput uses generated tokens only. Process CPU is available for generation but was not recorded for training or language scoring. Sampled RSS is process memory and can miss peaks; it is not GPU peak allocation. Timing was collected on a shared computer and does not rank the implementations.

```sh
python -S -m gpt.rehearsal_audit --site docs/studies/rehearsal-001
python -m unittest -v test_rehearsal_study test_practice_study
```

To replay, retain the original local parent weights, practice split, prompt questions, screened language windows, 4M-token pool and their checksums. Use a new run folder and do not overwrite historical artifacts.

```sh
source .venv-gpt/bin/activate
source rust/env.sh
python -m gpt.rehearsal_study --mode prepare --output runs/rehearsal-replay-001
python -m gpt.rehearsal_study --mode train --output runs/rehearsal-replay-001
python -m gpt.rehearsal_study --mode evaluate --output runs/rehearsal-replay-001
python -m gpt.rehearsal_validation --mode prepare --output runs/rehearsal-replay-001
python -m gpt.rehearsal_validation --mode collect --output runs/rehearsal-replay-001
python -m gpt.rehearsal_validation --mode summarize --output runs/rehearsal-replay-001
python -m gpt.rehearsal_report --input runs/rehearsal-replay-001 --output runs/rehearsal-review-replay-001
python -m gpt.rehearsal_efficiency --site runs/rehearsal-review-replay-001 --tool /path/to/agents_md/scripts/evaluate_efficiency.py
python -m gpt.rehearsal_audit --site runs/rehearsal-review-replay-001 --raw runs/rehearsal-replay-001
```

The data and training runner are pinned to revision f35a9ed. The validation-selection rule is pinned separately to eeb9fd2. Full Git history is required for source verification. The public report excludes prompts, corpus excerpts, token IDs, model weights and local paths.

## Automatic curriculum progression

[Inspect the staged pilot](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/curriculum.html). Four 200-update stages use the same parents, paired training plans and validation inputs in Python and Rust. The shuffled control interleaves easy and harder examples throughout; the fixed schedule changes after 400 updates; the adaptive schedule checks a predeclared threshold on 64 arithmetic-validation pairs after each easy stage. Every schedule restarts Adam and its learning-rate schedule at each stage. The adaptive gate stalled in both families and both data-order seeds. Repeated validation can overfit the schedule; the 64-pair validation set includes harder examples while the initial easy training stage excludes them.

Half the training targets are screened language windows. Each run therefore uses 3,200 language targets and 3,200 arithmetic targets, with different easy/hard arithmetic exposure by schedule. The report logs source counts and stage transitions. The new 64-question bank is disjoint by unordered pair from the previous two banks and the practice splits. Earlier pretraining exposure remains unknown; the 96-window language test and earlier two question banks are reused. No tested checkpoint solved the new bank. The previous mixed-replay checkpoints were evaluated on the same banks, but optimizer restarts and sampling differ, so that historical comparison does not isolate the gate.

The adaptive seed for each family is chosen by equal-source loss on the 95 language-validation windows, averaged over both trainers and inference runtimes, with the smaller seed breaking ties. Test results do not choose the checkpoint. Generation uses one call per question, 28 padded input tokens and four greedy output tokens. Process RSS is sampled, training process CPU and GPU peak memory were not recorded, and shared-host timing does not rank implementations.

```sh
source .venv-gpt/bin/activate
source rust/env.sh
python -m gpt.curriculum_study --mode prepare --output runs/curriculum-replay-001
python -m gpt.curriculum_validation --mode prepare --output runs/curriculum-replay-001
python -m gpt.curriculum_study --mode train --output runs/curriculum-replay-001
python -m gpt.curriculum_validation --mode collect --output runs/curriculum-replay-001
python -m gpt.curriculum_validation --mode summarize --output runs/curriculum-replay-001
python -m gpt.curriculum_study --mode evaluate --output runs/curriculum-replay-001
python -m gpt.curriculum_report --input runs/curriculum-replay-001 --output runs/curriculum-review-replay-001
python -m gpt.curriculum_efficiency --site runs/curriculum-review-replay-001 --tool /path/to/agents_md/scripts/evaluate_efficiency.py
python -S -m gpt.curriculum_audit --site runs/curriculum-review-replay-001 --raw runs/curriculum-replay-001
```

The data, training and validation code are pinned to revision `f10d523`; retain the original private data and prior checkpoints, and use a fresh run folder. The report exports no prompts, token IDs, model weights or corpus excerpts.

## Seeded BPE-dropout

[Compare the BPE-dropout pilot](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/bpe.html). A seedable Python implementation applies probability 0.1 to eligible merge occurrences, using the original GPT-1 vocabulary and merges; both Python and Rust trainers read identical prepared plans. The normalizer and pre-tokenizer remain unchanged, network dropout is off, and every selected training excerpt is checked against the pinned tokenizer when BPE-dropout is zero. The Rust trainer does not implement a separate BPE-dropout sampler. The original preparation did not separately record the tokenizer-file hash; a post-run replay verified the pinned hash and reproduced every plan and held-out input. The current loader checks the hash at startup for future runs.

TinyStories and Wikipedia each contribute at least 125,000 original UTF-8 bytes from clipped training excerpts. Equal-text runs tokenize the identical selected excerpts once, with different token counts, padding and possibly different numbers of optimizer updates. Equal-target runs train for 100 updates of eight 32-target sequences; the amount of represented text can differ. The reported byte range in the latter includes complete documents and bounds a partly consumed document. A synthetic separator joins records; padding is counted separately. More updates in the equal-text arm also change the length of its cosine schedule.

Evaluation always uses deterministic BPE. The 64 validation and 128 test windows are selected from distinct held-out documents, with 32 and 64 windows per source. The training plans are screened against exact 29-token spans in the current and historical held-out material, including overlapping starts. Current validation and test share no such spans with each other. A post-hoc screen also reports overlap with previously used historical holdouts; these checks cannot rule out near duplicates or exposure during earlier pretraining. The byte-normalized score is negative log likelihood divided by normalized UTF-8 bytes; the normalizer is lossy and this is not a lossless compression rate. Rare-word metrics cover target positions belonging to normalized alphabetic words seen no more than five times in the full selected training pool, including unseen words. Equal-target runs consume only a prefix of that pool.

The equal-target dropout seed is selected before test scoring by the lowest equal-source validation loss averaged across both trainers and both inference runtimes. Previous replay checkpoints are evaluated on the same test inputs as a historical reference, but their training data and optimizer schedules differ. Scoring and 16-token greedy generation use 128 fixed inputs in batches of eight. Percentiles use 16 timed batches; sampled RSS can miss peaks, GPU peak allocation and training process CPU time are unavailable, and the shared host does not support a runtime ranking.

```sh
source .venv-gpt/bin/activate
source rust/env.sh
python -m gpt.bpe_study --mode prepare --output runs/bpe-replay-001
python -m gpt.bpe_study --mode train --output runs/bpe-replay-001
python -m gpt.bpe_study --mode validation --output runs/bpe-replay-001
python -m gpt.bpe_study --mode evaluate --output runs/bpe-replay-001
python -m gpt.bpe_provenance --output runs/bpe-replay-001
python -m gpt.bpe_report --input runs/bpe-replay-001 --output runs/bpe-review-replay-001
python -m gpt.bpe_efficiency --site runs/bpe-review-replay-001 --tool /path/to/agents_md/scripts/evaluate_efficiency.py
python -m gpt.bpe_audit --site runs/bpe-review-replay-001 --raw runs/bpe-replay-001
```

The prepared data and training runner are pinned to revision `38df778`. Retain the pinned raw shards, previous local checkpoints and tokenizer, and choose a fresh run directory. Private document positions, hashes, input token IDs, raw predictions and model weights stay under `runs/`.

## Twelve-source importance resampling

[Open the selection report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/dsir.html) · [Read the protocol](DSIR_PLAN.md) · [Check the recipe](configs/dsir-001.json) · [Study the method](https://proceedings.neurips.cc/paper_files/paper/2023/hash/6b9aa8f418bde2840d5f4ab7a02f663b-Abstract-Conference.html).

**Question.** At fixed exposure to every source, does drawing documents that resemble FineWeb-Edu help next-token prediction? The original DSIR paper uses word features. Our adaptation hashes GPT token unigrams and bigrams in 33-token excerpts. It fits one reference distribution on 1,024 training records and one denominator per source on 128 different records, with 0.5 added to each of 10,000 buckets. The KL check uses 512 more FineWeb-Edu records that enter neither the fitted distributions nor the training plans.

**What stays fixed.** The 186,134,748 packed training tokens are an inventory. Each source supplies 256 eligible candidates for a single frozen pool. We sample 128 without replacement per source. One plan contains 1,536 windows, 49,152 targets and 192 batches of eight. Uniform, raw DSIR and softened DSIR share the same random noise, source at every batch slot, parent, FP32 Apple GPU settings and Adam schedule within each seed. The softened exponent targets an initial effective count of at least 128. This describes the distribution before the first draw. Each method still trains on 128 distinct documents per source. The failed 320-candidate preflight and the uniform amendment appear in the study plan and metadata.

**Study unit.** Each family has one parent, four data-order seeds and two trainers. Average the two trainers and two CPU engines within each seed. Compare policies on four paired differences per family. Preserve each source, each seed, top-1 and top-5, worst source and the original four sources. Paired changes use candidate minus baseline. Negative loss deltas favor the candidate. Using the same test rows for the previous BPE-dropout weights controls evaluation, while the training mix, segmentation, budget and schedule differ.

**Selection and overlap.** Screen exact spans of 29 tokens at every start. Keep one fixed set of 16 validation and 48 test windows per source. After all validation workers finish, freeze the best raw DSIR seed per family by mean validation loss across sources, trainers and inference engines. Never choose the policy from test results. Score all three policies and the two historical references on the same 18,432 targets. The reused historical banks leave near-duplicate and earlier exposure risks. The test measures token prediction. It cannot establish reasoning ability.

**Clocks.** Training traces include every update and periodic validation. Scoring uses one warm-up batch, generation uses three, and nearest-rank percentiles include only timed batches. Each greedy request has eight prompt tokens and 16 generated tokens with a KV cache. Report six batches per source and 72 overall for each test or generation worker. The worker total adds the elapsed times of the 48 training, 96 validation, 108 scoring and 108 generation processes once. It includes setup within the workers. Preparation, export, audits, and the 96 diagnostic forward passes on one validation window are separate. Child CPU time includes user and system time. Sampled resident memory uses a 10 ms interval and excludes any claim about peak GPU allocation. Shared-host timings do not support ranking the implementations.

**Run totals.** The 9,216 updates took 671.63 worker seconds including validation inside the training loop. All 360 workers took 2h 44m 23s of summed wall time and 24m 58s of process CPU time. The largest sampled RSS was 476.59 MiB. The [timing dashboard](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/dsir.html#timing) includes 50th, 95th and 99th percentiles for updates, testing, generation and the first token. The public logs contain the unrounded samples.

**Coverage.** The [efficiency check](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/studies/dsir-001/efficiency.json) evaluated the last prediction in each of 576 contexts. Each method used one pass per context. Of 394 comparisons, 288 lost at least one correct answer and 232 of those gained as many or more elsewhere. A total tie hid changed answers in 24 comparisons. These are paired checks on reused examples, so they do not count independent experiments.

**Implementation agreement.** Across 54 checkpoint comparisons, both inference engines agreed on 995,328 losses and 31,104 greedy outputs. For each new checkpoint, an additional full-vocabulary check covered one validation window. See [logit differences](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/studies/dsir-001/logits.json) for every checkpoint. Repeating a trainer with another runtime and retraining with a different implementation answer separate questions.

### Reproduction

From a full clone, verify the public evidence with the standard library. The audit reads the original input source revision `0f424ff` from Git. It checks plan quotas and digests, training and scoring traces, paired changes, validation selection, numerical comparisons, time percentiles and CSV sizes.

```sh
python3 -S -m gpt.dsir_audit
```

A full replay requires the original private `paired-005` and `paired-006` parents, `paired-006` packed splits and test windows, the previous `bpe-001` plans, held-out inputs and selected weights, and the pinned tokenizer. Build the Rust binary, keep it unchanged throughout, use the project environment and choose fresh directories. Set `EFFICIENCY_TOOL` to the local copy of `scripts/evaluate_efficiency.py` from the host agent instructions. It compares the last target per row and records both individual gains and lost correct answers.

```sh
set -e
source .venv-gpt/bin/activate
source rust/env.sh
cargo build --locked --manifest-path rust/Cargo.toml
root=runs/dsir-replay-001
numeric=runs/dsir-replay-001-logits
review=runs/dsir-replay-001-reviewed
for phase in prepare train validation evaluate
do
  python -m gpt.dsir_study --mode "$phase" --output "$root"
done
python -m gpt.dsir_logits --input "$root" --output "$numeric"
python -m gpt.dsir_report --input "$root" --logits "$numeric" --output "$review"
python -S -m gpt.dsir_efficiency --site "$review" --tool "$EFFICIENCY_TOOL"
python -m gpt.dsir_audit --site "$review" --raw "$root" --logits "$numeric"
```

The raw audit reconstructs the selection plans and export and rechecks the saved logit tensors. Use a fresh run ID when changing any inputs. Keep raw model outputs, tensors, excerpts, prompt IDs and document selections local. Export only reviewed losses, counts, row positions, timing samples and digests. Keep these and the ten reviewed downloads in sync with the [experiment log](docs/studies/lessons.json).

## Frozen confidence calibration

[Explore the reliability plots](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/calibration.html) · [Protocol](CALIBRATION_PLAN.md) · [Settings](configs/calibration-001.json) · [Guo et al.](https://proceedings.mlr.press/v70/guo17a.html)

**What changed?** The temperature of a two-choice probability distribution. The 256-position GPT-2 Mini models came from the [RuleTaker context sweep](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/rules.html) with one adaptation seed. Include their parents and the 32- and 128-position variants as checks. GPT-1 has no matched adaptation here. The nine checkpoints stayed frozen. No training loss belongs to this stage. See [the previous training record](docs/studies/rules-001/report.json) for the 600-update runs.

**Keep pairs together.** Rebuild the original 8,576 theory keys and 17,152 visible 32-token suffixes before drawing any new claims. Retain disjoint groups of 192 calibration theories and 256 test theories. One claim in each pair is true. Score them independently, without the sibling claim or its label. These banks come from partitions of the same upstream training file. An exact screen can miss related questions.

**Protect the test.** Fit positive inverse temperatures in Python and Rust on the identical Python-inference calibration margins. Require agreement to 1e−12 absolute or relative tolerance. Seal the nine values before test inference. Apply temperature one and the fitted temperature to the same FP32 margins in double precision. Preserve a tie as yes and compare decisions by margin sign. Positive scaling preserves the answer. It does not retrain a decoder or change the sampling controls in the playground.

**Read three results together.**

- Full-context binary log loss fell from 0.69620 to 0.69307 nats per question. The mean change was −0.00312 with a conditional 95% interval of −0.00365 to −0.00262 across 2,000 draws of whole theories. Brier score fell from 0.25152 to 0.24996. The ten-bin confidence gap fell from 4.52 to 0.61 percentage points. Only 6, 354 and 512 of the 512 test questions fit at 32, 128 and 256 positions, respectively.
- Every setting answered no on every question, scoring 256/512 and 0/256 complete pairs. In a follow-up ranking check the trained full-context models assigned a higher score to the true claim in 155/256 pairs. All margins stayed below zero. That check uses the knowledge that a positive claim exists in each pair.
- A constant 50/50 probability costs 0.69315 nats. The scaled Python-trained model differed by −0.000075 nats, with a paired interval from −0.000147 to +0.000003. Any advantage over this simple forecast remains uncertain. Both engines agreed on all 4,608 matched test margins. All three unadapted parents hit the upper temperature bound of 100.

**Clock boundaries.** Across 126 workers the sum of wall times was 651.48 s and child CPU time was 96.50 s. The largest kernel RSS was 260.23 MiB. On this busy machine the run used reduced scheduling priority while the selection study was running. Use the [resource table](docs/studies/calibration-001/resources.csv) to distinguish 48 or 64 timed batches of eight per checkpoint and engine from 101 timings of a 512-score transform. Three model warm-ups and five transform warm-ups per worker are outside their percentiles. A probability transform consumes no extra model call. The matched efficiency comparison flags all 12 increases in input length at equal accuracy.

### Verify or rerun

The public check needs only a full Git clone and the Python standard library. Full replay additionally needs the original private rules-001 checkpoints, active vocabulary, input tensors, RuleTaker packed splits, tokenizer and local efficiency script. Set `EFFICIENCY_TOOL` as in the selection study. Use fresh run directories and leave existing receipts intact.

```sh
python3 -S -m gpt.calibration_audit

set -e
source .venv-gpt/bin/activate
source rust/env.sh
cargo build --locked --manifest-path rust/Cargo.toml --bin transformer-forge
mkdir runs/calibration-replay-tools
binary=runs/calibration-replay-tools/calibration
rustc --edition=2021 -O rust/src/bin/calibration.rs -o "$binary"
root=runs/calibration-replay-001
review=runs/calibration-replay-reviewed
for phase in prepare fit test
do
  python -m gpt.calibration_study --mode "$phase" --source runs/rules-stage --output "$root" --binary "$binary"
done
python -m gpt.calibration_report --input "$root" --output "$review" --tool "$EFFICIENCY_TOOL"
python -m gpt.calibration_audit --site "$review" --raw "$root" --source runs/rules-stage --tool "$EFFICIENCY_TOOL"
```

The reviewed exports contain signed margins, binary labels, losses, per-bin counts, measurements, numerical comparisons and checksums. Retain raw text, positions, prompts and classification weights locally. The results describe a two-choice test on a single task and cannot measure open-ended answer quality.

## Contextual calibration

[Open the interactive comparison](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/contextual.html) · [Read the design](CONTEXTUAL_PLAN.md) · [Inspect the fixed configuration](configs/contextual-001.json) · [Zhao et al.](https://proceedings.mlr.press/v139/zhao21c.html)

Can we change a decision by subtracting a prompt’s preference for the word “yes”? Use the same 256-position GPT-2 Mini parent and the two adapted checkpoints from the previous study. No training takes place. After excluding earlier theory groups and filtering by length, 391 theories have both claim types. Select 192 from these. Every one of the 384 final claims fits, even after adding two demonstrations that occupy 43 positions.

For each of five prompt variants, score three content-free inputs in one batch. Average their physical yes probabilities and subtract the log odds of this average from each yes-minus-no margin. Match the label semantics after this subtraction. Keep the last token at the same position, and preserve both orders, both label mappings and the no-example control. The averaged probability can differ from the probability of an averaged margin. Keep the main method and each single-input sensitivity check separate. Seal all 30 estimates before test inference.

- The primary metric is the lower accuracy of the two ordinary demonstration orders, averaged over matching trainers and inference engines. Recompute the minimum inside each paired bootstrap draw. A zero interval with no changed answers describes these observations only. One pair of demonstrations cannot represent all prompt choices.
- The trained checkpoints stayed at 192/384 correct with both ordinary orders, answering no throughout. The parent changed **all 384 answers** from no to yes, gaining 192 and losing 192. In both cases the total stayed at 50%. Retain the both-correct and class-frequency columns to expose this failure.
- Reversing the labels changed the meaning of every trained answer. Both models kept choosing “no” even when it meant true. With a given checkpoint, both inference engines produced exactly the same 5,760 corrected margins across 15 comparisons. Switching the trainer changed individual margins by up to 0.00001347 and no decisions.
- The 120 workers took 2,608.97 s in total and used 163.71 s of process CPU time. The largest process RSS was 254.86 MiB. The host was under load during collection. These clocks describe the observed run and cannot establish a speed ranking.
- The efficiency result charges a shared setup batch to the first cold request. It costs three neutral predictions and 768 padded input positions. The 384 actual questions use 48 batches of eight. All model workers have three warm-ups. A single observed neutral batch has no useful tail distribution. The 101 timed transformations per implementation use already computed margins.

Public verification uses Python 3.12 and Git. Activate the project environment if your default interpreter is older. A full model replay needs the original private RuleTaker inputs as in the previous study. Do not replace the original measurement directories.

~~~sh
python3 -S -m gpt.contextual_audit
set -e
source .venv-gpt/bin/activate
source rust/env.sh
cargo build --locked --manifest-path rust/Cargo.toml --bin transformer-forge
mkdir runs/contextual-replay-tools
binary=runs/contextual-replay-tools/contextual
rustc --edition=2021 -O rust/src/bin/contextual.rs -o "$binary"
root=runs/contextual-replay-001
review=runs/contextual-replay-reviewed
for phase in prepare calibrate test
do
  python -m gpt.contextual_study --mode "$phase" --source runs/rules-stage --output "$root" --binary "$binary"
done
python -m gpt.contextual_report --input "$root" --output "$review" --tool "$EFFICIENCY_TOOL"
python -m gpt.contextual_audit --site "$review" --raw "$root" --source runs/rules-stage --tool "$EFFICIENCY_TOOL"
~~~

## Replaying earlier questions as a reference

[Interactive follow-up](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/contextual.html#bank) · [Design](PRIOR_PLAN.md) · [Settings](configs/prior-001.json) · [Batch calibration](https://arxiv.org/abs/2309.17249)

This exploratory comparison was added after the no-example workers had run. Keep it separate from the primary demonstration-order result. The correction uses the same formula as contextual calibration. Instead of estimating the usual yes probability on three placeholders, estimate it on real questions from the previous calibration bank. Hold out **all new test inputs** from this estimate. Drop the labels before passing the scores to either implementation. The bank is balanced by construction.

Use the first 4, 16, 64 and 384 earlier calibration items. Keep adjacent questions together. The full bank is the target comparison. It changed 138 answers in each trained model, gaining 71 and losing 67. Accuracy rose from 192/384 to 196/384 with a conditional interval for the change from −1.82 to +4.17 percentage points. Complete pairs rose from 0 to 19/192. The four-item bank happened to score 200/384. This pattern gives no evidence that enlarging this reference reliably improves accuracy.

The [efficiency audit](docs/studies/prior-001/efficiency.json) checks two different outcomes. In 24 of 42 comparisons the setup needed additional batches at equal or higher aggregate accuracy. Twenty-two of those comparisons lost some previously correct answers. Only two retained all of them. The first audit incorrectly expected the per-question evaluator to flag a turn increase even when questions regressed. The updated check verifies the lost-answer count and independently records extra batches at equal or better total accuracy.

The replay needs **zero new model calls**. A cold start with the full bank would need 48 batches of eight instead of one batch of three placeholders, before warm-ups. Account for this difference when comparing implementations. The report keeps the original workers’ costs separate from computing and applying each estimate in FP64. The public audit recomputes the estimates, transitions, paired intervals and clock summaries using only the released scores. To repeat the timed transforms, install the project environment and provide the efficiency script as above. No raw corpus or model checkpoint is needed.

~~~sh
python3 -S -m gpt.prior_report
set -e
source .venv-gpt/bin/activate
mkdir runs/prior-replay-tools
binary=runs/prior-replay-tools/prior
rustc --edition=2021 -O rust/src/bin/prior.rs -o "$binary"
root=runs/prior-replay-001
review=runs/prior-replay-reviewed
for phase in fit apply
do
  python -m gpt.prior_study --mode "$phase" --output "$root" --binary "$binary"
done
python -m gpt.prior_report --export --site "$review" --raw "$root" --tool "$EFFICIENCY_TOOL"
python -m gpt.prior_report --site "$review" --raw "$root" --tool "$EFFICIENCY_TOOL"
~~~

## Factored optimizer state

Study 85 isolates the second moment of the one tied token table in the Mini GPT models. Start with the [design and decision rule](MOMENT_PLAN.md), [configuration](configs/moment-001.json), [Python implementation](gpt/table_moment.py) and [Rust implementation](rust/src/optim/table_moment.rs). Compare the [interactive report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/moment.html), [source-level losses](docs/studies/moment-001/source-training.csv) and [120 contrasts](docs/studies/moment-001/contrasts.csv).

**The short version.** For a matrix of shape 40,478 × 64, the dense second moment stores 2,590,592 floats. Retaining one mean per row and column takes 40,542 floats. The difference is 10,200,200 bytes in FP32. Both arms keep a dense first moment and update at most 1,024 rows per tile. The full squared-gradient temporary still exists. The count excludes activations, gradients and model weights. The active parameter count excludes unused learned position tensors on GPT-2 Mini with rotary positions.

**Review without a dataset.** Use a full Git clone. The offline check reads each public trace, checks file and code digests, recomputes the paired scores against study 82 and verifies the validation choice. The Rust example runs one update without any model weights.

~~~sh
python -S -m gpt.moment_audit
source rust/env.sh
cargo run --locked --manifest-path rust/Cargo.toml --example table_memory
~~~

**Repeat the measurement.** The measured source revision is `baa6d8d`. Rebuild in a separate checkout to preserve the original measurements. Recreate the private uniform draws using [the study 82 recipe](#twelve-source-importance-resampling). Keep the original metadata, model parents, plans, evaluation inputs and logs together. A fresh experiment uses a fresh output folder. The preparation step checks the parent and input hashes. It retains the first 32 windows per source without changing their relative order. Limit each trainer to one CPU thread. The full cost includes initial evaluation, three checkpoints for validation, training and file writes. The one-step controls and later full-logit diagnostics are separate.

~~~sh
source rust/env.sh
export OMP_NUM_THREADS=1
cargo build --locked --manifest-path rust/Cargo.toml --bin transformer-forge
for phase in prepare preflight train evaluate
do
  python -m gpt.moment_study --mode "$phase" || exit 1
done
python -m gpt.dsir_logits --input runs/moment-001 --output runs/moment-001-logits
python -m gpt.moment_report --output runs/moment-review --tool "$EFFICIENCY_TOOL"
python -m gpt.moment_audit --site runs/moment-review --raw runs/moment-001 --tool "$EFFICIENCY_TOOL"
~~~

Each run sees 12,288 training targets. Evaluation uses 6,144 validation and 18,432 test targets per complete pass. The 192-step MPS uniform models from study 82 use identical test inputs, a longer schedule and four times as many training targets. Their measurements provide context. Use the new 48-step dense runs to isolate the intervention. Keep test performance out of the seed choice, and count ties by the declared rule.

For the private replay, set `EFFICIENCY_TOOL` to the matching `evaluate_efficiency.py`. Check the SHA-256 in [efficiency.json](docs/studies/moment-001/efficiency.json). The utility compares final-position correctness at one forward pass per window. A zero change in the number of passes can still mask lost correct answers. Review the paired losses and full greedy continuation hashes as well. The report never exports raw windows or completions.

The two trainers wrote identical weights for each of the 12 pairs. An offline file identifies its contents. It cannot establish which executable wrote it. The registry lists both trainers for an identical selection, with separate links for their training and timing records. Check both download paths and their immutable hashes. The public selector records the chosen training file separately from the inference engine. In a timing export, an identical pair has trainer value `python+rust` and a separate `trainer_file` field for the selected release. A local import leaves this field null.

## Long-context holdout screen

Read [the fixed screen](CONTEXT_SCREEN.md) before using the 129-token comparison. Use the same offsets and final 32 targets across history lengths. Keep the projected and factored studies’ planned windows distinct from earlier parent pretraining. Count repeated passages, multiple exposure causes, first rejection reasons, represented records, eligible sources and actual targets. An excluded source has no score. If the training plans or expansion change, screen again under a new ID.

~~~sh
python -S -m gpt.context_report
python -m gpt.context_report --export --site runs/context-screen-review --raw runs/context-screen-001 --tool "$EFFICIENCY_TOOL"
python -m gpt.context_report --site runs/context-screen-review --raw runs/context-screen-001 --tool "$EFFICIENCY_TOOL"
~~~

The first command uses only released ranges, hashes and observations. The private replay also rebuilds the workload and checks the original logs. Each matched task is one source pass within one timed block. There are no prompt or completion tokens and no generation turns. Timing includes two warmups and twenty measured blocks per algorithm and language, reported separately.

## Rank-eight gradient projection

Read [the design and decision rule](PROJECTION_PLAN.md), the [locked configuration](configs/projection-001.json) and the [interactive report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/projection.html). The [Python](gpt/table_projection.py) and [Rust](rust/src/optim/table_projection.rs) versions project only the tied token matrix. Both other optimizers in the [previous study](#factored-optimizer-state) remain available.

**What changes.** A thin singular value decomposition finds eight directions in the 64-dimensional gradient at steps 1, 17 and 33. The old moment coordinates persist across rotations. This pilot sets the scale to one, uses a right basis with deterministic column signs and stores two 40,478 × 8 FP32 matrices plus a 64 × 8 basis. Count each live tensor once. A refresh also produces a 40,478 × 64 temporary. The [refresh view](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/projection.html#refresh) separates decomposition time, optimizer time and complete update time. These measurements nest. Adding the three would count some work twice.

**Controls.** We ran 48 dense and projected updates in each of two families, three data orders and two trainers. Both families reuse exactly the parent bytes, training plans, validation batches and 576 held-out test windows from study 85. Each trajectory uses 12,288 targets. Keep the differences against the fresh dense control separate from the [192 historical validation contrasts](docs/studies/projection-001/validation-change.csv). A shared-basis check isolates the projection and Adam arithmetic before each runtime computes its own native basis. Technical repeats do not increase the number of independent data orders.

**Two ways to read the results.** At fixed updates, compare step 48 first. At fixed time, compare the latest completed checkpoint at ten cutoffs from 1 to 512 seconds of update time. No values are interpolated. The curve starts at the parent and stays at the final checkpoint once training ends. This clock excludes validation, process startup, saved weights and the diagnostic probes. Full worker totals and process CPU time appear alongside it. Avoid speed rankings while the host is busy.

**Check the published evidence.** Use a full clone for the source verification. The standard-library audit checks the configuration and historical plans, recomputes training and validation statistics and checks the paired test and inference observations.

~~~sh
python -S -m gpt.moment_audit --site docs/studies/projection-001
python -S -m gpt.moment_audit
~~~

**Reproduce the run.** Use the measured revision 58fef24 in a separate checkout and the same local [study 82](#twelve-source-importance-resampling) draws and [study 85](#factored-optimizer-state) run files. The saved private folders must be available for historical comparisons. Choose new names for any repeats. Set EFFICIENCY_TOOL to the matched-turn evaluator. A separate folder holds the full-vocabulary diagnostics. Its times and the one-step probes stay outside the 120 primary workers.

~~~sh
source rust/env.sh
export OMP_NUM_THREADS=1
cargo build --locked --manifest-path rust/Cargo.toml --bin transformer-forge --example projection_probe
for phase in prepare preflight train evaluate
do
  python -m gpt.moment_study --study projection-001 --mode "$phase" || exit 1
done
python -m gpt.dsir_logits --input runs/projection-001 --output runs/projection-001-logits
python -m gpt.moment_report --input runs/projection-001 --base runs/moment-001 --logits runs/projection-001-logits --output runs/projection-review --tool "$EFFICIENCY_TOOL"
python -m gpt.moment_audit --site runs/projection-review --raw runs/projection-001 --base runs/moment-001 --draws runs/dsir-001 --logits runs/projection-001-logits --tool "$EFFICIENCY_TOOL"
~~~

## Query and value adapters

Start with the [run design](ADAPTER_PLAN.md), [settings](configs/adapter-001.json) and [interactive report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/adapter.html#quality). The [LoRA paper](https://openreview.net/forum?id=nZeVKeeFYf9) motivates a small additive update. The reference here trains the same Q/V slices without a rank constraint. A broader reference updates the transformer body. The token table stays frozen throughout.

### What the scores mean

Each bank has 32 operand groups, four comparison thresholds per group and two complementary questions per threshold. The model chooses between the same two output rows in every case. Getting all eight right contributes one group. A constant guess gives half the individual answers and zero pairs. No answer is inferred from its complement.

We use three batch orders, the same 900 updates and 32 eight-token questions per update. Each fit sees 28,800 draws with replacement from 1,696 training rows. Whole unordered pairs stay within one split. Validation has 256 questions. The original and larger-addend test banks have 256 questions each. The rank-four factors start from one saved Gaussian draw and a zero matrix. The two trainers start from identical bytes.

Report every final run. The validation choice is sealed before test scoring. Uncertainty is over operand groups conditional on the trained models. Each of 2,000 paired resamples retains all repeated observations of a group. Use the 576 windows from the optimizer studies for language retention, with 48 per source and 18,432 targets per pass. The previous optimization runs and the historical GPT-2 arithmetic parent answer different questions. Compare the fixed inputs while keeping their objectives and initialization explicit.

### How to reproduce it

With only the public results, check all training losses, binary margins, full-language observations, shared evaluation aliases, clocks and aggregate comparisons.

~~~sh
python -S -m gpt.adapter_audit
~~~

For a fresh fit use the recorded source revision, local arithmetic-002 and projection-001 inputs and the exact two parent files. Set EFFICIENCY_TOOL to the matched-task evaluator. Run in a new checkout or give the study a fresh output path and pass that same path to the exporter and private audit.

~~~sh
source rust/env.sh
cargo build --locked --manifest-path rust/Cargo.toml --bin transformer-forge
export OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
for phase in prepare preflight train evaluate
do
  python -m gpt.adapter_study --mode "$phase" || exit 1
done
python -m gpt.adapter_report --output runs/adapter-review --tool "$EFFICIENCY_TOOL"
python -m gpt.adapter_audit --site runs/adapter-review --raw runs/adapter-001 --tool "$EFFICIENCY_TOOL"
~~~

The training logs include ten validation passes, including the original model. The worker sums include validation, file writes, startup and time spent waiting for CPU. Validation, first-token and optimizer clocks are nested measurements. Do not add them to the worker totals. The [timing table](docs/studies/adapter-001/timing.csv) retains Python and Rust results. [Evaluation aliases](docs/studies/adapter-001/references.csv) identify measurements shared by identical files.

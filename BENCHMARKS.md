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

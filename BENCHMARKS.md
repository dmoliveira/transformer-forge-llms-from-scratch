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

The public data includes generated token IDs, scalar measurements and hashes of the source and test files. It excludes input token sequences. Each run has a complete model configuration. Shared settings and data provenance appear in the report JSON.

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

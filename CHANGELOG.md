# Release notes

## Unreleased · Rank-four adapters

- [Practice eight linked questions](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/adapter.html#practice) and compare the frozen, dense Q/V, LoRA and transformer-body results. No method solved all eight questions for any held-out operand group in either model family.
- Compared with the frozen parents, LoRA changed held-out language loss by +0.00274 on GPT-1 and +0.00575 on GPT-2. Lower is better. [Inspect the changes by source.](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/adapter.html#retention)
- Python and Rust produced matching final weights in 18/18 pairs and identical losses through every step in 18/18. All 36 saved updates reconstructed their merged models exactly. Merging changed no binary decisions. The largest change in a logit was 1e-05, with 0 changes in the full-vocabulary top choice on the verification batches.
- The 36 fits used 900 updates each. The 156 workers took 20m 7s of combined wall time and 10m 24s of process CPU time. Peak sampled memory reached 303.9 MiB. Worker totals exclude setup of the study, verification pilots and offline analysis. [Review every run, the validation rule and timing percentiles.](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/adapter.html#records)
- [Edward Hu explains how LoRA works](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/references.html#watch-adapter). At 3:14, use a 64 × 4 matrix and a 4 × 64 matrix to work out the parameter savings.

## Unreleased · Rank-eight models in the playground

- Open a validation-selected file. [GPT-1 Python](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=adam-projected-python) · [GPT-1 Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=adam-projected-rust) · [GPT-2 Python](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rotary-adam-projected-python) · [GPT-2 Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rotary-adam-projected-rust).
- Both training files in each pair share a checksum. The [playground](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html) lists 39 distinct checkpoints from 43 published files. The rank-eight projection saved optimizer state during training. Each published model still has its full vocabulary table.

## Unreleased · Long-context overlap explorer

- [Inspect 30,534 legal starts](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/context-screen.html) and each of the 263 disjoint candidates across nine files. The logic file yielded no eligible windows.
- Replay Python and Rust on identical splits. Both algorithms agreed across all 80 measured workers and eight warmups. Median worker CPU went from 646.5 to 101.7 ms in Python and from 141.0 to 14.7 ms in Rust on a busy machine. The [report](docs/studies/context-screen-001/report.json) includes ranges, p50, p95, p99, peak memory and matched comparisons.

## Unreleased · Four Adam files, two distinct checkpoints

- Stream the validation selections or download the paired configuration and weights. [GPT-1 Python](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=adam-factored-python) · [GPT-1 Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=adam-factored-rust) · [GPT-2 Python](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rotary-adam-factored-python) · [GPT-2 Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=gpt2-rotary-adam-factored-rust).
- Select the training file separately from the inference engine. Share links, commands and training records follow that choice. A renamed local copy identifies matching contents only. The [playground](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html) now offers 37 distinct checkpoints across 39 published training files.

## Unreleased · Checkpoint search and generation timing

- Browse the [playground](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html) by model family, trainer, experiment or seed. The full checkpoint identity stays visible on narrow screens.
- Separate setup from decoding and inspect the latency of each generated token. Download JSON with counts, settings, file digests, elapsed times and p50, p95 and p99. Text, prompt tokens and local filenames stay out of the export.

## Unreleased · Auditing the larger collection

- Compare [900,000,000 packed training IDs](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/data.html#next-steps) with 166,500,000 in the earlier scan. Inspect cumulative counts by source and download the chart data.
- Reproduce [the integrity checks](datasets/README.md#expansion-integrity) for 96 pinned source files and 117 packed splits. The audit found one empty reasoning file. Replaying the pinned input matched the original SHA-256 before restoration.
- Keep the original 226M-token training library separate. These inventory checks establish file integrity only. License review, cross-source deduplication and benchmark leakage checks remain open.

## Unreleased · Twelve more downloadable models

- Access six [GPT‑1 Mini files](https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/tree/ef31af1e89ae66a796bd90f97b714e2dbb2b4558) and six [GPT‑2 Mini files](https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/tree/147a2c9fa9eeb35cbbfe9260b654e26937d239ae) from the adaptive curriculum, BPE-dropout and importance resampling studies. The cards pair each set of weights with the exact network configuration and the selection evidence.
- Run the same files in the [browser](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html?model=dsir-python), Python or Rust. Both revisions and all added file hashes were verified after download. Preserve each trainer’s measurements when two checkpoints have identical weights.

## Unreleased · Factoring Adam’s second moment

- Measure **10,200,200 fewer optimizer bytes** per model across 1,152 matched updates. Compare [optimizer storage and process RSS](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/moment.html#memory).
- Factored Adam changed mean validation loss by +0.00043 on GPT-1 and -0.00085 on GPT-2. Test changes were +0.00023 and +0.00013 nats per token. [Inspect source-level changes](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/moment.html#learning).
- Verify [Python and Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/moment.html#compare) on matched inputs. 12/12 matched pairs ended with identical parameters. All update losses agreed exactly in 12/12 pairs. The browser recognizes either trainer’s validation-selected file by checksum and links identical weights to both runs.

## Unreleased · Projecting the tied token gradient

- Measure **18,132,096 fewer optimizer bytes** per model across 1,152 matched updates. Compare [optimizer storage and process RSS](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/projection.html#memory).
- Rank-eight projection changed mean validation loss by +0.01040 on GPT-1 and +0.01790 on GPT-2. Test changes were +0.01029 and +0.01752 nats per token. [Inspect source-level changes](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/projection.html#learning).
- Verify [Python and Rust](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/projection.html#compare) on matched inputs. 12/12 matched pairs ended with identical parameters. All update losses agreed exactly in 12/12 pairs. The browser recognizes either trainer’s validation-selected file by checksum and links identical weights to both runs.

## Unreleased · Selection across twelve sources

- Compare [uniform sampling, DSIR and softened weights](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/dsir.html#quality) at fixed source quotas. DSIR changed average test loss by +0.0475 nats/token for GPT-1 Mini and +0.0502 for GPT-2 Mini. Both increases persisted across four data draws.
- Inspect **9,216 updates** in 48 runs, validation choices made before testing, first-draw probabilities and [per-source loss changes](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/dsir.html#runs). Both engines matched every greedy continuation on identical weights. Retain historical comparisons separately from the matched controls.
- Recompute the [numeric evidence](BENCHMARKS.md#twelve-source-importance-resampling) from the saved traces. The [experiment log](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/lessons.html#note-dsir-similarity) records the data shortfall, held-out overlap, measured regressions, machine load and runtime setup failure.

## Unreleased · Confidence, label bias and browser imports

- Explore [temperature scaling](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/calibration.html) on 512 questions. Confidence improved on this sample while every answer stayed at “no.”
- [Flip label meanings](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/contextual.html#orders) and inspect the confusion matrix for 384 new claims. The adapted classifiers lost 192 previously correct answers and gained 192. See why an [earlier reference bank](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/contextual.html#bank) still leaves the effect uncertain.
- Recompute scores and timing summaries from [reviewed measurements](BENCHMARKS.md#frozen-confidence-calibration). Separate cold reference acquisition, cached corrections and model inference. All runs retain their original measurements.
- Open a recognized [local checkpoint](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html#local-files) in the browser, verify its digest and stream a completion. Use the local server to compare Python and Rust on the same weights.

## Unreleased · Seeded BPE-dropout pilot

- [Compare equal-target and equal-text BPE runs](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/bpe.html) across Python and Rust. At equal targets, total language loss rose while rare-word target loss fell for both families on the two-source sample.
- Preserve the 222 versus 271–272 update cost, source-byte exposure, training and inference timings, item-level changes, and a separate 118-window sensitivity view after finding historical holdout overlap. Both trainers and inference runtimes matched generated output sequences.
- Record the [loss/rare-word tradeoff](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/lessons.html#note-bpe-loss-tradeoff) and the [historical overlap](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/lessons.html#note-bpe-historical-overlap). The seeded tokenizer is implemented in Python and its fixed plans are shared with Rust.

## Unreleased · Automatic curriculum pilot

- [Compare the adaptive, fixed and shuffled schedules](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/curriculum.html) across two model families, two data-order seeds, and Python and Rust. All four adaptive schedules stalled before introducing hard arithmetic examples.
- All tested checkpoints scored 0/64 on a newly sampled operand-range bank. Record the language-loss regression versus the previous replay experiment, item-level changes, stage-level timings and sampled memory; optimizer restarts and sampling also changed in the historical comparison.
- Preserve the declared rule, failures and the next check in the [experiment log](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/lessons.html#note-curriculum-stall). The threshold pilot is inspired by automatic curricula; it is not a reproduction of the cited bandit method.

## Unreleased · Language rehearsal

- [Compare arithmetic-only, 50/50 and language-only adaptation](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/rehearsal.html) across two model families, two data-order seeds, and Python and Rust. The report includes source heatmaps, answer changes, training curves and target exposure.
- Record the lower sampled language-loss regression alongside zero fresh arithmetic answers, a TinyStories regression, and the validation overlap found before checkpoint selection. Mark the replay pilot and existing answer-token adaptation in the [research catalog](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/techniques.html#catalog).

## Unreleased · Arithmetic practice

- [Compare arithmetic practice](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/practice.html) with the same parent weights, 800 updates, held-out pairs and twelve-source language check in Python and Rust. Download the training trace, answer results, latency and memory records.
- Preserve the limited accuracy gain, post-hoc constant baseline and language loss regression in [lessons and failures](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/lessons.html#note-practice-forgetting). Correct both trainers’ progress display to count supervised targets.

## Unreleased · Worked-example pilots

- [Compare three prompting conditions](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/prompting.html) on 64 arithmetic questions, with Python and Rust, two model families and both 32- and 256-position checkpoints.
- Preserve the collapsed outputs, zero correct answers and 32-position generation limit in the [lessons log](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/lessons.html). The trained checkpoints and output budgets differ across the two studies.
- Publish complete settings, source and weight hashes, per-batch latencies, memory, answer outcomes, CSV and independent audit results. Raw prompts and completions stay in the local run folders.

## Unreleased · Test speed and numerical agreement

- [Compare 96 fresh workers](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/scoring.html) across two models, Python and Rust, two test sizes, three settings and four trials. The two test sizes took 1h 1m 59s in total. Each run records its setup, batch latencies, process CPU time, peak RSS and output digests.
- Keep the [short GPT-2 slowdown](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/lessons.html#note-short-worker) and the [long wait in batch 58](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/lessons.html#note-latency-tails). In the full test both implementations kept every ordered top-five list. [Inspect changes in loss at individual positions](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/scoring.html?study=scoring-002#precision).
- Apply paired full-worker ratios to the [time calculator](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/speed.html?model=gpt2&stage=test-short-metal#budget), including cases that add minutes. Download the [short](docs/studies/scoring-001/runs.csv) and [full](docs/studies/scoring-002/runs.csv) worker tables.
- Filter [lessons and failures](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/lessons.html) and export matching entries as CSV with links or JSON with evidence checksums. The [offline edition](datasets/README.md#keep-a-whole-task-in-view) adds deterministic ZIPs, checksums and resumable copies.

## Unreleased · Experiment planner

- Choose among [20 controlled experiments](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/strategies.html) across five goals. Try the interactive calculations and export one proposal or four related plans as JSON. The plans include implementation comparisons, metrics and failure checks.
- Added [20 method papers and five further studies](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/references.html#study-sources) with conference records and full-text links. The library now has 152 sources.
- The [atlas](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/techniques.html#catalog) now lists 100 planned experiments and 43 existing techniques. Balanced sampling moved into the measured group using the archived three-seed comparison. The 20 added proposals remain untested here.

## Unreleased · Lessons and failures

- [Compare three ways to sample 14 streams](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/sampling.html). The 36 runs totaled 2,016 updates and 1h 21m 12s of worker time. Moving 39 starts raised complete task coverage from 45/84 to 84/84. With the same source allocation, mean test loss fell by 0.0064 nats on GPT-1 and rose by 0.0084 on GPT-2. Both runtimes agreed on the direction at every seed.
- Reproduce the [36-row download](docs/studies/sampling.csv) from 66,168 numeric observations. Verify both answer reversals from the ordering logs. Replay the private plans and evaluation inputs from the offline library.
- [Search the experiment log](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/lessons.html) by outcome, topic and study. Inspect the evidence, response and next check in the matching report. Export CSV and JSON with references to pinned report hashes.
- Inspect GPT-2’s [two reversals of all 256 decisions](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/sampling.html?family=gpt2&seed=137#ordering) despite identical accuracy. Preserve numerical failures, regressions on earlier subjects, the interrupted short-sequence pilot and confirmed fixes.
- [Estimate time saved](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/speed.html#budget) when only part of a training or generation job gets faster. The data preparation comparison matched all 48 plan hashes.
- Add Stanford’s [data sources lecture](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/references.html#watch-sources) to bring the collection to 16 videos. Check the linked teaching library with the Python standard library.

## Unreleased · Research and evidence review

- Trace [rotary embeddings](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/techniques.html#position-check) through two controlled comparisons. The GPT-1 continuation and GPT-2 run from scratch moved in opposite directions.
- Follow line-level code links for 43 existing entries. Inspect the underlying JSON for 27 measured entries and the failure checks for 80 proposed experiments.
- Filter [127 sources](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/references.html#bibliography) by author, year, document type or use. Export BibTeX and CSV. Each study links its interpretation notes to papers, guides and implementation details.
- Clarify the 100% to 0% reversal for the renamed ordering variant and distinguish scoring opposite questions jointly from answering each independently. All measurements use existing runs.

## Unreleased · Visual workshop and source library

- Follow [one prediction](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/workshop.html) through six scenes with English captions, a transcript and a downloadable MP4. Change the mask, token probabilities and cache boundary, then compare measured results.
- Pair [15 video lessons](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/references.html#watch) with practical questions. Search 122 papers, reports and guides by full title or associated technique. Follow references back to data and tests.
- Add three entries on overlap screening, source weighting and shared initialization. The workshop and both atlases now show the screened mixture scores first and offer the original evaluation alongside them.
- Clarify setup and forward checks for Python and Rust. Add study prompts to the experiment pages and distinguish related literature from measured work.

## Unreleased · Test overlap and reproducible results

- Inspect all 1,536 original rows in the [test audit](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/holdouts.html). The screen retains 1,421 windows. Four to twelve sources lowered loss by 0.677 for GPT-1 and 0.642 for GPT-2, with a regression on the original four sources.
- Publish 30,720 individual loss records across 20 evaluations, paired intervals, CPU latency and sampled RSS. Anyone can verify these scores with `python -m gpt.review_holdouts` using standard Python.
- Match initial weights for the 56-step lesson. Allow short test sequences on longer-context models in both Python and Rust. Preserve the existing 15 public weight files.

## Unreleased · Research atlas

- Link 40 existing techniques to code and evidence. Organize 80 experiments into 26 [prioritized implementation issues](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/techniques.html#queue) with papers and completion tests.
- Compare Python and Rust test loss with each previous iteration, explore three architecture diagrams and estimate parameter allocation in [the technique guide](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/techniques.html).
- Explore 226,308,279 available training tokens, separate proof traces, the 10B expansion plan and ten upstream suggestions in [the data atlas](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/corpora.html). The dated packing scan counted 166,500,000 training IDs. It checked manifest pins and file lengths without rehashing corpus contents.

## Unreleased · Twelve-source models and compute studies

- Train GPT-2 Mini on the four GPT-1 continuation recipes in Python and Rust. Validation selects 12 sources in both families. Test loss improves on math and science, with a regression on the original data and no clear reasoning gain.
- Release four 12-source checkpoints and both training reports. Connect [15 streaming choices](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/playground.html) to checksum-verified Hub downloads. Show first-token time, throughput, token counts and total time. Add an optional KV cache with a safe rebuild at the context boundary.
- Add [matched decoding](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/speed.html), [device training](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/devices.html) and [active vocabulary](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/decisions.html#active-cost) experiments. Compare throughput and cost alongside output and parameter equality.
- Add [arithmetic](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/arithmetic.html), [deduction](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/rules.html) and [proof steps](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/proofs.html) labs. Preserve the original Python/Rust differences and the repeat with aligned Adam operations.
- Add 14-stream balanced sampling, a portable 56-update training lesson and a private offline guide. The derived steps reuse RuleTaker training data.

## Unreleased · Data and reasoning

- Compare four GPT-1 training mixtures across Python and Rust. Paired-005 covers 12 test sources and 1,024 separate decisions. It adds per-source exposure counts, a loss heatmap, paired uncertainty intervals and hashed generation records.
- Add 121,548 checked deductions as optional training material. The builder reads only the theory column and keeps test theories out of the traces.

- Add an eight-source extension and a separate RuleTaker supplement. The inventories record 214,308,279 training IDs and explain split boundaries and filtering.
- Link all 13 training streams from one local directory. Verify 226,308,279 available training tokens and reserve the benchmark test records. Build Python and Rust commands from the source picker.
- Publish 18 matched binary fine-tuning runs and 18 frozen timing trials with decision margins, memory, latency percentiles and three seeds. The closed-choice speed study preserved every prediction.
- Show a failure case in which renamed ordering accuracy drops from 100% to 0% after reversing the premises. Keep task learning and language prediction scores separate.

## Unreleased

- Added GPT-2 Mini and a fresh GPT-1 control in both languages. The 12-run study sampled a 12M-token pool. Rotary positions scored 7.185 test loss, the best result in this study.
- Added browser and native inference for the four GPT-2 control and rotary checkpoints. The ordering curriculum solved three of 128 reversed pairs.

- Published all eight GPT-1 variant runs. The control had the best validation loss. No stage solved both directions of any ordering pair.

- Released mixed-python and mixed-rust on Hugging Face. Four-source test loss fell from 7.889 to 5.841. TinyStories loss rose to 2.527.

- Added independent controls for rotary query/key positions, shared decoder passes and a synthetic two-hop ordering curriculum. The reports show both individual decisions and correct answer pairs.
- Added matched parent evaluation, variant training recipes, and an export command that checks weights against the benchmark digest.

- Added illustrated banners, the Mini architecture diagram, per-checkpoint playground links and verified Hugging Face loading via `hf:stories-10k`.
- Added a bounded four-source training recipe and paired learning-rate experiment.

- Published five 2.69M-parameter checkpoints with checksums, model card and a browser playground. Added streaming local Python and Rust inference with live token and time measurements.
- Added measured wall time per phase and run, iteration counts, a new logo and clearer training and dataset colors. The four paired runs totaled 23m 40s of worker time.

- Added individual Python and Rust benchmark pages with a shared comparison view, animated charts and reduced-motion support.
- Added a Rust command for standalone HTML reports with embedded experiment data and charts.

## v0.3.0 — Paired benchmarks

- Added matched Python and Rust experiments on TinyStories and English Wikipedia, with a document-level test split and full run configurations.
- Recorded optimizer-step loss, held-out quality, throughput, latency percentiles and phase memory. Added a D3 report with dataset breakdowns, previous-iteration deltas and historical validation curves.
- Published the educational site on GitHub Pages and linked three video lessons in the reference guide.

## v0.2.0 — GPT-1 in Python and Rust

- Added a 116,534,784-parameter GPT-1 decoder and two smaller training configurations.
- Implemented the training loop, causal attention and token sampling in both languages using LibTorch.
- Added shared SafeTensors checkpoints, fixed validation windows and an inference comparison tool.
- Added revision-pinned datasets, SHA-256 verification, GPT-1 BPE tokenization and memory-mapped token shards.
- Added a GitHub Pages site with a causal-mask exercise, training and dataset guides, and research references.
- Preserved the first byte-level lesson and its original commands.

### Validation

The Python suite passed eight tests. The full GPT-1 configuration produced finite gradients in Python and completed one optimizer step in Rust. Python and Rust matched all 323,824 logits in an eight-position CPU comparison on the full checkpoint.

The smaller configuration completed 10,000 training updates on TinyStories. Validation loss fell from 10.623 to 3.557 on 32 fixed windows. The full-size run is an implementation check. The release includes training code and a dataset catalog. Weights and corpora stay local.

## v0.1.0 — First byte-level lesson

The initial commit introduced a small decoder, a synthetic training corpus, a worked example of masking and a checkpoint-based text generator.

# Transformer Forge experiment policy

Read [BENCHMARKS.md](BENCHMARKS.md) before changing the model, training loop or benchmark protocol. Work from the repository root.

- Run Python and Rust on the same model, initialization, datasets, splits, seed, update budget, hardware and evaluation inputs. Compare each backend against its previous iteration. Include both comparisons in the report.
- Change one factor at a time. Record any mismatches and avoid speed or quality claims from unmatched runs. Repeat timing trials on an idle machine before ranking implementations.
- Preserve previous experiments. Use a new run ID and keep the full model settings, effective runtime settings, provenance, raw observations, summary and plots. Report missing measurements as unavailable.
- Keep test documents out of training and model selection. Use validation for tuning. Report test results by dataset and in aggregate.
- Run the checks in BENCHMARKS.md. Inspect the charts at mobile and desktop widths and verify the published JSON and report after deployment.
- Publish only reviewed metrics, configuration and documentation. Keep raw corpora, prompt inputs, checkpoints, local paths, tokens and credentials out of Git. Review local inference logs before export. Publish counts and output hashes in new studies. Keep input IDs, raw completions and absolute paths local.
- Update the README and release notes with concise, measured highlights. Link useful primary papers and verified video lessons in the reading guide.

## Data and reasoning work

- Treat the core, extension and deduction manifests as distinct snapshots. The combined directory links training data and validation subsets. Check the mounted library before starting. Never replace a missing dataset with synthetic text without recording it.
- Distinguish available corpus size, training pool size, actual sampled targets and test targets. For short contexts report how much evidence fits. Never use test outcomes for model selection.
- Report language loss, closed-choice accuracy and exact group success separately. Document any use of templates, rule engines, paired answers, extra calls, caching or numeric features. Verify full-vocabulary output equality for decoding speed claims.
- Preserve negatives and failures. Use process CPU time alongside wall time where available, report repetitions and keep shortcuts for constrained tasks out of free-text generation.

## Reproducing and publishing follow-up work

- For training speed, change only one factor per comparison. Keep the effective batch, windows, initial checkpoint, weight precision, dropout and optimizer schedule fixed. When changing devices, use a shared batch plan and synchronize device work. Separate warmup and report trial ranges. Mark process RSS, wall time and process CPU time distinctly.
- When two implementations disagree, keep the initial evidence. Compare the actual weights, logits, decisions and per-update losses. For the arithmetic study, reproduce both optimizer settings before interpreting alignment. Distinguish numerical agreement from improved learning.
- Use the held-out validation split to select language checkpoints. Never count the derived proof steps as a new independent source. Include negative transfer, template counts, missed tasks and any extra model calls alongside headline gains.
- Update the native checksum list and immutable Hub revisions together. Regenerate the browser registry with `python -m gpt.checkpoints --write`. Check fresh downloads and streaming locally and on Pages. Upload only the selected language weights, matching configs, model cards, checksum lists and reviewed report summaries to the public model repositories. Keep classification experiment weights local.
- For matched training from scratch, generate one initial checkpoint per architecture and seed with `python -m gpt.initial_weights`. Verify its digest and the shared validation plan before comparing backends. A common seed alone does not guarantee identical parameters.
- Check exact held-out sequences against training and validation material, including overlapping starts. Keep the rule independent of model scores and publish row positions and checksums only. Separate available data from actual training draws. Disclose how the model was selected. Preserve the original metrics and report both equal-source and pooled scores when row counts change.
- For the screened results, run `python -m gpt.review_holdouts` against the public logs. Recheck the row screen if any input changes. Shorter test windows are valid within the configured context in both backends.
- For sampling studies, keep the 14-stream validation and 12-stream test populations distinct. Count complete records within the actual training windows. Reuse each control once in totals. Run `python -S -m gpt.review_samples --csv docs/studies/sampling.csv` to compare the CSV, raw logs, adjacent policies and both runtimes. Include individual ordering decisions, both-correct pairs and model calls. Keep offline training plans private.
- For frozen evaluation, keep one checkpoint per family for both runtimes and verify the selected window IDs locally. Report warmup, timed batches, full worker time, process CPU time and sampled peak RSS. Compare target-level losses and rank digests as well as the window means. Recompute short and full traces with `python -S -m gpt.scoring_report --study scoring-001` and `--study scoring-002`. Preserve slower trials. Check timing ratios by paired trial number, including regressions from startup or other overhead.

## Lessons and failures

- Every published experiment needs a reviewed entry in [the experiment log](docs/studies/lessons.json) and the corresponding report. Record the observed change or failure, the response and a specific next check. Preserve regressions, negative transfer, interrupted attempts and the original measurements. A proposed fix stays open until the matched rerun demonstrates what changed.
- Link the relevant studies. Separate performance limits, data problems and implementation failures. Count correct items lost and gained when accuracy is unchanged. Record both runtimes and adjacent iterations, or explain which comparison is unavailable.
- Run `python -S -m gpt.lessons --write`, `rust/target/debug/benchmark-report --pages`, then `python -S -m gpt.lessons`. Read [the publication checklist](BENCHMARKS.md#publishing-lessons-and-failures) before changing evidence. Check the published notes in the combined, Python, Rust and offline views.

## Selection and browser imports

- For a document-selection comparison, keep the source in every training slot matched across strategies. Publish the number of eligible, fitted, drawn and distinct documents. Preserve shortfalls and distinguish first-draw concentration from final coverage. Compare text similarity and held-out model quality separately.
- Recheck the reviewed DSIR records with `python3 -S -m gpt.dsir_audit`. A full replay also checks local logit files and the timing of validation selection. Keep diagnostic calls outside the primary measurements.
- Keep unreleased validation selections in the import-only registry. Pin their weight and configuration digests to reviewed studies. Verify the browser rejects altered files and works offline with a local tokenizer. Move a model into the download list only after checking its immutable Hub revision, files and native checksums.

## Confidence and closed-choice work

- Reserve whole theories, including reordered facts and previously visible short prompts, before fitting. Freeze all transformations and prompt choices before test scoring. Report truncated inputs and name the upstream partition. Keep any ranking that uses both claims separate from single-question accuracy.
- Recompute the released evidence with `python3 -S -m gpt.calibration_audit`. Report a constant probability reference, accuracy, paired outcomes, calibration error, bin counts and proper probability scores. A lower log loss alone does not establish better reasoning.
- Charge for neutral inputs even if their outputs are shared. State how often they are recomputed. Separate the model, the probability transformation and end-to-end worker clocks. Preserve the physical token order and test the meaning of each label when mappings change.
- Verify the ordinary and flipped mappings with `python3 -S -m gpt.contextual_audit`. The separate real-question analysis at `python3 -S -m gpt.prior_report` can be recomputed directly from released margins. Test inputs must never enter a reference estimate. A cached estimate still has an acquisition cost.

## Optimizer experiments

- Give both trainers the exact same saved batches and parent bytes. Change one optimizer component per comparison. Keep an ordinary dense control on the current device and budget. Track active first and second moments, any persistent basis, gradient temporaries and sampled process RSS separately.
- Require a first-update comparison before longer runs. Retain every attempted configuration. Report both training and validation losses by source and stage. Use the final validation draw across trainers for selection and report all test scores. Technical copies of a model do not add independent seeds.
- Verify the released state counts and matched losses with `python -S -m gpt.moment_audit`. If two trainer files are identical, preserve both measurements. Register one unique file by digest with both trainer aliases. Test the report links for both and check both native engines and offline generation.
- For the rank-eight pilot, check both the shared and native bases, explain SVD output storage and separate refresh steps from ordinary steps. Keep optimizer, decomposition and whole-step clocks nested. Verify the historical controls with **python -S -m gpt.moment_audit --site docs/studies/projection-001** and the saved probe with the private replay command in BENCHMARKS.md.

## Supervised adaptation

- Compare rank-constrained updates with full updates to the same query and value slices. Keep the frozen parent and the broader transformer-body reference separate. Replay the exact saved batch orders and adapter factors.
- Check the unchanged key rows and frozen tensors, the first update, patch restoration, pre-merge and post-merge logits and both kinds of decisions. Report unrestricted word predictions independently of the two selected output rows.
- Give individual accuracy, complementary pairs, all-eight group success and per-source language retention. Keep every question in an operand group together when resampling. The earlier direct arithmetic comparison uses a different parent.
- Recheck the released observations with **python -S -m gpt.adapter_audit**. Report both trainer timings and both inference engines even when two checkpoint files coincide. Keep these supervised patches and merged models local.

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

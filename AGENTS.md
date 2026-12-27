# Transformer Forge experiment policy

Read [BENCHMARKS.md](BENCHMARKS.md) before changing the model, training loop or benchmark protocol. Work from the repository root.

- Run Python and Rust on the same model, initialization, datasets, splits, seed, update budget, hardware and evaluation inputs. Compare each backend against its previous iteration. Include both comparisons in the report.
- Change one factor at a time. Record any mismatches and avoid speed or quality claims from unmatched runs. Repeat timing trials on an idle machine before ranking implementations.
- Preserve previous experiments. Use a new run ID and keep the full model settings, effective runtime settings, provenance, raw observations, summary and plots. Report missing measurements as unavailable.
- Keep test documents out of training and model selection. Use validation for tuning. Report test results by dataset and in aggregate.
- Run the checks in BENCHMARKS.md. Inspect the charts at mobile and desktop widths and verify the published JSON and report after deployment.
- Publish only reviewed metrics, configuration and documentation. Keep raw corpora, prompt inputs, checkpoints, local paths, tokens and credentials out of Git. Inference logs contain generated token IDs and require review before publication.
- Update the README and release notes with concise, measured highlights. Link useful primary papers and verified video lessons in the reading guide.

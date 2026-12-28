# Can a better probability leave the answer unchanged?

## Frozen design for technique 83

Use [temperature scaling](https://proceedings.mlr.press/v70/guo17a.html) on the [RuleTaker classifiers](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/rules.html). The primary comparison is mean binary negative log likelihood (NLL) after scaling minus NLL at temperature one, on unseen theories with the complete 256-token context. Keep both trained models and both engines. Report individual deltas and their mean across implementations. These are matched implementations of a single adaptation seed. Do not call them independent replications.

**Question.** Can a single fitted scale make a frozen model’s confidence more reliable? There are no optimizer updates to the model and no free-text sampling. Retain the original 600-update GPT-2 Mini classifiers from rules-001, including both trainers at 32, 128 and 256 positions. The unchanged parent at each width supplies a reference. GPT-1 has no matching adapted checkpoint in rules-001. Avoid adding a different training recipe to this comparison.

## Inputs fixed before fitting

- Use the original RuleTaker packing, tokenizer, weights and fixed yes/no order. These splits are partitions of the upstream training file. Select one positive and one negative claim per theory. The two questions are scored independently and need not be logical opposites.
- Reconstruct the 8,192 training, 128 validation and 256 test theories of rules-001, including the active-row vocabulary. Exclude them from both fresh groups. Lowercased facts with the same distinct sentences in any order count as the same theory. Reject pairs whose 32-token visible suffix matches any old or newly retained question, including collisions within the pair.
- From the unused validation partition choose 192 theories for calibration, seed 8301. From the unused test partition choose 256 for the final test, seed 8302. The data-only preflight left 711 and 658 eligible theories, respectively. Lock the position digests in the configuration. Keep labels outside the model input. Use the same rows for every comparison.
- Only 6 of the 512 test prompts fit in 32 positions, 354 fit in 128 and all fit in 256. Report the two shorter lengths as secondary diagnostics. Quantify complete vs truncated inputs and mention small subsets. Exact screening leaves template and near-duplicate risks.

## Locked fitting and evaluation

For each of the nine frozen checkpoints, compute the signed margin `m` as the yes score minus the no score, preserving the source FP32 value across differing JSON print precision. Classify by `m ≥ 0`, keeping yes on a tie even if a probability rounds to one half. Under inverse temperature `b = 1/T`, the probability of yes is the sigmoid of `b × m`. Fit only on that checkpoint’s Python inference calibration margins. Repeat the fit independently in Rust with the same input file. Require agreement to relative and absolute tolerance 1e−12 before locking the Python scalar for both inference engines. Preserve both fits.

Minimize binary log loss by bisection on its derivative in `b`, bounded to [0.01, 100]. Use 64 iterations for an interior optimum, the minimizing endpoint when the derivative has a constant sign, or the identity for an all-zero margin vector. Verify zero, extreme, contradictory and tied inputs. Save all nine scalars and their checksum before scoring any final test question. No test example selects a scalar, context or checkpoint.

For each test margin, compare temperature one with its locked value. Reuse the exact same margins for both. Compute the probabilities and per-question losses in both Python and Rust. Report binary Brier score as the mean squared error of the probability of yes. Bin top-answer confidence into ten fixed equal-width intervals from 50% to 100%, including the right endpoint only in the last bin. Give every bin’s count, accuracy and mean confidence. Report the weighted mean absolute bin gap (ECE), top-label accuracy, exact both-correct pairs, ties, directional gains and losses. Count every changed answer, including ties. A nonzero change calls for investigation.

Compute descriptive 95% paired percentile intervals for test NLL and Brier deltas over 2,000 bootstrap draws, resampling whole test theories and keeping the fitted scalar fixed. Use shared indices across runs. These intervals describe variation in the test sample conditional on training and fitting. They exclude uncertainty from model training, calibration data and choice of task. Use per-checkpoint results to examine transfer to incomplete questions and the unchanged parent. Compare with the previous unscaled results using identical fresh inputs as the control.

## Compute and release

Use one CPU thread and batches of eight with three model warm-up batches. Alternate engine order. Record process wall time, child CPU, sampled peak RSS, p50/p95/p99 batch times and throughput. For the separate probability transform measure five warm-ups and 101 timed full-vector applications. No transform includes a new model call. Keep these clocks distinct from ingestion, model inference and fitting. Never infer a hardware ranking from shared-host measurements.

Save configuration, source hashes, training history references, summaries, per-item scalar scores and labels, timing traces, and matched comparisons. Do not publish source text, input IDs, private paths or classification checkpoints. A probability change alone cannot improve accuracy or demonstrate better reasoning. The fitted temperature here has no connection to generation temperature in the playground.

# Follow-up to technique 84 · do real questions give a better reference?

**Status.** Exploratory extension designed after contextual-001 started, when the no-example workers had already run. No model calls or training are repeated. Keep this comparison and its timing separate from the predeclared two-example outcome. Do not use it to pick a checkpoint, order, calibration size or test subset.

## Change the reference population

In [batch calibration](https://arxiv.org/abs/2309.17249), Zhou and colleagues estimate a class preference using unlabeled examples (section 4, equations 1–2). Adapt that idea to a **separate reference bank**. Never estimate a correction from final test inputs. Keep the probability pooling and log-odds correction from [the previous protocol](CONTEXTUAL_PLAN.md). For the binary output, subtract the log odds of the arithmetic mean of the predicted yes probabilities. This explicitly defines the estimator since averaging log probabilities gives a different result.

Use only the no-example, ordinary-label, 256-position condition. The adapted GPT-2 Mini and its unadapted parent have the same question template in both studies. Reuse the 384 earlier calibration margins for each checkpoint and engine, excluding all test rows. Strip the labels before computing the mean. The reference bank is balanced by construction, so this setup assumes some knowledge of class prevalence. Check population sizes 4, 16, 64 and 384 by taking complete pairs in their existing order. Keep all sizes. The full bank is the target comparison.

Save a hash of the estimates from this first stage before the follow-up can load the 384 new claims. For each checkpoint and engine replay four reference sizes and the three-placeholder correction on identical no-example scores. Validate an independent Rust implementation against Python in FP64. Count all changes in correct answers. Compare with the unchanged scores and the frozen temperature from study 83. Use both trainers and both inference engines as matched implementations. Show the unadapted parent separately.

## What can improve?

The focus is mean independent-question accuracy at 384 reference items minus accuracy with the three neutral inputs. Compare both-claims-correct counts, true and false recalls, predicted label rates, Brier score and log loss in parallel. Resample whole test theories 2,000 times with the reference bank held fixed. This describes sampling variation conditional on the earlier predictions. It cannot validate a general reasoning gain. A real question bank costs more than three blank inputs and also changes the number of examples used to estimate the preference. The sample-size comparisons are descriptive.

## Account for compute

The saved predictions make this a replay. Report the cost of creating them separately. At full size, each new model would need 384 reference predictions in 48 batches of eight. The three-placeholder approach uses one batch of three. Apply a cached correction to each question once. Benchmark the Python and Rust scalar operations with five warm-ups and 101 repetitions on the same arrays. Measure wall time, child CPU and peak RSS as distinct quantities. Count the difference in setup calls even if performance stays level or improves. Keep the source reports, transformation trace and earlier failures.

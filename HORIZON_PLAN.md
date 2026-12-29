# When will training stop?

## Technique 88 · Schedule-free AdamW

The learning-rate schedule in the previous optimizer experiments used a known stopping time. We now compare a cosine AdamW control with a schedule-free AdamW variant on the same fixed windows. The question is whether we can stop at one of three budgets without changing the earlier updates.

Read [Defazio et al., Algorithm 1 and §§4.3–4.4](https://arxiv.org/abs/2405.15682), [the authors’ implementation](https://github.com/facebookresearch/schedule_free/blob/main/schedulefree/adamw_schedulefree.py) and [Loshchilov and Hutter](https://arxiv.org/abs/1711.05101). This is an educational, aligned FP32 implementation. We use a common global clip, explicit comparison points and a small shared search grid. Results only concern these short, continued training runs.

## What changes

The cosine control keeps the first and second Adam moments and applies weight decay directly to the parameter. The schedule-free arm keeps the gradient point **y**, a fast iterate **z** and a second moment. It does not keep an inner first moment. With the interpolation coefficient β = 0.9, the gradient point is y = βx + (1 − β)z. Report the average **x** for validation, export, language scoring and generation.

- Both arms warm up linearly from step one through 24. For the next 24 steps cosine uses the same decay as experiment 86. The other method holds its peak learning rate constant. No early stopping.
- Both compute a global gradient norm in name order before clipping at 1 with an epsilon of 0.000001. Use a bias-corrected second moment with β₂ = 0.999 and an epsilon of 0.00000001 outside the square root. Apply decay 0.01 to matrices, excluding bias vectors, normalization vectors and inactive learned positions.
- The schedule-free direction is the clipped gradient divided by the adaptive denominator plus decay at y. Write η for the current learning rate. Give the new iterate a fraction c = η² / Ση² of the running average. First form z′ = z − ηd, then x′ = (1 − c)x + cz′ and y′ = βx′ + (1 − β)z′. The code computes y′ directly from the old y and z to save a buffer.
- Evaluate the schedule-free average via x = y + (1 − 1/β)(z − y). Save temporary copies of y during validation and restore them exactly. This avoids rounding drift from repeatedly inverting the interpolation. Count these temporary bytes separately from the persistent tensor state. Process peak includes both.

## Locked comparison

Use the 12-source plans and family-specific parents from [experiment 86](PROJECTION_PLAN.md), with 32 training windows per source, 16 validation windows per source, 48 test windows per source, eight rows per batch and 32 targets per row. Score both families on CPU FP32 with one thread and no dropout. Check the input hashes and order before training. Evaluate at step zero, then after 16, 32 and 48 steps of a single uninterrupted trajectory.

Use **order 73** for a small rate search. For each model family, method and trainer, run 0.0005 and 0.001. Pick the lower final validation loss averaged over the two trainers, breaking ties toward the lower rate. Keep the full search traces. Reuse the chosen trajectory for this order and never charge its time twice. Freeze the chosen rates before running **orders 137 and 211**. Display all three orders and identify the two confirmatory orders separately. A two-point grid is a local comparison and cannot resolve the best rate on a wider search.

The primary comparison is schedule-free minus cosine mean validation loss after 48 steps on orders 137 and 211, paired by family, order and trainer. Also report the earlier budgets, all-order averages and time to an improvement of 0.010 nats per target over each trajectory’s initial loss. Use the first measured validation point that reaches the target, counting updates and validation through that point. A missed target remains missing. Keep elapsed time and process CPU time separate. Compare each arm against the prior 48-step dense and projected runs on the same inputs. Decay and optimizer details changed.

Select the export order among 137 and 211 using the lowest final mean validation loss within each method and family. Freeze the receipt before testing. Evaluate all chosen-rate final weights under both engines. Preserve quality by source, token-level test loss, per-batch timing, top-k accuracy, greedy continuations, both trainers and both engines. No later update may depend on a test result.

## What a restart must preserve

On order 73 and the lower peak rate, save both methods at step 24 in both trainers for each family. Continue the uninterrupted job. Restart in a fresh process on the same plan from each saved state. Check the first update after reloading, every remaining training and validation loss, the final training point, final optimizer buffers and exported parameters against the uninterrupted run. Cross-load the same files in the other trainer as a second test. Compare actual tensors and counters, recording differences even if they fall below the first-update tolerance. A successful deterministic restart requires exact equality.

Serialize the model at the gradient point, both buffers, hyperparameters, step number, cumulative average weight and bias-correction products. The training order lives in a separately pinned file. Verify the clock, names, shapes, values and split before restoring. Report preflight, search, continuation, restart checks and evaluation time separately so the reported total counts each worker once. Only validation-selected language-model files are eligible for a public release.

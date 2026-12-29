# Can a low-rank projection reduce optimizer memory further?

## Technique 86 · projecting the tied table

Follow [Zhao et al., ICML 2024, Algorithm 2](https://proceedings.mlr.press/v235/zhao24s.html) and the authors’ [one-sided projector](https://github.com/jiaweizzhao/GaLore/blob/master/galore_torch/galore_projector.py). This is a controlled adaptation of GaLore to the tall vocabulary table in our Mini decoders. This study keeps FP32 throughout and changes only the update to the tied token matrix. The token table remains trainable. The other parameters still use aligned Adam.

**Control.** Rerun the dense, tiled CPU Adam control from [study 85](MOMENT_PLAN.md) alongside the projected rule. Use the same parents, training and validation windows, clipping, step sizes, batch order, first and second decay rates, bias correction, epsilon placement and all non-table updates. Compare both against the prior factored and dense results on the same test inputs. Do not reuse an old timing as a substitute for the new control. Give each family and data draw equal weight. Trainer and inference copies are technical checks.

**Intervention.** Use a rank of eight, a refresh interval of 16 updates and scale one. After global gradient clipping, take a thin SVD of the 40,478 × 64 table gradient on steps 1, 17 and 33. Save the leading eight right singular vectors as a contiguous 64 × 8 matrix. Flip each column so its largest absolute entry is positive, choosing the first in a tie. This resolves sign conventions and leaves degeneracies possible. Form the 40,478 × 8 projected gradient. Keep Adam's two averages in these coordinates across refreshes. Normalize the update using the same formula as the control, then map it back with the transpose of the current basis. Reconstruct at most 1,024 rows at once. Do not reset the moments or transport them when the basis changes. A new basis can misalign old moment coordinates.

## Before training

- Check a shared, nontrivial basis on CPU in Python and Rust. Compare a hand-computed example, a zero gradient, the identity basis at full rank and a final partial tile. Test basis orthogonality, captured energy, refresh timing, and dense parameter deltas. Compare reconstructed updates directly because equivalent singular subspaces can have different bases.
- Check both implementations on the first real training batch for each family. Save the reference basis for a shared-basis replay, then measure each runtime’s own decomposition on the real runs. Verify the dense control against the original first-step tensors.
- Require a maximum absolute update difference of at most 1e-7 for each basis check, a maximum absolute Gram error below 1e-5, and absolute capture discrepancies below 1e-5. Measure all three in FP32 or higher precision.
- Preserve every failure and use new run folders for a changed protocol. Never use test scores to select a rank, refresh schedule, training length or release checkpoint.

## Budget and outcomes

Use the same three order seeds 73, 137 and 211 as study 85, with 48 updates × 8 windows × 32 targets, 32 training examples per source, 192 total validation windows and 576 test windows. Select the projected seed with the lowest equal-source final validation loss averaged over the two trainers for each family, breaking ties with the smaller seed. Lock both choices before test evaluation. Test all 24 files under both inference engines and examine all vocabulary logits on the same first validation window as before.

**Primary memory outcome.** Count live storage for all moments and the saved basis once on every step. Expect 2 × 40,478 × 8 × 4 + 64 × 8 × 4 = 2,592,640 bytes for this table, a reduction of 18,132,096 bytes against dense Adam. Report the dense clipped gradient, SVD outputs and sampled process peak separately. The thin SVD computes a left factor even though only a right basis is retained. The largest observed RSS sample can miss short-lived allocations.

**Cost.** Include the first allocation in the primary timings. Show refresh and ordinary steps separately, with the time in the native factorization, optimizer and whole update. Count the fraction of squared gradient norm captured on refresh. Charge validation, loading and writes in worker totals. Display CPU and wall measurements. No speed ranking on a shared host.

**Quality.** Compare mean validation loss at the same 48-update budget first. As a time-budget diagnostic use the last completed validation checkpoint at 1, 2, 4, 8, 16, 32, 64, 128, 256 and 512 seconds of cumulative training-update wall time. These times exclude validation, startup and saving. Record step zero until the first eligible checkpoint. If one trajectory ends early, leave its last result fixed and mark it complete. Never interpolate or substitute the best loss. Compare the 16, 32 and 48 step validation checks against the previous study. Include per-source test losses and changed top-1 decisions. Repeated historical inputs and a single parent per family limit generalization.

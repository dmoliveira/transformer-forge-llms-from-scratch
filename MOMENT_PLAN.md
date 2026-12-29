# How much memory does a factored second moment save?

## Technique 85 · one change to Adam

Test the matrix approximation from [Shazeer and Stern, section 3 and Algorithm 2](https://proceedings.mlr.press/v80/shazeer18a.html) on the tied token matrix, once per model. The full Adafactor recipe changes several other settings. Here the first moment, gradient clipping, learning rate, bias correction, denominator epsilon and all other parameters keep their aligned Adam updates.

**Control.** Keep a dense moving average of squared gradients for the token table. **Intervention.** Keep one mean per row and column. Reconstruct a tile as the outer product of the two means divided by the mean of the row means. Normalize the rows before multiplying. Floor this one divisor at the smallest normal FP32 value so a completely zero estimate remains zero. Add 1e−8 to the denominator only after the square root and second-moment bias correction. Both arms update the table in tiles of 1,024 rows. The squared gradient is still a full-size temporary. No permanent reconstructed second matrix is needed in the factored arm.

### Before training

Check zero rows, a zero table, an exact rank-one case, non-separable gradients, accumulation over steps and a partial final tile. Compare dense tiled updates with the original aligned Adam. Check the first update of the real network in Python and Rust for each arm, including all parameter tensors and the initial loss. Keep the trained parents and all data plans fixed.

### Training and evaluation

Use the GPT-1 Mini and GPT-2 Mini rotary parents from the [selection study](DSIR_PLAN.md). Start both optimizer states at zero. Use its uniform selections for three fixed data-order seeds, 73, 137 and 211. Within each existing shuffled plan take the first 32 windows from every source, keeping their order. Use the same resulting 384 training windows for the paired arms and both trainers. Compare 48 updates of eight sequences with 32 targets each, one CPU thread, FP32, no dropout. Keep all 192 validation windows and all 576 test windows. The shorter budget changes the learning-rate schedule. The 192-step Metal results provide history only.

**Primary outcome.** Measure the number of live FP32 optimizer bytes after the first update and at the end. The 40,478 × 64 table has 2,590,592 entries. Its second moment should drop to 40,542 entries, saving exactly 10,200,200 bytes. Count the tied weight once. Exclude tensor headers, scalar hyperparameters and model weights. Report process peak RSS, the largest reconstruction tile, gradient temporary size and optimizer latency separately. Fewer stored tensor bytes do not guarantee lower peak RSS or faster training.

**Quality check.** Compare the final equal-source validation loss between factored and dense arms, pairing the three training draws within each family and averaging implementations within a draw. Preserve all runs, including regressions. Choose a factored checkpoint seed per family using only mean final validation loss across the two trainers, breaking ties with the smaller seed. Lock both choices before the test. Test every final checkpoint in both inference engines, on identical targets and generation prompts. Keep the first-update tensors, training traces, loss by source, per-target quality, exact generation counts, latency percentiles and throughput. Compare against the original 192-update uniform checkpoints on identical test inputs, identifying changes in optimizer, runtime, schedule and budget. Do not combine the two budgets into a single speed ranking.

### Interpretation

The three seeds represent orders and samples from one fixed parent per family. The two implementations and two scorers are technical checks. Report loss changes for all seeds and the original four sources, alongside the worst source. Reused historical data retains the limitations of study 82. This pilot tests an optimizer-state trade-off on small models. It cannot establish a larger model’s memory footprint, training stability or reasoning ability.

# Can query and value adapters preserve language ability?

## Technique 87 · rank-four updates

Follow [Hu et al., §4 and Table 3](https://arxiv.org/abs/2106.09685) and [the reference code for grouped QKV projections](https://github.com/microsoft/LoRA). We adapt two existing decoders. Our eight-token arithmetic comparison task differs from the paper’s evaluation. This is a controlled pilot on the 2.7M-parameter models.

### Before looking at results

Use the original twelve-source parent checkpoints, paired-005 for GPT-1 and paired-006 for GPT-2, and the same parents as the optimizer series. Retain the public arithmetic-002 direct questions unchanged. Verify the digests and the arithmetic labels independently, one group per unordered pair. There are 212 training groups, 32 validation groups, 32 in-range test groups and 32 larger-addend test groups. These synthetic tasks have been used in past experiments. The supervised splits are disjoint by unordered operands. We have not removed every equivalent arithmetic expression from pretraining. Keep all test questions out of training and selection.

- **Frozen** provides the original unmodified scores and language loss. No updates, optimizer, adapter or new classifier.
- **Dense Q/V** learns a separate unrestricted 64 × 64 additive matrix for each query and value slice, initialized to zero. The rest stays frozen.
- **LoRA Q/V** learns B × A, with A shaped 4 × 64 and B shaped 64 × 4, independently for each slice and layer. A starts from a saved Gaussian draw with standard deviation 0.02. B starts at zero. Alpha equals four so the multiplier is one. Train with the factorized branch, then merge into an ordinary checkpoint. The rank is the only structural restriction relative to the unrestricted Q/V control. Factorization also changes optimization dynamics.
- **Transformer body** updates all active transformer parameters and any learned positions while keeping the shared token table frozen. This is a separate reference with a broader scope. For GPT-2, compare to the direct run in arithmetic-002 on the exact question banks. The pretrained parent changed. This historical comparison cannot isolate the effect of rank.

The two Q/V methods never update key weights, biases, embeddings or layer norms. Use the same tied yes/no output rows everywhere. Do not normalize the comparison direction, encode magnitudes, modify the data or infer an answer from the other question. Each row costs one independent forward pass.

### Budget and checks

Run three shared orders, seeded 73, 137 and 211. Save 900 batches of 32 indices per seed before training using repeated CPU draws with replacement. The LoRA initialization seed is 8700 plus the order seed and the same initial file is used for both trainers and architectures. Fix the learning-rate schedule, no dropout, FP32, a single CPU thread, aligned Adam and a global norm clip of one. Warm up for 50 steps to 0.001 and use the earlier cosine decay. Evaluate on validation at step zero, every 100 updates and the fixed end. Report **all** seeds at the fixed end. Identify the lowest mean final validation loss across trainers within arm and family with the lower seed breaking ties. Seal before evaluation. Keep these classification checkpoints local.

- Verify every initial last-position vocabulary logit against the parent on the first validation batch. Run paired first updates for all three methods on the first seed per family. Require absolute loss and parameter differences ≤ 1e-6. The next full training run must reproduce the initial update exactly.
- Inspect every frozen parameter and key row. Require all live Adam states to match the active parameter count. Restore the saved patch alone on a fresh copy of its parent and match the merged weights exactly. Compare all 32 × 40,478 last-position logits before and after merging at each final checkpoint. Require absolute errors below 1e-4 and unchanged binary decisions. Report any top-vocabulary changes even if the binary decisions agree.
- Compare final weights, losses and margins across trainers. Test every distinct checkpoint under both engines. When the entire weight file matches between trainers, one evaluation of those bytes per engine is sufficient. Label reused measurements explicitly. Do not count identical trainer or engine copies as independent observations or saved model quality.

### How to read the result

Primary quality is **all eight questions correct** for an in-range test group. Compare LoRA with unrestricted Q/V, averaging across the same seeds, trainer and engine combinations. Report absolute differences and a paired percentile interval over 2,000 draws of entire operand groups, preserving all repeats of each group. This describes variation across these 32 groups, with the learned weights held fixed. Separate the larger-addend stress bank and report accuracy, negative log-likelihood, complementary pairs, both directions, ties, confidence and group success. Use the original parent and the transformer-body reference to show whether adaptation helped. Interpret a constant-answer collapse explicitly. This closed-choice score cannot establish free-text arithmetic or reasoning skill.

For retention, compare mean language loss on the **same** 576 held-out windows and twelve sources as the preceding optimizer study. Report change against the parent first. Compare with the previous dense and projected training results at the same order seed as historical context only, since objectives, data and update budgets differ. Give inference throughput and agreement on the same fixed greedy continuations. Group repeated evaluations by file and hardware. Preserve Python and Rust comparisons separately.

Count patch tensors, checkpoint bytes, optimizer state and sampled process peak separately. The LoRA update has 2,048 parameters versus 16,384 for dense Q/V. Record the serialized patch size including headers. Measure wall and process CPU for training, scoring and generation, p50, p95 and p99 batch latency, total time, validation and input/output counts. Report host interference. A small checkpoint alone cannot establish lower peak RSS, faster updates or better answers.

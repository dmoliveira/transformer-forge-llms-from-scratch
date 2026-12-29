# Prompt experiment · plan 97

Run the first [reasoning plan](docs/research/techniques.json) with the existing GPT-1 and GPT-2 256-token checkpoints from `whole-001`. Each checkpoint completed 56 training updates from scratch. They are early educational models, so this is a diagnostic of prompting, not evidence of general reasoning.

## Question

Can one worked arithmetic example help these models answer addition questions? Compare a short answer example, a worked example and an unrelated example. Use the same 64 generated questions and a common 12-token output limit. The two groups contain 32 questions requiring a carry and 32 without one. The example uses different operands from all test questions. Generated arithmetic questions are not individually screened against the models' pretraining data.

## Fixed conditions

- Use seeds 73, 137 and 211 from each model family. Load each Python-trained checkpoint in both Python and Rust to hold the weights fixed.
- Generate the same inputs once, using the published GPT-1 tokenizer. Left-pad with periods to the longest encoded prompt so each request has identical input length. Log the padding overhead and the coverage within 32 and 256 positions. Never truncate a question.
- Run one greedy generation of 12 tokens per question, in batches of eight. CPU, one thread, FP32, KV cache and three warmup batches are fixed. No retries or additional model calls.
- Parse answers using a fixed checker. An arithmetic step is valid only when the equation is correct. A complete derivation must solve the original sum. Count missing answers, incomplete derivations and invalid steps in the denominator.
- Record full worker wall time, CPU time, peak sampled process RSS, batch p50/p95/p99, first-token time, model/config/input hashes and all raw outputs under `runs/prompt-001`. Keep generated prompts and raw outputs local.
- Compare each prompt condition against the direct control, then compare Python with Rust using the same inputs and checkpoint. Record correct answers gained and lost. Publish output hashes, lengths and scores without raw prompts or completions.
- The three seeds are different trained models. They share the same 64 questions, so questions are not independent across seeds. Do not tune prompts or select checkpoints using these test results.

The intervention tests prompting at a fixed token budget. Different numbers of left-padding tokens can themselves affect predictions. The models' 32-token counterparts may not fit the longest condition with the same output budget. Report excluded counts rather than silently truncating. [Wei et al.](https://arxiv.org/abs/2201.11903) studied much larger language models and more complex tasks.

## Follow-up · 32-position released checkpoints

The first run found identical digit-free completions for every question and prompt condition. Repeat the same 64 questions and three examples with the selected twelve-source GPT-1 and GPT-2 checkpoints from `paired-005` and `paired-006`. These have 32 positions and one available training seed. Keep their Python-trained weights identical between runtimes. Reduce the output budget from twelve to four tokens so all 28 input tokens and the output fit without a sliding window.

Compare prompt conditions within this second study. The checkpoint, context, training history and generation budget differ from the first study, so differences across the two studies do not isolate any single factor. Four generated tokens can be too short for a derivation. Count that limitation, unparseable outputs, answer changes, timings and memory.

## Follow-up · disjoint arithmetic practice

Use the selected 32-position twelve-source checkpoint from each family as the starting point. The fixed test is the same set of 64 operand pairs used in `prompt-002`. Split the remaining unordered pairs into 64 validation pairs and a training pool before generating training windows. No test pair or its reverse may appear in the practice or validation data. The original pretraining corpus was not screened for these sums.

Train Python and Rust separately from the same parent tensors for 800 updates, eight examples per update. Both implementations read the same precomputed order of training examples. Use one seed, a fixed learning-rate schedule, FP32, dropout off and the Apple GPU. Train the complete vocabulary to predict the single numeric answer token after the same 28-token answer-only prompt. This is supervised task adaptation. It changes both the objective and the training distribution from language pretraining.

Evaluate the final fixed-budget checkpoint with all three original prompt conditions and four generated tokens. Run Python and Rust inference on each trained checkpoint. Compare correct and parseable answers against the frozen `prompt-002` parent and count individual gains and losses. Separately rescore the same 96 screened language windows across 12 sources, and record any change in loss. Measure training loss, validation loss, wall time, memory, batch latency, model and data hashes. No checkpoint will be selected on the test answers.

## Language rehearsal · completed batch

The arithmetic-only run increased answer coverage but also increased sampled language loss. Test whether mixing ordinary language windows into arithmetic practice reduces that regression. This plan followed the observed result. The matched batch and its limitations are recorded in [the report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/rehearsal.html).

Start each arm from the same twelve-source parent. At the same 800-update, eight-window batch budget, compare arithmetic-only, a fixed 50/50 mix, and language-only. Use the same single-target position and optimizer settings in both trainers so each arm supervises eight targets per update. Track actual arithmetic exposures, context positions, wall time and peak memory: equal updates do not imply equal arithmetic practice. Record the training source and screen exact language-window overlap with validation and test before running. Use the same precomputed windows and order in Python and Rust.

Evaluate the old 64 pairs as a repeated diagnostic, and reserve new operand pairs outside the existing 10–49 training range as a separate distribution-shift test. Fix the split, prompt format and parser before training; report both tasks separately and state that pretraining exposure is unknown. Repeat independently sampled training plans and report each seed, rather than treating the two runtimes as independent trials. Compare answer coverage, correct answers gained and lost, and the same twelve-source language losses against both the parent and arithmetic-only arm. If retention improves only by reducing arithmetic accuracy or increasing compute, retain that tradeoff in the results.

### Fixed batch for rehearsal-001

Use two data-order seeds, 73 and 137, with the same pretrained parent for each family. For each seed and family, create 800 batches of eight windows for each arm: eight arithmetic; four arithmetic plus four language; or eight language. Pair the arithmetic and language draws across arms, interleave the arithmetic and language windows in each mixed batch, and run the identical saved plans in both trainers. Reuse the first practice run's arithmetic draws for seed 73. The two seeds vary the adaptation data plan, not the pretrained initialization.

Draw language windows from the twelve-source parent mixture, record each source and reject windows whose 29-token sequences exactly match any historical test row or the mixture-validation stream. This is an exact-token screen, not proof of document-level disjointness or absence of pretraining exposure. Use the same 64 arithmetic-validation pairs and final fixed-budget selection in every arm.

The repeated diagnostic uses the earlier 64 pairs. The fresh distribution-shift test uses 64 balanced carry/no-carry additions with one operand from 10–29 and one from 50–69. All sums use a single tokenizer ID. Neither orientation occurs in the 10–49 arithmetic training pool. Both banks use the same 28-token padded direct prompt and four greedy output tokens. Evaluate both inference runtimes on each trained checkpoint and on each parent. Retain the 96-window, twelve-source language check used in practice-001. The small fresh bank still has unknown exposure from earlier pretraining.

### Checkpoint selection for publication

Before inspecting rehearsal test outcomes, restrict possible publication to the 50/50 mixed arm. Score its two seeds on the fixed twelve-source parent validation pool, using both trainer checkpoints and both inference runtimes. Remove validation windows that share any exact 29-token span with the screened test windows. Compute a mean loss within each source, then average the twelve source means. Select the seed with the lowest average of the four trainer/runtime values for each family; break an exact tie toward the lower seed. Publish both trainer checkpoints at that seed as experimental, with the full test results and limitations. Keep all other checkpoints local. This validation choice does not use held-out arithmetic or language test outcomes.

## Automatic curriculum progression: curriculum-001

Compare catalog item 80 in two 2.69M-parameter GPT families. For seeds 73 and 137, train Python and Rust from the original family parent with four 200-update stages, eight supervised targets per update, and the same fixed language half-batches from rehearsal-001. Each update has four language targets plus four synthetic arithmetic targets. The easy stratum has no carry; the hard stratum has one carry. Plans are pre-generated from the disjoint practice training pairs. Shuffled uses two targets from each stratum throughout; fixed uses four easy targets for 400 updates then the balanced mix; adaptive starts easy and advances to the balanced mix after any stage whose held-out 64-pair arithmetic validation loss is at most 4.605170185988092 nats (ln 100). The two trainers must make the same gate decision or the run stops. All stages reset Adam and the learning-rate schedule, including the controls, because the current checkpoints lack optimizer state. This is a staged pilot, not a continuous-optimizer comparison. A stage-four pass cannot change the completed schedule.

The reused 64 repeated and 64 fresh questions are continuity diagnostics, not untouched tests. A third bank of 64 new range-shift questions is sampled before training with seed 2907, balanced by carry, with unordered pairs disjoint from the earlier banks and the training/validation pairs. Training-pair, validation-pair and new-bank overlap with original pretraining is unknown. The existing 96-window twelve-source language test remains a small reused diagnostic. The selected checkpoints, if distributed, are the adaptive seed with lowest equal-source language-validation loss averaged across both trainers and both inference runtimes, with the smaller seed breaking ties; no test outcomes influence selection.

Record actual stage schedules, gate losses and transitions, source and difficulty exposure counts, raw per-update and per-batch timings, sampled RSS, outcomes and output hashes. Compare adaptive versus fixed and shuffled on matched inputs; compare each trainer and inference runtime; and show the preceding mixed-replay experiment as a historical reference, since that run used a continuous optimizer and different arithmetic sampling. This small threshold-gated pilot is inspired by automatic curricula but does not implement Graves et al.'s bandit algorithm (https://arxiv.org/abs/1704.03003). Repeated validation queries can overfit the progression rule. Shared-host timing cannot establish a speed ranking.

## BPE-dropout: bpe-001

Test catalog item 81 with the existing GPT-1 vocabulary, 40,000 merge ranks, BERT normalizer and pre-tokenizer. Apply Algorithm 1 of Provilkov et al. at probability 0.1 using Python's seeded PRNG, independently per merge occurrence; use the ordinary tokenizer for all validation, test and inference. The seedable implementation must reproduce the pinned Hugging Face tokenizer at probability zero for every selected training excerpt; reject parity failures from all arms and count them. Generate one immutable token stream for each segmentation seed (73 and 137) and replay exactly the same plans in both trainers.

Use the pinned TinyStories training shard and English Wikipedia shard. Select the first eligible documents in source order, clip each to at most 1,024 UTF-8 bytes at a character boundary, and collect at least 125,000 original bytes from each source. Use official TinyStories validation documents and the existing Wikipedia 1% held-out hash bucket; split each into validation and test with a second deterministic hash bit. Select 32 validation and 64 test windows per source, one first 33-token window per distinct document. Reject repeated window IDs and exact 29-token overlaps against the selected validation and test windows, all 1,536 historical test windows and the historical language-validation stream. Screen both ordinary and both sampled segmentations; reject a candidate from every arm if any representation overlaps. Exact matching does not rule out near duplicates, source overlap or earlier pretraining exposure. The pre-trained parents and some held-out sources have been used in previous experiments.

The equal-text comparison trains on every token of the identical selected excerpts once, so BPE-dropout may require more optimizer updates. The equal-target comparison uses the first 25,600 supervised targets (100 updates of 8 sequences of 32 targets), so the number of represented text bytes may differ. Pack one continuous stream with a synthetic document separator and at most 255 final padding targets; disclose both. Interleave documents from the two sources before packing. Report original and normalized input bytes, complete-document byte counts and an upper bound for a partially consumed document; do not claim exact byte exposure for a partially consumed excerpt. In equal-text runs count all selected bytes as tokenizer input, not losslessly reconstructed output. Use the same initial parent, FP32 device, model settings, optimizer, evaluation inputs and per-condition steps for Python and Rust; data-order seeds share a single parent per family.

Evaluate token losses, top-1/top-5 and a bits-per-normalized-UTF-8-byte likelihood proxy on the same deterministic held-out windows. The GPT-1 normalizer is lossy, so the byte figure is not a lossless compression rate. Derive rare-word target positions from normalized alphabetic training words seen at most five times in the selected text, including unseen words; publish counts and aggregate loss/hits without the words or token IDs. Measure encoding wall/process CPU time, training update percentiles, full scoring and greedy-inference batch p50/p95/p99, throughput and sampled worker RSS. Shared-host and small-sample timing cannot rank runtimes. The previous validation-selected replay checkpoints are historical references; their prior training data and optimizer differ.

Before scoring test results, select the equal-target dropout seed per family by lowest equal-source deterministic validation loss averaged across both trainers and both inference runtimes, breaking ties toward the smaller seed. Do not select by test outcomes. Preserve raw corpora, inputs, per-target rankings, generation IDs and checkpoints locally; publish reviewed aggregates and hashes only. Link the primary paper at https://aclanthology.org/2020.acl-main.170/.

### Post-hoc historical holdout sensitivity

After training began, an additional exact 29-token audit found that three of the 64 current validation windows and ten of the 128 current test windows share spans with historical test or language-validation material. The current validation and test windows share no such spans with each other, and all eight training plans remain screened against both current and historical heldouts. Preserve the predeclared full test and validation-selected checkpoints. Add a clearly labeled post-hoc sensitivity calculation excluding the ten affected test windows, report both pooled and equal-source results, and do not use that calculation for selection. The remaining 118 windows include 58 TinyStories and 60 Wikipedia windows. Exact matching still cannot establish document-level or pretraining independence.

### Post-run tokenizer provenance correction

The original preparation compared its zero-dropout output with the local tokenizer but did not separately record the tokenizer-file hash. A later check found the local file matched the pinned GPT-1 checksum; a second replay with that verified file reproduced all eight plans, held-out windows and rare-word labels. The first export and replay are retained locally. Future `SeededBPE` initializations reject a mismatched tokenizer before preparing data. This does not retroactively provide a contemporaneous file hash for the original run.

## Importance resampling · dsir-001

[Technique 82](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/techniques.html#t-82) changes document selection within each of the twelve sources while holding the source sequence and number of training targets fixed. The [pre-training plan](DSIR_PLAN.md) records how the first books quota failed, why the same change applied to every source, and how we froze the validation rule before any test observations. See [reproduction instructions](BENCHMARKS.md#twelve-source-importance-resampling) and the [interactive results](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/dsir.html).

[All four draws](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/dsir.html#quality) favored uniform sampling on equal-source test loss. Raw DSIR changed the average by +0.0475 for GPT-1 and +0.0502 for GPT-2. Preserve the negative result when testing new selectors. Keep the same source quotas and monitor SynLogic, where the largest regression occurred in both models.

## Confidence and label choice

[Technique 83](CALIBRATION_PLAN.md) used a disjoint calibration bank and a fixed test bank. A lower log loss left all answers at no. Preserve that failure and compare against a 50/50 forecast.

[Technique 84](CONTEXTUAL_PLAN.md) used 192 new theories, two demonstration orders and a reversed label mapping. The trained models stayed at 50% in the weaker order and solved zero complete pairs, with one extra neutral batch per setting. [Swapping the labels](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/contextual.html#orders) reversed every interpreted answer while the models kept choosing the token “no.”

### Exploratory replay

The [reference-bank follow-up](PRIOR_PLAN.md) was designed after the no-example workers ran. It replaces the estimate from placeholders with a preference computed from existing calibration questions, discarding their labels. The full reference improved 71 answers and broke 67. That modest difference is uncertain, and a new model needs additional reference calls. Retain the small-prefix results and do not choose the best test count.

## Technique 85 · Factored Adam

Read the [preregistered protocol](MOMENT_PLAN.md) and [tested configuration](configs/moment-001.json). The earlier uniform run used 192 updates on Metal. Its numbers give historical context. Use the 48-update CPU control to measure the effect of factoring.

[The completed pilot](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/moment.html) saved 10,200,200 optimizer bytes in each model. Factored Adam changed mean validation loss by +0.00043 on GPT-1 and -0.00085 on GPT-2. Test changes were +0.00023 and +0.00013 nats per token. Check on longer, independently initialized runs before changing the default.

## Technique 86 · Rank-eight projection

Read the [preregistered protocol](PROJECTION_PLAN.md) and [tested configuration](configs/projection-001.json). Study 85 used identical 48-update CPU plans. We ran dense Adam again and kept both earlier optimizer arms as separate history.

[The completed pilot](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/projection.html) saved 18,132,096 optimizer bytes in each model. Rank-eight projection changed mean validation loss by +0.01040 on GPT-1 and +0.01790 on GPT-2. Test changes were +0.01029 and +0.01752 nats per token. Check on longer, independently initialized runs before changing the default.

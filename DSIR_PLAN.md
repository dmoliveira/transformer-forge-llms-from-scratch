# Does educational data selection improve a small decoder?

Study `dsir-001` covers [catalog proposal 82](docs/research/techniques.json) and uses [this fixed configuration](configs/dsir-001.json). Record any deviations and interrupted trials. Do not inspect new test scores until validation selection is saved.

## One change at a time

1. Draw 128 distinct documents uniformly from the same 256 candidates per source.
2. **Primary comparison** • replace uniform weights with the importance ratio described by [Xie et al., §§3–5](https://proceedings.neurips.cc/paper_files/paper/2023/file/6b9aa8f418bde2840d5f4ab7a02f663b-Paper-Conference.pdf). In each source, fit the denominator on 128 separate training documents. Fit the numerator on 1,024 other FineWeb-Edu training documents. Count GPT-1 token unigrams and adjacent bigrams in 10,000 shared deterministic hash buckets, add 0.5 to each bucket, normalize and sum log likelihood ratios over each 33-token excerpt. The original paper used word features and different models. This is a decoder pilot.
3. **Secondary comparison** • against the raw ratio, change only its exponent. Choose the largest exponent in [0, 1] giving at least 128 effective documents before drawing, by bisection for each source. The initial effective count is the reciprocal of the sum of squared normalized weights. This diagnostic describes the first draw only. Neither test data nor model losses set the exponent.

Use shared seeded Gumbel noise for top-k without replacement. Independently shuffle the chosen positions in a common training order. For each seed the source at every step and batch slot stays fixed across policies. No document contributes more than one window per plan. Each arm uses 4,096 next-token targets per source, 49,152 total, with no padding, separators or cross-document predictions. Abort on a shortfall. Report selection overlap, unique bigrams and KL divergence from a separate 512-document FineWeb-Edu training sample. Those 512 documents never fit either distribution or train the model. A smaller feature divergence alone cannot establish a quality gain.

## Splits and checks

Use the twelve pinned packed training streams from paired-006. Exclude unfinished trailing records. Randomize record order and select one contiguous window per document with a fixed pool seed. Deduplicate globally by packed record and exact 29-token excerpt spans across fit, diagnostic, target and candidate sets. Reject records containing an exact 29-token span from the historical validation or test banks, including BPE holdouts. Hash the private selections, scripts, binary, tokenizer and plans before training.

For each source take 16 validation windows and 48 test windows in a fixed randomized order from the historical split. Start test selection with the retained rows in window-audit-001. Exclude any window sharing a 29-token span with the twelve training streams, the previous BPE training plans, BPE holdouts, the opposite historical split or another selected window. Check every possible starting position. Preserve the exclusion counts. These are reused benchmark rows. Exact screening does not prove the absence of near duplicates or pretraining exposure.

## Training, scoring and release

Start from one twelve-source parent per family, as in bpe-001. Compare three arms, four data-order seeds, two families and both trainers. Each worker uses the same 192-update Adam schedule and FP32 Apple GPU settings. Run both CPU inference engines on every checkpoint. Include the unchanged parents and the validation-selected equal-target BPE-dropout weights from both trainers on the same inputs. The historical comparison also changes data, token budget and schedule. It cannot identify a selection effect.

Select one raw DSIR seed per family by lowest mean validation loss across sources, trainers and inference engines, breaking ties toward the smaller seed. Retain this experimental candidate even if another arm is better. Never pick a policy or checkpoint by test loss.

Primary outcome is DSIR minus uniform test cross-entropy in nats per token, averaged equally across twelve sources and four seeds within each family. Report each seed, the worst source loss, the original four-source mean, FineWeb-Edu, top-1 and top-5 accuracy, paired gains and losses, training traces, comparison with prior weights and generation equality. Average implementations within seeds for narrative summaries. Implementations are consistency checks, not additional independent replicates. No claims about general reasoning from next-token loss.

Time warmed batches of eight and keep CPU time, wall time including setup, peak sampled RSS, update and first-token timing separate. Export p50/p95/p99 using nearest ranks. Label unmeasured GPU peak allocation and avoid speed rankings on a shared host. Keep inputs, selections, raw predictions, credentials and weights outside Git. Publish only reviewed summaries, metrics and documentation.

## Preparation amendment before training

The first data-only check requested 320 candidates per source after reserving the denominator fit. The books stream yielded only 262 eligible candidates. No model ran. Reduce the candidate cap to 256 in **every** source, keep the 50% effective-count floor, retain all screening rules, and preserve 128 training draws per source in all arms. Keep the failed preflight log locally.

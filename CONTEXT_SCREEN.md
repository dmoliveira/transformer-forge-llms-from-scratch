# Context screen 001 · Can a longer history leak into a test?

A 32-token test can look clean while the 96 extra positions needed to score it at length 128 repeat training material. Check *all* 129 tokens including the last target. This is a data-quality study. There are no optimizer updates, logits, generated answers or new model weights here.

## Prior observations and locked decisions

The exploratory Python inventory already found 124 retained windows. Every legal start in the expanded logic shard matched expanded validation. This document freezes a verification and timing protocol after that observation, before the paired measurements. No prediction, accuracy or loss guided selection.

1. Check the three 48 × 8 × 33 training plans, the common 192-row validation panel and the 576-row test panel from [the table-moment study](MOMENT_PLAN.md). Their bytes also define the projection comparison. The planned windows are the exposure boundary. Earlier parent pretraining, the rest of the training pool, unsampled material and semantic duplicates remain outside this test.
2. Check the [packed inventory](docs/research/packed.json), the tokenizer, and both 4,096-token evaluation files of shard 000 for each of nine sources. Never draw from expansion training shards. Split those files at the end-of-text delimiter, omit delimiters and empty records, and keep partial edge records. A record here is a contiguous token fragment. Several fragments can share a real-world origin.
3. Index *every* contiguous 29-token span inside each row or fragment. Use exact little-endian token bytes. Hash tables resolve collisions by equality. Never join adjacent rows. The direct baseline looks up 101 spans for each legal 129-token start. The rolling implementation reads each span once per eligible record and retains the last matching position for each group. A match at offset j applies to starts from j − 100 through j inclusive.
4. Return a four-bit mask per start. Bits 1, 2, 4 and 8 mean planned training, common validation, main test and expanded validation. Record simultaneous matches and half-open file intervals. Compare every decision across both algorithms and languages. Never use nearby alternatives to rescue a failed sample.
5. Center as many disjoint 129-token windows as fit in each record. Order by chunk number within a record, breaking ties by the SHA-256 of the UTF-8 string `forge-positions:v1:{source}:{start}`, then record and offset. Traverse sources in the order in [the configuration](configs/context-screen-001.json). Reject exposures first, then any shared 29-token span with an earlier retained window, then apply a 16-window source cap. Keep the first rejection reason and the full exposure mask. Within-window repetition can remain.
6. A future model comparison must predict the same final 32 tokens per retained window at context lengths 32, 64 and 128. Report pooled and equal-source summaries, excluded sources and represented records. Use validation for model selection. Zero retained windows means unavailable. A single record does not support a domain-level generalization claim.

## Measured work

Use the identical input bytes for both engines, in one single-threaded worker at a time. Run two warm-up blocks and twenty timed four-way blocks. Rotate the order so each combination occupies each slot five times. Include warmups separately. Keep each clock, log checksum and output digest. Index and per-source scan timings exclude startup, I/O and formatting. Wall and process CPU clocks include the whole worker, including writing decisions. Record peak child RSS and host load. Linearly interpolate percentiles across repetitions. Compare method changes within a language and both languages at each method. Flag mismatched decisions or added passes. There are no model calls. Treat shared-host times and p99 with twenty repeats as descriptive.

## Reproduce

Use a Unix host with Python 3.11+, NumPy, safetensors, Rust and the verified local expansion. Restore the pinned earlier files under `runs/moment-001/` first. The scanner uses the Python and Rust standard libraries. A new output directory protects partial work.

```sh
python -S -m unittest test_context_scan
rustc --edition=2021 -O --test rust/examples/context_scan.rs -o runs/test-context-scan
runs/test-context-scan
python -m gpt.context_study --output runs/context-screen-001
```

Retain private payloads and individual worker logs locally. Release only the reviewed metadata, mask intervals, sampled offsets, digests, counts, measurements and replay instructions. A new corpus, different plans or a changed split needs another screen.

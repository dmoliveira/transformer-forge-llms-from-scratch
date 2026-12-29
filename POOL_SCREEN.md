# Pool screen 001 · What changes at 900 million training IDs?

[The first audit](CONTEXT_SCREEN.md) tested every possible long-context start against the actual sampled plans and earlier held-out material. This follow-up asks which exact spans would be exposed **if we opened all 99 training shards**. The new screen measures available text. It cannot change a model, prove that a model memorized a passage or establish what appeared in earlier parent pretraining.

## Lock the evaluation before searching

Reconstruct the private inputs of context-screen-001 from the three original 48 × 8 training draws, the 192 shared validation rows, the 576 test rows and both 4,096-ID evaluation files in each of nine sources. Require the published input digest, source pins and every original decision. Mark fitted draws separately. Protect the two main held-out panels and **every** expanded evaluation fragment, including short fragments with at least 29 tokens, rather than only the 124 retained windows. For each query record, give every possible 29-token span one ordinal in record order. Repeated occurrences count separately on the evaluation side. The search table stores each distinct byte string once.

## Search exactly, then quarantine whole fragments

1. Read each packed training file once, verify length, SHA-256 and vocabulary range against the frozen [inventory](docs/research/packed.json). Work in source, then file order. Carry the final 28 IDs into the next file of that source. Attribute a hit to the file containing its last token. Never carry between sources. Every query is delimiter-free, so an exact match cannot cross an end-of-text boundary.
2. The direct search compares every possible 29-token sequence. The accelerated search considers starts in groups of 16. For starts 0 to 15, tokens 15 through 28 inclusive belong to **every** candidate. Index these 14 tokens at all 16 offsets of each query. On an anchor match, check the complete 29 tokens for every permitted offset. Repeat 16 positions later. Handle partial final blocks. Resolve hash collisions by comparing the full bytes. Both implementations must return the identical ordered list of training positions and query indices.
3. Join adjacent training shards per source. Delimiters separate nonempty fragments and count separately. If a fragment contains a match to *any* held-out query, exclude the entire fragment. A match only to fitted material does not cause exclusion. Record the eligible starts of length 33 and 129 **within** each surviving fragment. No stitching and no rewriting of the library. Preserve a private half-open range list of excluded fragments with a public digest. A final unterminated fragment can be a partial document. This rule does not detect paraphrases, whole-document identity across truncations, shorter overlaps or train-to-train duplication.
4. On the evaluation side, publish half-open intervals of matching query ordinals per training shard. Rebuild the union for each budget. Count a 129-token evaluation start once if any of its 101 spans matches. Show old exclusions, new ones and their overlap. Keep the original sample fixed and label any newly affected window. No replacement, selection by loss, test-derived tuning or model calls.

## Costs and checks

Benchmark both methods in both languages on the same nine separate files of group 000, totaling one million training IDs. Run two warmup blocks and twelve timed blocks with balanced order. Record initialization, search including buffered pair output, whole-worker wall and process CPU clocks, peak RSS, load and each result digest. Keep raw measurements. Use linearly interpolated percentiles. Treat the tails and busy-host timings as descriptive. Include slower trials. Use only the anchored method for both full passes. Alternate first engine by file. Full-pool clocks sum heterogeneous shards, which are not independent repeats. Keep the group 000 recheck and both worker costs. Separate staging, startup and shared I/O from search. No comparison of raw time to the smaller, differently oriented context-screen-001.

Run from the repository root on a Unix host with Rust, Python 3.11+, NumPy and safetensors. Use new output paths. Keep all inputs, query keys, exclusion lists and position pairs private. Only export reviewed intervals, settings, summaries, clocks and hashes.

```sh
python -m unittest test_pool_scan
rustc --edition=2021 -O --test rust/examples/pool_scan.rs -o runs/test-pool
runs/test-pool
python -m gpt.pool_study --output runs/pool-screen-001
```

This is a conservative overlap check. Corpus licensing, source identities, duplicate documents inside and across training pools and earlier pretraining exposure require their own reviews before scaling up.

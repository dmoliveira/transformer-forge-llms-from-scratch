# Pretraining datasets

[Training data lecture and exercise](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/references.html#watch-data) · [Compare held-out losses](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/workshop.html#evidence) · [Dataset recommendations](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/corpora.html#candidates)

[Compare the 13 streams](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/corpora.html#inventory) · [Inspect changes in test loss](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/corpora.html#impact) · [Review the 10B plan](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/corpora.html#plan) · [Choose an external benchmark](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/corpora.html#candidates)

The [research catalog](../docs/research/sources.json) adds five upstream candidates for pretraining or supervised training and five evaluation-only sources with size units, revisions where available, caveats and experiment links. It is documentation only. Keep evaluation families and their variants out of training and source-weight selection. The [packed expansion snapshot](../docs/research/packed.json) is separate from the combined library. Read its timestamp and verification limits before using its counts.

The [catalog](catalog.json) pins the source revisions and file prefixes. The [dataset guide](../docs/data.html) describes each corpus. Commit only manifests, audited counts and documentation. Keep linked volumes, raw text, token IDs, prompts and weights out of Git.

| Source | Training shards | Upstream card | Terms per card |
| --- | ---: | --- | --- |
| tinystories | 4 | [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) | CDLA-Sharing-1.0 |
| books | 812 | [English-PD](https://huggingface.co/datasets/PleIAs/English-PD) | Public domain per provider |
| wiki | 41 | [English Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | CC BY-SA 3.0 / GFDL |
| edu | 14 | [FineWeb-Edu sample](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | ODC-By 1.0 |
| fineweb | 2,410 | [FineWeb-Edu full](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | ODC-By 1.0 |

Check the source cards and preserve attribution when sharing derivatives. The web sources overlap. OCR errors, repeated passages and automated text can affect model quality. The document hash split keeps identical stripped texts together within sources without official splits. It does not remove near-duplicates or screen evaluation benchmarks.

## Storage and preparation

```sh
export FORGE_DATA=/path/to/storage
python -m gpt.prepare tinystories --all
python -m gpt.prepare books --shards 1
python -m gpt.prepare wiki --shards 1
python -m gpt.prepare edu --shards 1
```

The default root is `datasets/`. For Rust, pass `--root "$FORGE_DATA"` after `train`. The default fetches one training shard and any official validation shards. `--all` selects every shard in the named collection. Use `--discard-raw` to keep only the packed data for newly downloaded files. Completed shards can be reused when restarting preparation.

- `tokenizer.json` contains the pinned GPT-1 BPE vocabulary and merge rules.
- `raw/<source>/` holds SHA-256-checked upstream Parquet files.
- `packed/<source>/<shard>/` holds `train.bin`, `validation.bin` and a manifest with the source revision, checksums, token counts and document counts.

Each token occupies two bytes in little-endian order. Training selects starts uniformly across the chosen shards, weighted by each shard's number of valid starts. The window includes one extra target token. The first input predicts the second token, and the final input predicts the extra token. Each shard is immutable after publication. Keep the data directory fixed for reproducible runs.

### Bounded four-source experiment

Run `python -m gpt.mix` after preparing TinyStories and Wikipedia. The first English-PD and FineWeb-Edu Parquet shards require about 2.65 GB of downloads. The packer verifies their pinned checksums, caps text per document at 32,000 characters and 6,144 IDs, skips short and duplicate excerpts and holds out every third eligible document until it has 256. The remaining text supplies up to two million training IDs per source. TinyStories and Wikipedia use the first two million training IDs and existing validation partitions. We exclude the documents intersecting the historical 32 TinyStories validation windows.

The snapshot keeps the first 64 IDs of each of 256 eligible held-out documents per source, plus a separator. The benchmark splits these into 128 validation and 128 test documents. For each test document it evaluates the first 32 next-token targets. This is a bounded prefix sample. It can overrepresent titles and introductions. Cross-corpus near-duplicates are possible.

### Extended pool for paired-004

Run `python -m gpt.mix --output runs/mix-extended --budget 3000000` after preparing the bounded snapshot above. The first three million training IDs per source expand the available pool by 50%. Held-out files in the two snapshots were byte-identical. Compare them with `cmp runs/mix-balanced/packed/wiki/sample/validation.bin runs/mix-extended/packed/wiki/sample/validation.bin` and repeat for tinystories, books and edu. Report training targets separately from pool size. The shared GPT-1 BPE keeps evaluation IDs comparable across architectures.


## Books, math and logic library

The [extension manifest](extension.json) fixes 16 training shards by revision, path, byte count and SHA-256. [Browse the library](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/data.html) or inspect the [portable inventory](../docs/library.json). This is a bounded sample. The packed corpus has 174,134,748 training IDs, 237,191 training records and 2,048 separate records held out. No upstream validation or test files were fetched for this extension.

| Key | Collection | Shards | Training IDs | Terms listed by the source |
|---|---|---:|---:|---|
| openbooks | [PleIAs English-PD](https://huggingface.co/datasets/PleIAs/English-PD) | 4 | 26,042,173 | Public domain per provider |
| pg19 | [PG-19](https://github.com/google-deepmind/pg19) via [FLA](https://huggingface.co/datasets/fla-hub/pg19) | 2 | 17,518,179 | [Project Gutenberg terms](https://www.gutenberg.org/policy/license.html). Check the work and jurisdiction |
| finemath | [FineMath 4+](https://huggingface.co/datasets/HuggingFaceTB/finemath) | 4 | 64,388,393 | ODC-By 1.0 |
| openmath | [NVIDIA OpenMathInstruct-2](https://huggingface.co/datasets/nvidia/OpenMathInstruct-2) | 2 | 64,011,523 | CC BY 4.0 |
| gsm8k | [OpenAI GSM8K](https://huggingface.co/datasets/openai/gsm8k) | 1 | 1,167,093 | MIT |
| arc_easy | [AI2 ARC Easy](https://huggingface.co/datasets/allenai/ai2_arc) | 1 | 126,139 | CC BY-SA 4.0 |
| arc_hard | [AI2 ARC Challenge](https://huggingface.co/datasets/allenai/ai2_arc) | 1 | 63,396 | CC BY-SA 4.0 |
| synlogic | [MiniMax SynLogic Easy](https://huggingface.co/datasets/MiniMaxAI/SynLogic) | 1 | 817,852 | MIT |

Keep the upstream licenses and attribution with derivatives. Generated solutions can be wrong. The packer reads structured text fields and never executes supplied code. It takes English-PD shards beyond the original first shard. PG-19 and English-PD can overlap by title. Other duplicated and near-duplicate passages are possible across corpora.

### Store on another drive

Use an absolute path to an existing destination directory on a mounted drive. The staging cache and mirror each need about 4.5 GB. Mirroring reserves 10 GiB of free space, verifies copies and refuses to replace changed files. The local symlink is ignored by Git. If the link already exists, reuse it.

```sh
export FORGE_LIBRARY=/path/to/existing/directory
python -m gpt.library --root runs/library --tasks --mirror "$FORGE_LIBRARY"
ln -s "$FORGE_LIBRARY" datasets/extended
(cd datasets/extended && shasum -a 256 -c SHA256SUMS)
```

Open `datasets/extended/index.html` offline. The raw Parquet files, packed data, task tensors, tokenizer, checksums and per-source manifests stay on the drive. Use `--sources gsm8k arc_easy` for a smaller partial cache. OpenMath packing also needs the GSM8K training shard for deduplication. The full index requires all the sources.

The ordinary trainer reads a source’s entire validation file. The extension stores test records in the second half of those files. Use [the combined directory](#train-on-all-13-sources) for ordinary training or use the paired protocol in [BENCHMARKS.md](../BENCHMARKS.md) to split them before evaluating.

The [held-out audit](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/holdouts.html) found that separate documents sometimes shared an exact 33-token sequence. Use the [frozen row list](../docs/studies/window-audit-001/report.json) for the screened 12-source evaluation. It excludes matches anywhere in the checked training and validation material and retains a single occurrence within the test set. Keep validation and test records separate when repacking new material.

### How the extension is packed

1. Verify all files against the pinned hashes. Read batches in round-robin order across shards. Collapse whitespace, group exact duplicates by case-folded text or question, and exclude normalized GSM8K training questions from OpenMath. Counts in the inventory combine repeat and exclusion matches.
2. Books use a passage of at most 36,000 characters starting one fifth into the text when there is room. Retain up to 8,192 IDs per book and 2,048 per other record. FineMath starts with up to 10,000 characters. Stop FineMath and OpenMath after the first round that reaches 64M training IDs. Keep complete worked answers or skip overlong pairs.
3. SynLogic uses structured English question and answer fields from Boolean expressions, web of lies, word sorting, Dyck language, object properties, spatial reasoning, time sequences and zebra puzzles. The filter excludes questions containing CJK ideographs. ARC expressions include choices, answer letter and answer text.
4. Reserve a seeded sample of 256 eligible records per source. Split it at the midpoint for the paired benchmarks. Choose a central 33-ID window for prose and FineMath and prefer the answer end for questions. If a window repeats a prior window or occurs in the sampled training pieces, try other offsets in the same record. Three OpenMath windows needed a different offset. A one-step loss on an answer suffix cannot establish problem-solving ability.

## RuleTaker supplement

The [pinned RuleTaker training split](deduction.json) comes from the [tasksource mirror](https://huggingface.co/datasets/tasksource/ruletaker) of [Clark, Tafjord and Richardson’s data](https://github.com/allenai/ruletaker). The mirror lists Apache-2.0. Only the training file is used. Its original development and test files stay outside the library.

```sh
mkdir -p "$FORGE_LIBRARY/deduction"
python -m gpt.deduction --root runs/rules --mirror "$FORGE_LIBRARY/deduction"
(cd datasets/extended/deduction && shasum -a 256 -c SHA256SUMS)
```

Use the same mounted library and symlink as above. The nine supplement files use a separate directory and receipt. The two inventories cover 69 files and 4,549,237,476 bytes. The records add 40,173,531 training tokens outside the eight-source extension, for **214,308,279** new training tokens overall.

We group normalized facts and rules by sorted sentence set. Case, whitespace and sentence order do not affect assignment. Two percent of hash buckets go to validation and two percent to testing. One theory and claim appear together at most once. Conflicting labels abort preparation. We retain the original language of the first instance. Out of 480,152 rows, 139,420 repeat a theory and claim. The three resulting splits contain 41,923, 859 and 930 distinct theories.

| Context length | Complete training prompts | Share of 326,883 |
|---:|---:|---:|
| 32 | 3,045 | 0.93% |
| 128 | 200,952 | 61.48% |
| 256 | 326,703 | 99.94% |
| 512 | 326,883 | 100% |

Counts include the facts, claim and question prefix before predicting the answer. Windowed language-model training can still sample partial examples. Use [GPT-1 Mini 256](../configs/gpt1-256.json) or [GPT-2 Mini 256](../configs/gpt2-256.json) for a longer context from scratch. A longer context changes the positional table shape. Avoid loading the 32-token weights directly with these recipes. See the [split receipt](../docs/deduction.json).


## Proof steps

Build a separate teaching stream from the verified RuleTaker training shard. Use the local copy from the preceding step or set the source to `datasets/extended/deduction`. Leave the existing library mounted.

```sh
mkdir -p "$FORGE_LIBRARY/proofs"
python -m gpt.proof_data --source runs/rules --output runs/proofs --mirror "$FORGE_LIBRARY/proofs"
(cd datasets/extended/proofs && shasum -a 256 -c SHA256SUMS)
python -m gpt.train --config configs/gpt2-256.json --threads 1 --seed 73 --root datasets/extended/proofs --sources proofs --step-seed 73 --steps 50 --eval-windows 4 --metrics --output runs/proofs-python
source rust/env.sh
rust/target/debug/transformer-forge --config configs/gpt2-256.json --threads 1 --seed 73 train --root datasets/extended/proofs --sources proofs --step-seed 73 --steps 50 --eval-windows 4 --metrics --output runs/proofs-rust
```

Open `datasets/extended/proofs/index.html` on the mounted library. The source is [RuleTaker](https://huggingface.co/datasets/tasksource/ruletaker) under the terms listed on its card. This derivative contains local training and validation examples only. The [manifest](../docs/proofs.json) includes the script checksums, exclusions and split counts. The builders refuse to replace changed artifacts.

| Split | Unique theories | With deductions | Derived steps | Tokens | Fit at 256 |
|---|---:|---:|---:|---:|---:|
| Training | 41,923 | 32,601 | 121,548 | 5,618,580 | 27,575 |
| Validation | 859 | 652 | 2,384 | 110,216 | 554 |

- Read only the theory column. Normalize sentence order for the split, preserve the first occurrence for the text and exclude all test theories. No question or answer is used to construct a derivation.
- Follow the [task semantics in sections 3.3–3.4](https://www.ijcai.org/proceedings/2020/0537.pdf). Substitute named entities, apply rules to closure and retain a derivation for every newly supported conclusion. Evidence that must hold and evidence that might hold must agree before we use a negative condition. Every written step has its premises checked.
- Exclude 37 unresolved or inconsistent training theories and 9,285 that yield no new steps. The height in the manifest counts dependencies in the chosen derivation, which can differ from a shortest proof.
- Count the 5.62M training tokens separately. They reuse theories already present in the main 13-source library. The two examples above are quick starts. For a controlled comparison supply the same initial safetensors file to both with `--weights`.

## Train on all 13 sources

[Choose sources and build a command](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/data.html#combined) · [Combined inventory](../docs/combined.json) · [Core hashes](core-snapshot.json)

Prepare TinyStories and Wikipedia with the original recipe, then prepare the extension and RuleTaker as above. Use the same mounted library for both. Build the bounded four-source snapshot once. If you already have this snapshot, reuse it.

```sh
python -m gpt.mix --output runs/mix-extended --budget 3000000
python -m gpt.link_data --add-base runs/mix-extended
(cd datasets/extended/core && shasum -a 256 -c SHA256SUMS)
```

The last four samples add 12,000,000 IDs from TinyStories, Wikipedia, the original English-PD shard and FineWeb-Edu. The three directories on the drive hold 82 inventory files, including the checksum lists. They use 4,573,308,259 bytes in the verified snapshot, excluding filesystem metadata.

- **On the drive**, keep the extension under the library root, RuleTaker under `deduction/` and the smaller four-source samples under `core/`. Their three checksum lists are independent. The original files remain unchanged.
- **In the checkout**, open `datasets/combined/index.html`. The command links 13 training binaries and stores a local manifest and validation file per source. It verifies the tokenizer, source revisions, sizes and checksums. The local inventory lists 226,308,279 training IDs from 582,288 records. A token count measures available data. The number of updates controls how much the model sees.
- **For evaluation**, the first half of each 256-record holdout supplies 128 validation records per source. RuleTaker contributes 6,362 validation claims grouped by theory. That makes 7,898 validation records. There are no test files in the linked directory. Use the original benchmark recipe for its fixed scoring windows.
- **On a second computer**, link the existing mounted library at `datasets/extended` and run `python -m gpt.link_data`. Keep the drive mounted during training. Use a fresh `--output` directory to rebuild the links. Existing outputs are never replaced.

Run from the repository root, with the environment active and the Rust binary built. Both commands below sample the same three sources. Change the space-separated keys after `--sources` to include others. The source picker lists all 13 keys.

```sh
python -m gpt.train --config configs/gpt2-256.json --threads 1 --seed 73 --root datasets/combined --sources pg19 finemath ruletaker --step-seed 73 --steps 50 --micro-batch 1 --eval-windows 4 --metrics --output runs/combined-gpt2-python
source rust/env.sh
rust/target/debug/transformer-forge --config configs/gpt2-256.json --threads 1 --seed 73 train --root datasets/combined --sources pg19 finemath ruletaker --step-seed 73 --steps 50 --micro-batch 1 --eval-windows 4 --metrics --output runs/combined-gpt2-rust
```

These examples initialize independently. To compare implementations, use the same initial weights with `--weights` and follow [the paired protocol](../BENCHMARKS.md). For a shard with N tokens the sampler has N − 256 possible starts. Sampling across all starts favors large sources. Small sources such as ARC contribute few examples at that weighting.

## Add the proof steps to a mixed run

The [training command builder](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/data.html#combined) supports Python, Rust, CPU and Apple MPS. Complete the 13-source setup and the proof-step preparation first. This command creates a second directory. It leaves the original inventory and training files in place.

```sh
python -m gpt.link_data --include-proofs
python -m gpt.train --config configs/gpt2-256.json --device cpu --threads 1 --seed 73 --root datasets/with-proofs --sources pg19 openbooks finemath gsm8k synlogic ruletaker proofs --step-seed 73 --steps 50 --micro-batch 1 --eval-windows 4 --metrics --output runs/lesson-python
source rust/env.sh
rust/target/debug/transformer-forge --config configs/gpt2-256.json --device cpu --threads 1 --seed 73 train --root datasets/with-proofs --sources pg19 openbooks finemath gsm8k synlogic ruletaker proofs --step-seed 73 --steps 50 --micro-batch 1 --eval-windows 4 --metrics --output runs/lesson-rust
```

Open `datasets/with-proofs/index.html` locally. The directory contains 14 streams with 231,926,859 training tokens and 614,889 records. Of those, 5,618,580 tokens in 32,601 records are a second representation of RuleTaker theories. That leaves 226,308,279 training tokens across the original 13 streams. The four checksum lists on the mounted library cover 92 files and 4,614,316,845 bytes in this snapshot, including manifests, indexes and prepared data. Count unique data separately from derived text.

Choose `--device mps` on an MPS-capable Mac. These 256-token examples process one sequence per step and initialize from scratch. The [training speed comparison](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/devices.html) uses different settings, including a shared initialization and an effective batch of 16 shorter windows. Do not transfer speed ratios between workloads.

### Verify the mounted teaching snapshot

The [read-only verifier](../gpt/verify_library.py) checks the exact 13-source and extended 14-stream archives used for these lessons. It only opens the four pinned checksum lists and the files named by them. All other directories on the volume stay out of scope. With both local training folders already linked, run the following from the project root with Python 3.11 or newer.

```sh
python -S -m gpt.verify_library --links datasets/combined datasets/with-proofs
```

On a second computer, use `python -S -m gpt.verify_library --root /path/to/library` before linking the datasets. The full check reads 4,614,316,845 bytes. It expects 88 data and index files plus the four checksum lists. The optional `--quick` mode checks the lists, existence and aggregate byte counts. It cannot rule out a same-size substitution. With `--links`, both modes also verify each local inventory, training link destination, linked file size, manifest and local validation digest. Independent lesson bundles have their own checksum lists.

These checks apply to the recorded snapshot. An independently rebuilt library can have different metadata. Keep a new snapshot separate, review the changes and repeat the overlap scan before comparing results.

### Replay small batches from a slow drive

[Load this lesson in the command builder](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/data.html?lesson=balanced-56#combined). Pick the implementation and model. Each family gets its own starting checkpoint. The same seed alone can produce different weights in different frameworks, so both trainers load the same SafeTensors file.

The **Balance streams and replay** setting in the [command builder](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/data.html#combined) prevents a small collection from disappearing in a short run. The following plan fits in 144,080 bytes. Each of the 14 streams contributes four training windows and one validation window. Its 56 updates cover 14,336 prediction targets. Use this to check the training pipeline. The small budget will not teach a useful language model from scratch.

```sh
python -m gpt.pack_windows --config configs/gpt2-256.json --root datasets/with-proofs \
  --sources tinystories wiki books edu gsm8k arc_easy arc_hard synlogic finemath pg19 openmath openbooks ruletaker proofs \
  --step-seed 73 --balanced --steps 56 --eval-windows 14 --output runs/lesson-balanced
python -m gpt.initial_weights --config configs/gpt2-256.json --seed 73 --output runs/initial-gpt2-256-73.safetensors
python -m gpt.train --config configs/gpt2-256.json --threads 1 --seed 73 --weights runs/initial-gpt2-256-73.safetensors \
  --batch-plan runs/lesson-balanced/windows.safetensors --step-seed 73 --steps 56 \
  --eval-every 14 --eval-windows 14 --micro-batch 1 --metrics --output runs/replay-python
source rust/env.sh
rust/target/debug/transformer-forge --config configs/gpt2-256.json --threads 1 --seed 73 --weights runs/initial-gpt2-256-73.safetensors train \
  --batch-plan runs/lesson-balanced/windows.safetensors --step-seed 73 --steps 56 \
  --eval-every 14 --eval-windows 14 --micro-batch 1 --metrics --output runs/replay-rust
```

- The first command scans each required packed file in order and verifies its digest while extracting the requested windows. The drive can be disconnected after this command finishes. The two training commands read the local plan. All token IDs and the counts and hashes in the local manifest stay under `runs/`.
- The second command creates a seeded CPU initialization. It checks any existing file against the expected bytes. Both trainers load it before applying the same per-update seeds. For the offline guide, add `--weights runs/initial-gpt2-256-73.safetensors` just after the config path in both commands. Use the corresponding GPT-1 configuration and filename when switching families.
- With `--balanced`, assign whole rounds across the streams. A partial final round favors the first streams listed. Shuffle the training slots with the recorded seed. Smaller datasets can repeat more often. Start with an exact multiple of the stream count when comparing subjects.
- Omit `--balanced` for sampling proportional to the number of available window starts. This reproduces the sampled windows for the same step seed and a single microbatch per update. Replaying windows can affect dropout randomness because the trainer no longer draws window indices. Match initial weights and use a common plan for both engines.
- The plan is reusable across models with the same context, vocabulary and batch size. The command verifies a matching existing plan and refuses to overwrite one with different settings. Treat these files as private training data. Do not add them to Git or upload them as model weights.

### Offline lesson

After creating the balanced plan above, bundle the 56 updates, the inventory, a checksum list and a self-contained HTML guide. The optional mirror writes under `lessons/balanced-56` on the mounted training drive. It checks each file and refuses to replace differing content.

```sh
python -m gpt.lesson --output runs/balanced-56 --mirror datasets/extended
(cd datasets/extended/lessons/balanced-56 && shasum -a 256 -c SHA256SUMS)
```

Open `datasets/extended/lessons/balanced-56/index.html` to choose GPT-1 or GPT-2 and Python or Rust. The guide links to each source manifest on the drive. The five files add 171,307 bytes to this snapshot. The balanced plan already contains the selected windows, so a second machine can copy the verified plan locally and run with the project and its dependencies. Keep token data private. The browser playground uses the separate, trained checkpoints.

### Keep a whole task in view

[Inspect all 14 length profiles](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/records.html) · [Build a whole-record command](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/data.html?lesson=whole-56#combined) · [Compare the results](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/sampling.html?comparison=whole#quality)

In 84 balanced draws from the seven task streams, only 45 included a complete record. Moving 39 starts to the nearest valid position brought coverage to 84 of 84. The other 129 training windows across the three seeds stayed fixed. There are still partial neighboring records. A 256-token context favors shorter problems, and a complete record can contain an incomplete explanation.

```sh
python -m gpt.checked_plans --output runs/whole-plans
python -S -m gpt.checked_plans
python -m gpt.study_bundle --output runs/offline-scoring --plans runs/whole-plans --evaluation runs/paired-006 --archive --mirror datasets/extended
(cd datasets/extended/lessons/scoring-002-archive && shasum -a 256 -c SHA256SUMS)
```

The first command uses the linked library once to produce three 144,080-byte plans. It verifies their digests against the [published profiles](../docs/studies/coverage-001/report.json). An existing plan folder is checked in place. The second command needs only the repository, Python and the plans.

Open `runs/offline-scoring/index.html`, or unpack `lessons/scoring-002-archive/transformer-forge.zip` from the drive and open `transformer-forge/index.html`. The archive contains the searchable lessons and failures, four interactive reports, CSV and JSONL measurements and the model, runtime, seed and device selectors. The [scoring study](../BENCHMARKS.md#timing-frozen-checkpoint-evaluation) compares 96 and 1,421 windows with frozen weights. The ZIP has its own checksum. Its `SHA256SUMS` inside the folder covers every bundled file except the checksum list itself.

The earlier `lessons/sampling-001/index.html` snapshot on the drive keeps its original notes and three reports. Leaving out `--archive` writes the new edition directly under `lessons/scoring-002` when mirroring. Choose a new local output path for reruns. The mirror will refuse to replace changed files.

To run one lesson on a second machine, copy its `whole-plans` folder under `runs/` in the checkout. Use the commands shown in the offline guide. Both implementations load the same initial tensors and seed-specific plan. The optional `--evaluation` flag copies only 14 verified tensors into a separate `evaluation` folder. See the [benchmark protocol](../BENCHMARKS.md#three-ways-to-spend-56-updates) to repeat the full study with these inputs. Omit the flag if you only need to train.

**If a transfer stops**, keep the local folder and use `python -m gpt.study_bundle --resume runs/offline-scoring-archive --mirror datasets/extended`. For an expanded copy, pass the original expanded folder instead. The check verifies the local files, compares the destination manifest and skips identical files. It stops if an existing file differs. After the transfer, rerun the checksum command on the drive. A manifest by itself does not prove that every file arrived.

Keep bundles containing plans or evaluation inputs private. To make a portable copy of just the reports, omit `--plans`, `--evaluation` and `--mirror` and choose a fresh output path. The reports need no web server. External references, the online command builder and checkpoint downloads require internet access.

## Expansion integrity

[Explore the packed groups](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/data.html#next-steps) · [Inspect the source lock](../docs/mix-10b.json) · [Compare file checks](../docs/research/expansion-checks.json) · [Review the split hashes](../docs/research/packed.json)

The December 29 inventory covers 99 shards across nine sources. It holds **900,000,000 training IDs**, 36,864 validation IDs and 36,864 test IDs. This is 9% of the 10B target. The 96 pinned input files occupy 42,756,335,599 bytes before processing. A raw file, a packed shard and a training batch count three different things. Some sources overlap the smaller 13-stream library. Never add their totals or count these IDs as already trained.

### Screen longer contexts

[Inspect all offsets](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/context-screen.html) · [Method](../CONTEXT_SCREEN.md) · [Decision intervals](../docs/studies/context-screen-001/decisions.json)

The screen checks the 4,096-token test and validation files of group 000 against the actual moment-study plans and their held-out panels. Of the 30,534 legal test starts, 1,119 matched expanded validation, including 368 that matched planned training too. All 1,013 logic starts were blocked. We retained 124 centered windows with no repeated 29-token span across windows. The remaining training pool and earlier pretraining material still require separate checks.

Run `python -S -m gpt.context_report` for the public replay. To verify exact matches, restore the earlier private plans and run the paired workers from the protocol. Never treat a file checksum as a split-overlap test.

### Reproduce the inventory

Run from the repository root with Python 3.11 or later. The two offline checks read only the public files. They verify the recorded counts, change from the [December 27 inventory](../docs/research/packed-20261227.json), plan and tokenizer pins, source receipts and recovery evidence. They cannot inspect a remote copy of your data.

```bash
python -S -m gpt.expansion_audit
python -S -m gpt.expansion_checks
```

To read an existing mirror, set `root` to its expansion directory. It contains `raw/<source>/`, `packed/forge/<group>-<source>/` and `tokenizer.json`. Each source directory uses filenames from the locked revision. Choose new output paths for every attempt and leave the input tree unchanged during a scan. The full local checks read about 45 GB. They publish no text or token sequences.

```bash
root=datasets/extended/forge-10b
python -m gpt.expansion_audit --root "$root" --output runs/packed-check.json
python -S -m gpt.expansion_sources --root "$root" --output runs/source-check.jsonl
```

The packed scan checks contiguous indices per source, manifest membership, tokenizer, expected little-endian uint16 lengths, vocabulary range and each split’s SHA-256. The separate source scan hashes files against their pinned revisions. Inspect each status in the JSONL. A matching length alone cannot establish integrity. The 34 earlier shards match their recorded counts. The older inventory did not recompute their content hashes.

### What failed and how to recover

- The first packed scan stopped on an empty `010-reasoning/train.bin`. Its manifest expected 3,500,000 IDs or 7,000,000 bytes. Replaying the first locked Reasoning Gym file reproduced all 13 split hashes through group 11. We preserved the empty file, restored the matching replacement and reread every split. The cause of the empty file is unknown.
- The first source scan found nine `.part` names. Seven complete files already matched their pinned hashes. Two FineWeb-Edu files were short. We staged their missing ranges separately, checked the entire files against the lock and rechecked them under the final names. The verification log retains both attempts.
- `python -S -m gpt.expansion_fetch --root "$root" --source web --index 2` only inspects local data. Add `--fetch` to resume into a separate staging file, or also `--fresh` to avoid reusing the old prefix. Use `--install` only to place a fully verified file at an absent destination. Stop other writers first. Recheck affected entries with `gpt.expansion_sources --only web/2 web/5` and the same root and a fresh output path.
- For this specific zero-byte failure, `python -m gpt.expansion_replay --root "$root" --index 10 --output runs/recovery` stages a matching file and a receipt outside the source tree. It refuses a healthy destination. Preserve the faulty input and compare the new digest with the original manifest before replacement.

### Before training

Check source licenses and individual code file terms. Audit document boundaries, duplicated passages across collections and overlap with evaluation tasks. Matching hashes establish file identity only. Retain the original evaluation windows and compare nested training pools at equal draws, separately from measuring the effect of a longer run.

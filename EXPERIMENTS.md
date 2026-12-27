# Transformer Forge experiment sequence

Start with the [worked comparison](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/workshop.html#evidence) for a source-by-source reading. The [research index](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/references.html#bibliography) links the methods to the code and the [measurement protocol](BENCHMARKS.md) defines each metric.

Run these from the root after installing the benchmark requirements and sourcing `rust/env.sh`. Use fresh output IDs. Each paired suite retains the original logs and test IDs locally. Only publish reviewed summaries, configs and measurements. All reported model choices use validation, including when test rankings disagree.

## 1 · GPT-1 Mini continued training

Use the [bounded data recipe](datasets/README.md) and the [four-source protocol](BENCHMARKS.md). Evaluate the same frozen TinyStories parent after creating the suite.

```sh
python -m gpt.parent_eval runs/paired-002
python -m gpt.report runs/paired-002
```

The initial checkpoint saw 1,280,000 TinyStories targets. The continuation adds 256,000 targets sampled from an eight-million-token pool. A single seed cannot establish that the higher learning rate is generally better. The two-source results from paired-001 use different documents.

## 2 · GPT-1 Mini controlled variants

```sh
python -m gpt.benchmark --root runs/mix-balanced --config configs/gpt1-variants.json --output runs/paired-003
python -m gpt.report runs/paired-003
```

Each variant starts independently from the same four-source weights, with a fresh optimizer and 400 steps. Compare adjacent rows. Re-seeding each step keeps sample indices aligned when added passes consume additional dropout randomness. A single microbatch fills each update.

| Stage | One change from previous | Measurement |
| --- | --- | --- |
| Control | Continue training the selected checkpoint | Language loss and accuracy |
| Rotary | Replace the learned position input with [RoPE](https://arxiv.org/abs/2104.09864) on query/key pairs | Position sensitivity at the same 32-token context |
| Loop | Apply the two shared decoder blocks twice | Quality vs additional latency at fixed parameter count |
| Ordering | Replace the first quarter of each training stream with repeated, balanced comparison examples | Both-direction accuracy and language forgetting |

The stored position matrix stays in rotary checkpoints for compatibility but is inactive. The loop is a small shared-weight experiment inspired by [recurrent depth](https://arxiv.org/abs/2502.05171). It does not reproduce that paper’s training algorithm. Equal update counts do not equalize compute.

The ordering probe tests whether the model rates “yes” above “no” for two facts such as A taller than B and B taller than C. We test both A versus C and C versus A. Half the pairs reverse fact order. Synthetic training uses 18 letters and the probe uses the remaining eight. The 256 questions share 128 premises, so treat paired accuracy as the stronger diagnostic. Template shortcuts are possible. The probe does not measure open-ended reasoning.

Playground support for experimental native variants uses explicit local paths, for example `python -m gpt.playground runs/paired-003/loop-rust`. The browser supports the published learned-position and rotary checkpoints. For the looped models, use the native server.

## 3 · Fresh GPT-1 to GPT-2 Mini

[Open the report](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/benchmarks.html?experiment=paired-004) · [Architecture](docs/assets/gpt2.svg) · [GPT-2 paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)

```sh
python -m gpt.mix --output runs/mix-extended --budget 3000000
python -m gpt.benchmark --root runs/mix-extended --config configs/gpt2-variants.json --output runs/paired-004
python -m gpt.report runs/paired-004
rust/target/debug/benchmark-report --experiment paired-004 --view compare --output runs/paired-004/compare.html
```

Each row starts from scratch at seed 73. The training pool grows to 12 million IDs, three million per source. Every backend sees 400 batches of four 32-token windows, or 51,200 targets. The test split stays fixed. Use the fresh post-norm row for comparisons. The 003 runs already had 12,000 updates before their first measurement.

| Row | Change since the row above |
| --- | --- |
| postnorm | Fresh GPT-1 control, 2,692,608 parameters |
| prenorm | Normalize before attention and MLP, then once before readout. The final 64 gains and 64 biases bring the total to 2,692,736. |
| control | GPT-2 Mini. Scale each residual output projection by 1/√(2 × layers) at initialization, reducing the standard deviation from 0.02 to 0.01. |
| rotary | Replace the learned position input with rotary queries and keys. |
| loop | Repeat the complete stack with shared weights before the final norm. |
| ordering | Add the same synthetic training intervention as in 003. |

Python constructs one initial state per normalization and scaling choice and shares it with Rust. See `metadata.starts` for the individual hashes and parameter counts. The four stages starting with control share one initial state. GPT-2 Mini keeps GPT-1 BPE and the short context to preserve matched targets. It cannot load original GPT-2 weights. The native and browser demos support the learned-position control and the rotary models. The 400-step budget is an architecture exercise and is insufficient for useful free-form answers.

## 4 · Books, math and logic

[Review the screened results](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/holdouts.html) · [Recompute from the public logs](BENCHMARKS.md#held-out-window-review)

We found 115 repeated or overlapping test rows. The original figures below document the selection. With the same weights and 1,421 screened windows, GPT-1 top-1 accuracy rose from 13.16% on four sources to 18.70% on twelve. GPT-2 rose from 8.59% to 12.20%. The 95% paired intervals for the loss changes span −0.699 to −0.653 and −0.664 to −0.620 nats respectively. They describe resampling of test rows within sources at fixed weights.

[Compare the original mixtures](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/mixtures.html) · [GPT-1 results](docs/experiments/paired-005/report.json) · [GPT-2 results](docs/experiments/paired-006/report.json) · [Commands](BENCHMARKS.md#twelve-source-mixtures)

**Question.** Under a fixed training budget, does replacing some of four familiar sources help on new ones? Each family has one parent. GPT-1 starts after 12,000 earlier updates and GPT-2 rotary after 400. Both trainers receive the same starting tensors at every stage, restart Adam, and sample the same 6,400 windows. These stages are separate experiments. Do not continue training from one row into the next.

| Replace part of the original data | GPT-1 validation | GPT-2 validation | GPT-1 test top 1 | GPT-2 test top 1 |
|---|---:|---:|---:|---:|
| Keep original four | 6.269 | 6.690 | 13.46% | 8.66% |
| Add books | 6.271 | 6.687 | 13.29% | 8.40% |
| Add math | 5.772 | 6.171 | 17.29% | 10.62% |
| Add science and logic | 5.589 | 6.053 | 18.78% | 12.43% |

Values agree at the displayed precision in Python and Rust. The 12-source validation winners trade a small loss on the original material for larger gains on math and science. Uncertainty bands resample the same held-out records in both conditions. One training seed cannot tell us how much the results vary across initializations.

**Did reasoning transfer?** Freeze the selected weights. Score both answer logits on the same 1,024 questions. GPT-1 scored 50.00% and GPT-2 scored 49.61%. This is why the next experiments measure correct answers directly. RuleTaker and its derived traces are available separately. They were excluded from these 12-source training runs.

## 5 · Controlled reasoning tests

The following are task-specific studies on the small GPT-2 architecture. Each changes the readout, input representation or supervised examples. Their scores do not describe the text-completion checkpoints.

| Study | What to inspect | Main observation |
|---|---|---|
| [Ordering](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/decisions.html) | Rename the characters, then reverse the order of the facts | The four familiar strings scored 100%. Reversing the premises dropped accuracy to 0%. Varying training order removed that narrow failure on the two seen formats. |
| [RuleTaker](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/rules.html) | Increase context and count the complete theories that fit | More context alone left accuracy at 50%. A separate grammar-based interpreter serves as a reference. |
| [Proof steps](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/proofs.html) | Remove a required fact or add unrelated information | A model that solved the clean examples fell to 50% with a distractor. Training with distractors helped on this small set of templates. |
| [Arithmetic](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/arithmetic.html) | Compare sums, then test larger addends | Explicit numerical features help in range. Larger values still expose errors. Matching Adam operations removed discrepancies between backends. |

Keep the number of distinct templates, answer balance and model calls beside each score. Swapping two unequal sums lets one infer the second answer by negating the first. That shortcut uses a known relationship between the questions.

## 6 · Where performance changes

1. [Decode](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/speed.html) with a full prefix, then enable caching, batching and both. Compare every greedy token. When the context slides, the cache is rebuilt to preserve the original calculation.
2. [Train a constrained answer task](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/decisions.html#active-cost) with the full token table, then retain only active rows during optimization. Check the restored full state against the full-table control. This cannot replace the full decoder vocabulary during free text generation.
3. [Compare devices](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/devices.html) with the same private windows, initial tensors, 16 sequences per step and 56 updates. Vary the microbatch first, then the device at fixed microbatch. Read every validation result back on CPU. Report wall time, CPU time and process memory separately.
4. [Replay a lesson](datasets/README.md#offline-lesson) at context 256. This 56-step introductory exercise uses one sequence per update. The device study uses context 32 and 16 sequences per update. Their timings describe different workloads.

### Reading the device results

All 48 runs completed 56 updates. Combined worker time was 43m 41s. Timed throughput excludes the first eight steps. Compare each row across devices with the same batch and microbatch of 16. All rates are median training targets per second over three trials. The CPU used one software thread.

| Model and implementation | CPU | Apple GPU | GPU / CPU | GPU trial range |
|---|---:|---:|---:|---:|
| GPT-1 · Python | 532 | 8,357 | 15.70× | 4,471–10,405 |
| GPT-1 · Rust | 809 | 8,584 | 10.61× | 6,616–13,564 |
| GPT-2 · Python | 494 | 6,944 | 14.06× | 2,632–8,830 |
| GPT-2 · Rust | 460 | 6,281 | 13.65× | 6,099–6,980 |

Validation rescoring on CPU differed from the worker loss by at most 0.00000345 nats per token. The M5 Pro was shared and CPU load varied. In particular, small microbatches could lose the GPU advantage. At a microbatch of four the GPT-2 Python median was 811 targets/s on GPU and 939 on CPU. Compare the individual trials and the per-source scores in the [interactive study](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/devices.html).

# Transformer Forge experiment sequence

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

Playground support for experimental native variants uses explicit local paths, for example `python -m gpt.playground runs/paired-003/loop-rust`. The browser-only sampler supports the original two-block learned-position architecture.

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

Python constructs one initial state per normalization and scaling choice and shares it with Rust. See `metadata.starts` for the individual hashes and parameter counts. The four stages starting with control share one initial state. GPT-2 Mini keeps GPT-1 BPE and the short context to preserve matched targets. It cannot load original GPT-2 weights. The native and browser demos use the standard learned-position control. The 400-step budget is an architecture exercise and is insufficient for useful free-form answers.

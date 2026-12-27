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

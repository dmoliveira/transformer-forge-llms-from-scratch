# Transformer Forge

Build transformer language models from scratch in Python and PyTorch. Start with a GPT-1-inspired decoder that learns to predict the next byte. The code implements attention, masking, residual connections and sampling directly. PyTorch supplies tensors, gradients, basic layers and the optimizer.

## Run the first lesson

From the repository root, use Python 3.12 and [uv](https://docs.astral.sh/uv/). Training runs on CPU with a generated dataset and random initial weights.

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
python -m unittest -v
python train.py
python generate.py "Mira found a" --temperature 0.6
```

Training writes `tiny-gpt.pt` in the current directory, replacing the previous checkpoint. That file stays local. Sampling can produce different continuations on each run.

[Lesson 1 — From bytes to a GPT-style language model](lesson-01.md) walks through the math, a small example and experiments.

| File | What to study |
| --- | --- |
| [model.py](model.py) | Token and position embeddings, causal attention, decoder blocks and generation |
| [train.py](train.py) | Corpus, held-out examples, shifted targets, cross-entropy and gradient updates |
| [generate.py](generate.py) | Loading trained weights and sampling a continuation |
| [test_model.py](test_model.py) | Shape, causality, gradients and generation past the context limit |

## First run

On an Apple Silicon CPU with Python 3.12 and PyTorch 2.16, the 119,424-parameter model reached the following losses on a fixed sample of held-out windows. The unit is nats per byte.

| Updates | 0 | 100 | 200 | 400 | 800 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation loss | 5.566 | 1.655 | 0.927 | 0.303 | 0.241 |

The prompt `Ada found a` produced `Ada found a map in the market.` The same sample later included `Noah found a ring in the cor.` The model learns a narrow sentence pattern and can still invent spellings. The measured loss applies to this synthetic task.

## Where to go next

1. Train a bigram baseline, where only the current byte predicts the next one. Compare validation loss on the same windows.
2. Replace the generated sentences with a longer text you have permission to use. Compare training and validation curves.
3. Learn byte pair encoding (BPE) from the training split. Measure how many tokens each sentence uses.
4. Add dropout, a learning rate schedule and longer contexts. Change one setting per run.
5. Fine-tune the pretrained decoder for a small classification task and compare it with a randomly initialized model.

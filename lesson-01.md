# Lesson 1 · Predicting the next byte

GPT-1 is a good starting point for learning the decoder architecture. Its training recipe has two stages. First, predict the next token in ordinary text. Then adapt the model to a labeled task such as classification. This lesson implements the first stage at a scale that lets you inspect every operation.

Watch [one prediction in 48 seconds](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/workshop.html) before starting. The animation uses one word per token so the calculation fits on screen. This first program uses bytes. The later GPT models use subwords.

## What we kept from GPT-1

Both models use learned token and position embeddings, masked self-attention, residual connections, layer normalization after each residual addition, and a feed-forward network with GELU. The original implementation also shares embedding weights with the language model output. See [the paper, sections 3–4](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) and [the original training code](https://github.com/openai/finetune-transformer-lm/blob/master/train.py).

| Setting | GPT-1 (2018) | Byte lesson in this repository |
| --- | --- | --- |
| Training text | BooksCorpus | 512 generated sentences |
| Tokenization | BPE with 40,000 merges | UTF-8 bytes, 256 possible IDs |
| Maximum context | 512 tokens | 48 bytes |
| Decoder blocks | 12 | 2 |
| Hidden width | 768 | 64 |
| Heads per block | 12 | 4 |
| Feed-forward width | 3,072 | 256 |
| Optimization | Adam, warmup and cosine decay | AdamW, constant learning rate |
| Dropout | 0.1 | Omitted |

## 1. Turn a sentence into a prediction task

Read `corpus` and `batch` in [train.py](train.py). The corpus combines eight names, eight objects and eight places. It shuffles the 512 distinct sentences and holds out whole sentences before drawing windows. This lets the model see familiar words in new combinations.

UTF-8 represents each ASCII character with one byte. For example, `Ada!` gives four byte IDs. A training window uses the first three as inputs and the last three as targets.

| Position | Input | Target | Visible text |
| --- | --- | --- | --- |
| 0 | A (65) | d (100) | A |
| 1 | d (100) | a (97) | Ad |
| 2 | a (97) | ! (33) | Ada |

The model learns all three predictions in one pass. With a real batch, the code reads 49 bytes per window and produces 48 input-target pairs. A character such as `é` takes two bytes, so the model can encounter a partial character.

**Try it.** For the three bytes in `Aé`, how many input–target pairs fit in one window?

<details><summary>Check your answer</summary>

There are two. The bytes are 65, 195 and 169. The first target is 195 and the second is 169. A token boundary can fall inside a character.

</details>

## 2. Represent each position

In [model.py](model.py), `TinyGPT.forward` looks up a 64-number vector for each byte and adds a learned vector for its position. The two occurrences of `a` in `Ada found a` start with the same token vector and different position vectors. A batch of 16 windows has shape `[16, 48, 64]`.

## 3. Let earlier bytes influence later predictions

Each head learns three projections of the input. A **query** describes what a position is looking for. A **key** describes what a position offers for matching. A **value** carries the information to mix into the result.

With four heads, each query, key and value has 16 channels. The query-key dot product gives a score for each pair of positions. Dividing by √16 keeps the scores on a manageable scale. A triangular mask sets future scores to negative infinity before softmax.

For a three-byte input, the visible positions are

```text
           Key
           A   d   a
Query A    ✓   ·   ·
      d    ✓   ✓   ·
      a    ✓   ✓   ✓
```

Suppose the second row has scaled scores `[0, 1, 2]`. Masking changes it to `[0, 1, −∞]`. Softmax gives approximately `[0.27, 0.73, 0]`, so the output is 27% of the first value vector plus 73% of the second. The third contributes zero. The model joins the four heads and projects the result back to width 64.

Try the [mask and value exercise](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/workshop.html#attention). Set the relative weight to 1. With visible values 2 and 6, the output of this one channel is 4. Removing the mask lets the model read the target during training.

## 4. Build a decoder block

The first residual connection adds the attention output to the input, then layer normalization rescales the channels of each position. A feed-forward network expands each position from 64 to 256 channels, applies GELU and projects back to 64. A second residual addition and normalization finish the block. Attention mixes information across positions. The feed-forward network transforms each position independently.

## 5. Learn from errors

The output layer scores all 256 possible next bytes at every position. These raw scores are called logits. Cross-entropy measures the negative log probability assigned to the correct byte, averaged across positions and examples.

If the correct byte receives probability 0.25, its loss is −ln(0.25) ≈ 1.386. A uniform guess has loss ln(256) ≈ 5.545. The first run started near that value. Backpropagation computes how each parameter affects the loss, and AdamW updates the weights. The validation windows stay fixed so each measurement uses the same examples.

## 6. Generate one byte at a time

Generation takes the last position's logits, divides them by temperature, applies softmax and samples a byte. The model appends that byte and repeats with the most recent 48 bytes. A lower temperature favors high-scoring choices. The final byte sequence is decoded as UTF-8, with replacement characters for invalid sequences.

## Experiments

Run from the project root. Each call to `train.py` replaces `tiny-gpt.pt`. Save the previous weights under a separate name first if you need them again.

1. Run `python -m unittest -v`. Temporarily replace `tril()` with `triu()` in the mask. The prefix test should fail because the model can now see later bytes. Restore the mask before training.
2. Run `python train.py --steps 100`, then `python train.py --steps 800`. Compare validation losses and check whether each generated sentence follows the template.
3. Sample the same prompt with `python generate.py "Ada found a" --temperature 0.3` and again at 1.2. Compare the spelling and variety across several runs.

## Reading sequence

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762), sections 3.1–3.5. Start with the decoder, scaled dot-product attention and multi-head attention.
- [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf), sections 3.1–3.3 and 4.1. Follow the pretraining objective, task adaptation and original settings.
- [OpenAI's GPT-1 implementation](https://github.com/openai/finetune-transformer-lm). Compare `attn`, `block` and `model` in `train.py` with the PyTorch implementation here.

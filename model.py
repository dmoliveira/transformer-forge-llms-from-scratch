"""A small decoder-only Transformer with explicit causal self-attention."""

import math

import torch
from torch import nn


class CausalAttention(nn.Module):
    def __init__(self, width, heads, context):
        super().__init__()
        if width % heads:
            raise ValueError("Each head needs the same number of channels")
        self.heads = heads
        self.head_width = width // heads
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)
        # True means the query can see this key. The diagonal includes itself.
        self.register_buffer("visible", torch.ones(context, context, dtype=torch.bool).tril())

    def forward(self, x):
        batch, time, width = x.shape

        def split_heads(tensor):
            return tensor.reshape(batch, time, self.heads, self.head_width).transpose(1, 2)

        q, k, v = map(split_heads, self.qkv(x).chunk(3, dim=-1))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_width)
        scores = scores.masked_fill(~self.visible[:time, :time], -torch.inf)
        weights = scores.softmax(dim=-1)
        mixed = weights @ v
        return self.output(mixed.transpose(1, 2).reshape(batch, time, width))


class Block(nn.Module):
    def __init__(self, width, heads, context):
        super().__init__()
        self.attention = CausalAttention(width, heads, context)
        self.norm1 = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.norm2 = nn.LayerNorm(width)

    def forward(self, x):
        x = self.norm1(x + self.attention(x))
        return self.norm2(x + self.feed_forward(x))


class TinyGPT(nn.Module):
    def __init__(self, context=48, width=64, heads=4, layers=2):
        super().__init__()
        self.context = context
        self.tokens = nn.Embedding(256, width)
        self.positions = nn.Embedding(context, width)
        self.blocks = nn.Sequential(*(Block(width, heads, context) for _ in range(layers)))
        self.readout = nn.Linear(width, 256, bias=False)
        # Small initial weights keep the first predictions close to uniform.
        for layer in self.modules():
            if isinstance(layer, (nn.Linear, nn.Embedding)):
                nn.init.normal_(layer.weight, std=0.02)
                if isinstance(layer, nn.Linear) and layer.bias is not None:
                    nn.init.zeros_(layer.bias)
        self.readout.weight = self.tokens.weight

    def forward(self, ids):
        # ids [batch, time] -> logits [batch, time, vocabulary]
        positions = torch.arange(ids.size(1), device=ids.device)
        x = self.tokens(ids) + self.positions(positions)
        return self.readout(self.blocks(x))

    @torch.no_grad()
    def generate(self, prompt, count, temperature=0.8):
        if not prompt or temperature <= 0:
            raise ValueError("Use a nonempty prompt and a positive temperature")
        ids = torch.tensor([list(prompt.encode("utf-8"))], device=self.tokens.weight.device)
        for _ in range(count):
            logits = self(ids[:, -self.context:])[:, -1, :]
            probabilities = (logits / temperature).softmax(dim=-1)
            next_id = torch.multinomial(probabilities, 1)
            ids = torch.cat((ids, next_id), dim=1)
        return bytes(ids[0].tolist()).decode("utf-8", errors="replace")

"""GPT-1 decoder with the original post-normalization order and tied readout."""

from dataclasses import dataclass
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    architecture: str
    vocab_size: int
    context: int
    layers: int
    width: int
    heads: int
    dropout: float
    peak_lr: float
    warmup: int
    batch_size: int
    epochs: int

    @classmethod
    def load(cls, path):
        config = cls(**json.loads(Path(path).read_text()))
        if config.architecture != "gpt1" or config.vocab_size != 40478:
            raise ValueError("Expected GPT-1 with the published vocabulary")
        if min(config.context, config.layers, config.width, config.heads,
               config.batch_size, config.epochs) < 1 or config.width % config.heads:
            raise ValueError("Invalid dimensions or head count")
        if not 0 <= config.dropout < 1 or config.peak_lr <= 0 or config.warmup < 0:
            raise ValueError("Invalid training schedule")
        return config


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.width
        self.heads = config.heads
        self.dropout = config.dropout
        self.qkv = nn.Linear(width, 3 * width)
        self.projection = nn.Linear(width, width)
        self.norm1 = nn.LayerNorm(width)
        self.expand = nn.Linear(width, 4 * width)
        self.contract = nn.Linear(4 * width, width)
        self.norm2 = nn.LayerNorm(width)

    def forward(self, x):
        batch, time, width = x.shape
        qkv = self.qkv(x).view(batch, time, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        p = self.dropout if self.training else 0.0
        attention = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=p)
        mixed = attention.transpose(1, 2).reshape(batch, time, width)
        x = self.norm1(x + F.dropout(self.projection(mixed), p))
        hidden = F.gelu(self.expand(x), approximate="tanh")
        return self.norm2(x + F.dropout(self.contract(hidden), p))


class GPT1(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.tokens = nn.Embedding(config.vocab_size, config.width)
        self.positions = nn.Embedding(config.context, config.width)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        for layer in self.modules():
            if isinstance(layer, (nn.Linear, nn.Embedding)):
                nn.init.normal_(layer.weight, std=0.02)
                if isinstance(layer, nn.Linear):
                    nn.init.zeros_(layer.bias)

    def forward(self, ids, last_only=False):
        if not 0 < ids.size(1) <= self.config.context:
            raise ValueError("Input must fit the context window")
        positions = torch.arange(ids.size(1), device=ids.device)
        x = self.tokens(ids) + self.positions(positions)
        x = F.dropout(x, self.config.dropout, self.training)
        for block in self.blocks:
            x = block(x)
        # Only the last position needs a vocabulary projection during sampling.
        return F.linear(x[:, -1:] if last_only else x, self.tokens.weight)

    def loss(self, window):
        logits = self(window[:, :-1])
        return F.cross_entropy(logits.flatten(0, 1), window[:, 1:].reshape(-1))

    @torch.inference_mode()
    def sample(self, ids, length, temperature=0.8, top_k=40):
        self.eval()
        for _ in range(length):
            logits = self(ids[:, -self.config.context:], last_only=True)[:, -1] / temperature
            scores, indices = logits.topk(top_k)
            choice = torch.multinomial(scores.softmax(-1), 1)
            ids = torch.cat((ids, indices.gather(1, choice)), dim=1)
        return ids


def build_model(config):
    return {"gpt1": GPT1}[config.architecture](config)

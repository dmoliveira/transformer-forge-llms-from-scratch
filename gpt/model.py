"""Post-norm GPT-1 and pre-norm GPT-2 Mini decoders with tied readout."""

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
    rotary: bool = False
    passes: int = 1
    scale_residual: bool = False

    @classmethod
    def load(cls, path):
        config = cls(**json.loads(Path(path).read_text()))
        if config.architecture not in ("gpt1", "gpt2") or config.vocab_size != 40478:
            raise ValueError("Expected GPT-1 or GPT-2 Mini with the Forge vocabulary")
        if min(config.context, config.layers, config.width, config.heads,
               config.batch_size, config.epochs) < 1 or config.width % config.heads:
            raise ValueError("Invalid dimensions or head count")
        if not 0 <= config.dropout < 1 or config.peak_lr <= 0 or config.warmup < 0:
            raise ValueError("Invalid training schedule")
        if type(config.passes) is not int or not 1 <= config.passes <= 8:
            raise ValueError("Use between one and eight passes")
        if type(config.rotary) is not bool or (config.rotary and config.width // config.heads % 2):
            raise ValueError("RoPE requires an even head dimension")
        if type(config.scale_residual) is not bool:
            raise ValueError('scale_residual must be boolean')
        return config


def rotate(x, offset=0):
    """Rotate adjacent query/key channel pairs by a position-dependent angle."""
    time, width = x.shape[-2:]
    index = torch.arange(width // 2, dtype=torch.float32, device=x.device)
    frequency = (index * (-2 * 9.210340371976184 / width)).exp()
    angle = torch.arange(offset, offset + time, device=x.device)[:, None] * frequency
    a, b = x[..., ::2], x[..., 1::2]
    cos, sin = angle.cos(), angle.sin()
    return torch.stack((a*cos - b*sin, a*sin + b*cos), dim=-1).flatten(-2)


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.width
        self.pre = config.architecture == "gpt2"
        self.rotary = config.rotary
        self.heads = config.heads
        self.dropout = config.dropout
        self.qkv = nn.Linear(width, 3 * width)
        self.qv = None
        self.projection = nn.Linear(width, width)
        self.norm1 = nn.LayerNorm(width)
        self.expand = nn.Linear(width, 4 * width)
        self.contract = nn.Linear(4 * width, width)
        self.norm2 = nn.LayerNorm(width)

    def forward(self, x, memory=None):
        batch, time, width = x.shape
        inputs = self.norm1(x) if self.pre else x
        qkv = self.qkv(inputs)
        if self.qv is not None:
            qkv = self.qv(inputs, qkv)
        qkv = qkv.view(batch, time, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        previous = memory[0].size(2) if memory else 0
        if self.rotary:
            q, k = rotate(q, previous), rotate(k, previous)
        if memory is not None:
            if previous:
                # A one-token query can see every previous key, including its own.
                k = torch.cat((memory[0], k), dim=2)
                v = torch.cat((memory[1], v), dim=2)
            memory[:] = [k, v]
        p = self.dropout if self.training else 0.0
        attention = F.scaled_dot_product_attention(q, k, v, is_causal=not previous, dropout_p=p)
        mixed = attention.transpose(1, 2).reshape(batch, time, width)
        x = x + F.dropout(self.projection(mixed), p)
        if not self.pre:
            x = self.norm1(x)
        hidden = F.gelu(self.expand(self.norm2(x) if self.pre else x), approximate="tanh")
        x = x + F.dropout(self.contract(hidden), p)
        return x if self.pre else self.norm2(x)


class Decoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.tokens = nn.Embedding(config.vocab_size, config.width)
        self.positions = nn.Embedding(config.context, config.width)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.final_norm = nn.LayerNorm(config.width) if config.architecture == "gpt2" else nn.Identity()
        for layer in self.modules():
            if isinstance(layer, (nn.Linear, nn.Embedding)):
                nn.init.normal_(layer.weight, std=0.02)
                if isinstance(layer, nn.Linear):
                    nn.init.zeros_(layer.bias)
        # Keep the same random draws as the post-norm control.
        if config.scale_residual:
            with torch.no_grad():
                for block in self.blocks:
                    for layer in (block.projection, block.contract):
                        layer.weight.div_((2 * config.layers) ** 0.5)

    def forward(self, ids, last_only=False, candidates=None):
        return self._decode(ids, last_only, candidates, None, 0)

    def _decode(self, ids, last_only, candidates, cache, offset):
        if not 0 < ids.size(1) <= self.config.context:
            raise ValueError("Input must fit the context window")
        positions = torch.arange(offset, offset + ids.size(1), device=ids.device)
        x = self.tokens(ids)
        # Keep the original position table for checkpoint compatibility.
        if not self.config.rotary:
            x = x + self.positions(positions)
        x = F.dropout(x, self.config.dropout, self.training)
        for repeat in range(self.config.passes):
            for i, block in enumerate(self.blocks):
                memory = None if cache is None else cache[repeat * len(self.blocks) + i]
                x = block(x, memory)
        # Only the last position needs a vocabulary projection during sampling.
        weight = self.tokens.weight
        if candidates is not None:
            # Rank a shared, closed set. These are raw logits, not full-vocabulary probabilities.
            weight = weight.index_select(0, candidates)
        return F.linear(self.final_norm(x[:, -1:] if last_only else x), weight)

    @torch.inference_mode()
    def next_logits(self, ids, cache=None):
        """Append to one request. A fresh list enables K/V reuse for the current prefix."""
        if self.training:
            raise ValueError("Use eval mode for decoding")
        time = ids.size(1)
        if cache is None or time > self.config.context:
            # Rebuild once the window slides. Old hidden states still encode evicted tokens.
            if cache is not None:
                cache.clear()
            return self(ids[:, -self.config.context:], last_only=True)[:, -1]
        if not cache:
            cache.extend([] for _ in range(len(self.blocks) * self.config.passes))
            return self._decode(ids, True, None, cache, 0)[:, -1]
        if cache[0][0].size(2) != time - 1 or cache[0][0].size(0) != ids.size(0):
            raise ValueError("Append one token to the same batch or start with a fresh cache")
        return self._decode(ids[:, -1:], True, None, cache, time-1)[:, -1]

    def loss(self, window):
        logits = self(window[:, :-1])
        return F.cross_entropy(logits.flatten(0, 1), window[:, 1:].reshape(-1))

    @torch.inference_mode()
    def sample(self, ids, length, temperature=0.8, top_k=40, *, cache=None):
        self.eval()
        for _ in range(length):
            logits = self.next_logits(ids, cache) / temperature
            scores, indices = logits.topk(top_k)
            choice = torch.multinomial(scores.softmax(-1), 1)
            ids = torch.cat((ids, indices.gather(1, choice)), dim=1)
        return ids


def build_model(config):
    return Decoder(config)

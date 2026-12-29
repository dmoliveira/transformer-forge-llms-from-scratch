"""Low-rank and unrestricted query and value updates for a fused QKV projection.

The rank-four branch uses alpha = rank, so no extra scale is applied. The key
slice and all biases stay frozen. A merged checkpoint needs no custom runtime.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

RANK = 4


class Slice(nn.Module):
    def __init__(self, width, low_rank):
        super().__init__()
        if low_rank:
            self.a = nn.Parameter(torch.zeros(RANK, width))
            self.b = nn.Parameter(torch.zeros(width, RANK))
        else:
            self.delta = nn.Parameter(torch.zeros(width, width))

    def forward(self, inputs):
        if hasattr(self, "delta"):
            return F.linear(inputs, self.delta)
        return F.linear(F.linear(inputs, self.a), self.b)

    def matrix(self):
        return self.delta if hasattr(self, "delta") else self.b @ self.a


class Update(nn.Module):
    def __init__(self, width, low_rank):
        super().__init__()
        self.query = Slice(width, low_rank)
        self.value = Slice(width, low_rank)

    def forward(self, inputs, packed):
        q, k, v = packed.chunk(3, dim=-1)
        return torch.cat([q + self.query(inputs), k, v + self.value(inputs)], dim=-1)

    @torch.no_grad()
    def merge(self, weight):
        q, _, v = weight.chunk(3, dim=0)
        q.add_(self.query.matrix())
        v.add_(self.value.matrix())


def factors(config, seed):
    """One saved initialization used by both runtimes and both families."""
    g = torch.Generator().manual_seed(seed)
    result = {}
    for i in range(config.layers):
        for part in ("query", "value"):
            prefix = f"blocks.{i}.qv.{part}."
            result[prefix + "a"] = torch.randn(RANK, config.width, generator=g) * 0.02
            result[prefix + "b"] = torch.zeros(config.width, RANK)
    return result


def active(model):
    return {k: v for k, v in model.named_parameters() if v.requires_grad}


def attach(model, arm, state=None, *, initial=True):
    if arm not in ("body", "dense", "lora") or any(
        b.qv is not None for b in model.blocks
    ):
        raise ValueError("Choose one adaptation method on a plain decoder")
    if initial and ((arm == "lora") != (state is not None)):
        raise ValueError("Only LoRA uses an initial factor file")
    if not initial and state is None:
        raise ValueError("Missing trained patch")
    config = model.config
    for k, value in model.named_parameters():
        enabled = (
            arm == "body"
            and k != "tokens.weight"
            and not (config.rotary and k == "positions.weight")
        )
        value.requires_grad_(enabled)
    if arm != "body":
        for block in model.blocks:
            block.qv = Update(config.width, arm == "lora")
    if state is not None:
        params = active(model)
        if set(params) != set(state):
            raise ValueError("Wrong patch keys")
        for key, parameter in params.items():
            tensor = state[key]
            if (
                tensor.dtype != torch.float32
                or tensor.shape != parameter.shape
                or not torch.isfinite(tensor).all()
            ):
                raise ValueError("Invalid patch tensor")
            if initial and (key.endswith(".b") != (tensor.count_nonzero().item() == 0)):
                raise ValueError("Expected nonzero A and zero B")
        with torch.no_grad():
            for key, parameter in params.items():
                parameter.copy_(state[key])


def merge(model):
    if any(block.qv is None for block in model.blocks):
        raise ValueError("No complete set of Q/V updates")
    for block in model.blocks:
        block.qv.merge(block.qkv.weight)
        block.qv = None


@torch.no_grad()
def restore(model, arm, state):
    """Load a trained patch into its exact base, then merge for ordinary inference."""
    attach(model, arm, state, initial=False)
    if arm != "body":
        merge(model)
    return model.eval()

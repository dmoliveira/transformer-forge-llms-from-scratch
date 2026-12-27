"""A small paired FP32 Adam implementation for reproducibility experiments.

Both clients use the same parameter order, clipping expression, tensor
operations and bias correction. This is an optional CPU diagnostic.
"""

import math

import torch


class AlignedAdam:
    def __init__(self, model):
        self.params = [p for _, p in sorted(model.named_parameters()) if p.requires_grad]
        if not self.params or any(
            p.device.type != "cpu" or p.dtype != torch.float32 for p in self.params
        ):
            raise ValueError("Aligned Adam expects CPU FP32 parameters")
        self.states = {}

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self, lr):
        parameters = [p for p in self.params if p.grad is not None]
        if not parameters:
            raise ValueError("Missing gradients")
        total = torch.stack([p.grad.square().sum() for p in parameters]).sum().sqrt().item()
        if not math.isfinite(total):
            raise FloatingPointError("Non-finite gradient norm")
        scale = min(1.0, 1.0 / (total + 1e-6))
        for p in parameters:
            if p not in self.states:
                self.states[p] = [torch.zeros_like(p), torch.zeros_like(p), 1.0, 1.0]
            state = self.states[p]
            first, second = state[:2]
            state[2] *= 0.9
            state[3] *= 0.999
            gradient = p.grad * scale
            first.lerp_(gradient, 1.0 - 0.9)
            second.mul_(0.999).add_(gradient.square() * (1.0 - 0.999))
            denom = second.sqrt() / math.sqrt(1.0 - state[3]) + 1e-8
            p.sub_((first / denom) * (lr / (1.0 - state[2])))

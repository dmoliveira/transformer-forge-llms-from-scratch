"""Two-buffer schedule-free AdamW and an aligned cosine AdamW control.

The model stores the gradient point y. The schedule-free companion is the
fast point z. The ordinary companion is the first moment. See HORIZON_PLAN.md.
Both runtimes use the same serialized tensor names and scalar layout.
"""

import math
from contextlib import contextmanager

import torch
from safetensors.torch import load_file, save_file

from .train import rate

ARMS = ("cosine", "free")


class Horizon:
    def __init__(self, model, config, arm, steps):
        if (
            arm not in ARMS
            or not 0 < config.warmup <= steps // 2
            or not 0 < config.peak_lr < 1
            or config.dropout != 0
        ):
            raise ValueError("Choose a supported method, warmup and dropout-free plan")
        self.model, self.cfg, self.arm, self.steps = model, config, arm, steps
        self.params = {
            k: p
            for k, p in sorted(model.named_parameters())
            if p.requires_grad and not (config.rotary and k == "positions.weight")
        }
        if not self.params or any(
            p.device.type != "cpu" or p.dtype != torch.float32
            for p in self.params.values()
        ):
            raise ValueError("Expected FP32 CPU training")
        self.buffers = {}
        self.count = 0
        self.average_weight = 0.0
        self.b1 = self.b2 = 1.0
        self.evaluating = False

    def zero_grad(self):
        for p in self.params.values():
            if p.grad is not None:
                p.grad.zero_()

    def learning_rate(self, i):
        if self.arm == "free" and i > self.cfg.warmup:
            return self.cfg.peak_lr
        return rate(self.cfg, i, self.steps)

    @torch.no_grad()
    def update(self):
        if self.evaluating or self.count >= self.steps:
            raise ValueError("No training update allowed")
        gradients = [p.grad for p in self.params.values()]
        if any(g is None for g in gradients):
            raise ValueError("Missing gradients")
        norm = torch.stack([g.square().sum() for g in gradients]).sum().sqrt().item()
        if not math.isfinite(norm):
            raise ValueError("Nonfinite gradient norm")
        clip = min(1.0, 1.0 / (norm + 1e-6))
        self.count += 1
        lr = self.learning_rate(self.count)
        free = self.arm == "free"
        self.b1 *= 0.9
        self.b2 *= 0.999
        self.average_weight += lr * lr if free else 0.0
        c = lr * lr / self.average_weight if free else 0.0
        for name, p in self.params.items():
            if name not in self.buffers:
                aux = p.clone() if free else torch.zeros_like(p)
                self.buffers[name] = (aux, torch.zeros_like(p))
            aux, var = self.buffers[name]
            g = p.grad * clip
            var.mul_(0.999).add_(g.square() * (1.0 - 0.999))
            denom = (var / (1.0 - self.b2)).sqrt_().add_(1e-8)
            wd = 0.01 if p.ndim >= 2 else 0.0
            if free:
                direction = g / denom
                if wd:
                    direction.add_(p * wd)
                # Updating y directly keeps the live state to z and the second moment.
                p.lerp_(aux, c).add_(direction * (lr * (0.9 * (1.0 - c) - 1.0)))
                aux.sub_(direction * lr)
            else:
                aux.lerp_(g, 1.0 - 0.9)
                if wd:
                    p.mul_(1.0 - lr * wd)
                p.sub_((aux / denom) * (lr / (1.0 - self.b1)))
        return {
            "lr": lr,
            "average_fraction": c,
            "average_weight": self.average_weight,
            "state_bytes": sum(a.nbytes + v.nbytes for a, v in self.buffers.values()),
        }

    @contextmanager
    def evaluation(self):
        """Temporarily evaluate the average x, then restore the exact training point."""
        if self.evaluating:
            raise ValueError("Nested evaluation")
        self.evaluating = True
        active = self.model.training
        saved = {}
        try:
            self.model.eval()
            with torch.no_grad():
                if self.arm == "free" and self.count:
                    for name, p in self.params.items():
                        saved[name] = p.clone()
                        p.lerp_(self.buffers[name][0], 1.0 - 1.0 / 0.9)
                yield
        finally:
            with torch.no_grad():
                for name, tensor in saved.items():
                    self.params[name].copy_(tensor)
            self.model.train(active)
            self.evaluating = False

    def clock(self):
        return [
            1.0,
            float(self.arm == "free"),
            float(self.steps),
            float(self.count),
            float(self.cfg.warmup),
            self.cfg.peak_lr,
            0.9,
            0.999,
            1e-8,
            0.01,
            self.b1,
            self.b2,
            self.average_weight,
        ]

    def save(self, path):
        if self.evaluating or not self.count or path.exists():
            raise ValueError(
                "Choose a new restart file after an update in training mode"
            )
        tensors = {"train." + name: v for name, v in self.model.state_dict().items()}
        for name, (aux, var) in self.buffers.items():
            tensors["aux." + name] = aux
            tensors["var." + name] = var
        tensors["clock"] = torch.tensor(self.clock(), dtype=torch.float64)
        save_file(tensors, path)

    @torch.no_grad()
    def restore(self, path, at):
        if self.count or self.evaluating or not 1 <= at <= self.steps:
            raise ValueError("Restore a fresh optimizer at a valid step")
        state = load_file(path)
        record = state.pop("clock", None)
        if record is None or record.dtype != torch.float64 or record.shape != (13,):
            raise ValueError("Missing optimizer clock")
        expected = self.clock()
        expected[3] = float(at)
        for i in range(1, at + 1):
            expected[10] *= 0.9
            expected[11] *= 0.999
            if self.arm == "free":
                lr = self.learning_rate(i)
                expected[12] += lr * lr
        if expected != record.tolist():
            raise ValueError("Optimizer or averaging history differs")

        def take(key, ref):
            value = state.pop(key, None)
            if (
                value is None
                or value.shape != ref.shape
                or value.dtype != ref.dtype
                or not torch.isfinite(value).all()
                or (key.startswith("var.") and (value < 0).any())
            ):
                raise ValueError("Invalid restart tensor " + key)
            return value

        model = {
            name: take("train." + name, value)
            for name, value in self.model.state_dict().items()
        }
        buffers = {
            name: (take("aux." + name, p), take("var." + name, p))
            for name, p in self.params.items()
        }
        if state:
            raise ValueError("Unrecognized restart tensors")
        self.model.load_state_dict(model)
        self.buffers = buffers
        self.count = at
        self.b1, self.b2, self.average_weight = expected[10:]

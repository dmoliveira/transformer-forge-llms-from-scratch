"""Dense and factored second moments for one tied token table."""

import torch

TILE_ROWS = 1024
BETA = 0.999


class TableMoment:
    """Keep all second moments in the control, or just their two marginals."""

    def __init__(self, param, factored):
        if (
            param.ndim != 2
            or not param.numel()
            or param.device.type != "cpu"
            or param.dtype != torch.float32
        ):
            raise ValueError("A non-empty CPU FP32 matrix is required")
        m, n = param.shape
        self.shape = param.shape
        self.factored = factored
        self.buffers = (
            (param.new_zeros((m, 1)), param.new_zeros((1, n)))
            if factored
            else (torch.zeros_like(param),)
        )

    def nbytes(self):
        return sum(x.numel() * x.element_size() for x in self.buffers)

    @torch.no_grad()
    def update(self, gradient):
        if (
            gradient.shape != self.shape
            or gradient.dtype != torch.float32
            or gradient.device.type != "cpu"
        ):
            raise ValueError("Gradient shape, dtype or device differs from token table")
        square = gradient.square()
        if self.factored:
            r, c = self.buffers
            r.mul_(BETA).add_(square.mean(1, keepdim=True) * (1.0 - BETA))
            c.mul_(BETA).add_(square.mean(0, keepdim=True) * (1.0 - BETA))
        else:
            self.buffers[0].mul_(BETA).add_(square * (1.0 - BETA))

    def tiles(self):
        """Yield at most 1,024 reconstructed rows at a time. Never cache a dense estimate."""
        if self.factored:
            r, c = self.buffers
            normalized = r / r.mean().clamp_min(torch.finfo(torch.float32).tiny)
        for start in range(0, self.shape[0], TILE_ROWS):
            part = slice(start, start + TILE_ROWS)
            estimate = normalized[part] * c if self.factored else self.buffers[0][part]
            yield part, estimate

    @torch.no_grad()
    def step(self, param, first, scale, correction):
        if self.shape != param.shape or self.shape != first.shape or not correction > 0:
            raise ValueError("Incorrect Adam table update")
        for part, second in self.tiles():
            denom = second.sqrt() / correction + 1e-8
            param[part].sub_((first[part] / denom) * scale)

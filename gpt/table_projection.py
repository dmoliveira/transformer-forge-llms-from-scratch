"""Project one tall FP32 gradient and keep Adam moments in its reduced coordinates."""

import time

import torch

from .projection_design import INTERVAL, RANK
from .table_moment import TILE_ROWS


@torch.no_grad()
def right_basis(gradient, rank):
    """Resolve arbitrary column signs with the largest (first on ties) entry."""
    if (
        gradient.ndim != 2
        or not (0 < rank <= gradient.size(1) <= gradient.size(0))
        or gradient.dtype != torch.float32
        or gradient.device.type != "cpu"
    ):
        raise ValueError("Expected a tall CPU FP32 gradient and valid rank")
    _, singular, vt = torch.linalg.svd(gradient, full_matrices=False)
    cols = vt[:rank].T
    pivots = cols.gather(0, cols.abs().argmax(0, keepdim=True))
    basis = (cols * (1.0 - 2.0 * (pivots < 0).float())).contiguous()
    energy = singular.double().square()
    total = float(energy.sum())
    fraction = float(energy[:rank].sum()) / total if total else None
    return basis, fraction


class ProjectedTable:
    """Use a single right projection for both moments and tile the dense update."""

    def __init__(self, param, rank=RANK, interval=INTERVAL):
        if (
            param.ndim != 2
            or not (0 < rank <= param.size(1) <= param.size(0))
            or interval <= 0
            or param.dtype != torch.float32
            or param.device.type != "cpu"
        ):
            raise ValueError("Expected a tall CPU FP32 matrix and valid projection")
        self.shape = param.shape
        self.rank = rank
        self.interval = interval
        self.first = param.new_zeros((param.size(0), rank))
        self.second = torch.zeros_like(self.first)
        self.basis = None
        self.iteration = 0
        self.metrics = {}

    def sizes(self):
        return (
            self.first.nbytes,
            self.second.nbytes,
            self.basis.nbytes if self.basis is not None else 0,
        )

    @torch.no_grad()
    def step(self, param, gradient, scale, correction, *, shared_basis=None):
        if (
            gradient.shape != self.shape
            or param.shape != self.shape
            or param.device.type != "cpu"
            or param.dtype != torch.float32
            or gradient.device.type != "cpu"
            or gradient.dtype != torch.float32
            or not correction > 0
        ):
            raise ValueError("Wrong projected Adam input")
        refresh = self.iteration % self.interval == 0
        self.metrics = {
            "refresh": refresh,
            "decomposition_ms": 0.0,
            "decomposition_cpu_ms": 0.0,
            "captured": None,
        }
        if shared_basis is not None:
            if (
                not refresh
                or shared_basis.shape != (self.shape[1], self.rank)
                or shared_basis.dtype != torch.float32
                or shared_basis.device.type != "cpu"
                or not torch.allclose(
                    shared_basis.T @ shared_basis,
                    torch.eye(self.rank),
                    atol=1e-5,
                    rtol=0,
                )
            ):
                raise ValueError(
                    "A shared orthonormal basis is only allowed on refresh"
                )
            self.basis = shared_basis.contiguous().clone()
        elif refresh:
            wall, cpu = time.perf_counter(), time.process_time()
            self.basis, energy = right_basis(gradient, self.rank)
            self.metrics.update(
                decomposition_ms=(time.perf_counter() - wall) * 1000,
                decomposition_cpu_ms=(time.process_time() - cpu) * 1000,
                captured=energy,
            )
        low = gradient @ self.basis
        self.first.lerp_(low, 1.0 - 0.9)
        self.second.mul_(0.999).add_(low.square() * (1.0 - 0.999))
        update = (self.first / (self.second.sqrt() / correction + 1e-8)) * scale
        for start in range(0, self.shape[0], TILE_ROWS):
            part = slice(start, start + TILE_ROWS)
            param[part].sub_(update[part] @ self.basis.T)
        self.iteration += 1

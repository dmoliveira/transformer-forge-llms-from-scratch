"""Numerical probe for shared-basis and native SVD updates on one real gradient.

The private files include one clipped gradient, table and right basis. Only their
digests, shapes, timing, energy fractions and numeric errors enter the report.
"""

import hashlib
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .benchmark import digest
from .dsir_data import check
from .dsir_study import BINARY, timed
from .model import Config, build_model
from .projection_design import RANK, check_probe, require
from .table_projection import ProjectedTable, right_basis

PROBE = BINARY.parent / "examples" / "projection_probe"


def clipped(parent, config, batch):
    model = build_model(Config.load(config))
    model.load_state_dict(load_file(parent))
    model.loss(torch.from_numpy(batch)).backward()
    params = [
        p
        for _, p in sorted(model.named_parameters())
        if p.requires_grad and p.grad is not None
    ]
    norm = torch.stack([p.grad.square().sum() for p in params]).sum().sqrt().item()
    require(math.isfinite(norm) and norm > 0, "Invalid global gradient norm")
    weight = model.tokens.weight
    return weight.detach(), weight.grad * min(1.0, 1.0 / (norm + 1e-6))


def run_probe(
    folder, family, parent, config, batch, lr, expected, worker, *, saved=None
):
    path = folder / f"{family}-gradient.safetensors"
    out = folder / f"{family}-probe.safetensors"
    log = folder / f"{family}-probe.log"
    weight, gradient = clipped(parent, config, batch)
    basis, energy = right_basis(gradient, RANK)
    inputs = {
        "weight": weight.contiguous(),
        "gradient": gradient.contiguous(),
        "basis": basis,
    }
    if saved is None:
        require(
            not any(v.exists() or v.is_symlink() for v in (path, out, log)),
            "Keep the earlier probe",
        )
        save_file(inputs, path)
        path.chmod(0o600)
        measurement = timed(
            [str(PROBE), "--input", str(path), "--output", str(out), "--lr", str(lr)],
            log,
        )
        out.chmod(0o600)
    else:
        # Replay the original probe files, never regenerate an old timing sample.
        check(log, saved["log_sha256"])
        check(out, saved["output_sha256"])
        tensors = load_file(check(path, saved["input_sha256"]))
        require(
            set(tensors) == set(inputs)
            and all(torch.equal(tensors[k], v) for k, v in inputs.items()),
            "Saved probe input changed",
        )
        measurement = saved["measurement"]
    p = weight.clone()
    state = ProjectedTable(p)
    state.step(
        p, gradient, lr / (1.0 - 0.9), math.sqrt(1.0 - 0.999), shared_basis=basis
    )
    evidence = load_file(out)
    report = {
        "measurement": measurement,
        "input_sha256": digest(path),
        "output_sha256": digest(out),
        "log_sha256": digest(log),
        "basis_sha256": hashlib.sha256(basis.numpy().tobytes()).hexdigest(),
        "shape": list(gradient.shape),
        "rank": RANK,
        "max_orthogonality_error": (basis.T @ basis - torch.eye(RANK))
        .abs()
        .max()
        .item(),
        "captured": energy,
        "direct_capture": (
            (gradient @ basis).double().square().sum()
            / gradient.double().square().sum()
        ).item(),
        "vs_worker": (p - load_file(worker)["tokens.weight"]).abs().max().item(),
    }
    fields = {
        "mode",
        "first_bytes",
        "table_second_bytes",
        "basis_bytes",
        "refresh",
        "captured",
        "decomposition_ms",
        "decomposition_cpu_ms",
    }
    require(
        set(evidence) == {"shared", "native"}
        and digest(log) == measurement["log_sha256"],
        "Probe evidence differs",
    )
    for line in log.read_text().splitlines():
        row = json.loads(line)
        mode = row["mode"]
        require(
            set(row) == fields and mode not in report and mode in evidence,
            "Bad probe measurement",
        )
        other = evidence[mode]
        require(
            other.shape == p.shape and other.dtype == p.dtype,
            "Incorrect projection replay shape",
        )
        delta = (other - p).abs()
        report[mode] = {
            **row,
            "max_abs": delta.max().item(),
            "mean_abs": delta.double().mean().item(),
            "values_changed": torch.count_nonzero(delta).item(),
        }
    check_probe(report, expected)
    if saved is not None:
        require(report == saved, "Recomputed projected update differs")
    return report


def replay(root, meta, pre):
    from .moment_design import budget

    torch.set_num_threads(meta["settings"]["threads"])
    folder = root / "preflight"
    plan = check(folder / f"plan-{pre['seed']}.safetensors", pre["plan_sha256"])
    batch = load_file(plan)["train"][0].numpy()
    for family, model in meta["models"].items():
        prev = pre["checks"][family]
        parent = check(
            Path("runs") / model["parent"] / "weights.safetensors",
            model["parent_sha256"],
        )
        cfg = folder / f"{family}-config.json"
        label = f"{family}-{pre['seed']}-projected-python"
        worker = check(
            folder / label / "first.safetensors", pre["workers"][label]["first_sha256"]
        )
        expected = budget(
            model, "projected", meta["settings"]["optimizer"]["tile_rows"]
        )
        run_probe(
            folder,
            family,
            parent,
            check(cfg, pre["workers"][label]["config_sha256"]),
            batch,
            prev["lr"],
            expected,
            worker,
            saved=prev["probe"],
        )

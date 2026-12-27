"""Shift a clipped training draw to the nearest legal start containing a complete record."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors.numpy import save, save_file

from .benchmark import digest, write
from .pack_windows import select
from .sampling_study import POLICIES, STREAMS, sweep
from .tokenizer import SHA256

# Only modify question/answer streams, theories and derived traces.
TASKS = ("gsm8k", "arc_easy", "arc_hard", "synlogic", "openmath", "ruletaker", "proofs")
CONTEXTS = (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
WIDTH = 257
EOT = 40477


class Boundaries:
    """Half-open intervals ending just after the delimiter. Ignore any unterminated tail."""

    def __init__(self, data, width):
        if data.ndim != 1 or width < 2 or data.size < width:
            raise ValueError("Expected a flat stream with at least one window")
        self.width = width
        self.limit = len(data) - width
        self.stop = np.flatnonzero(data == EOT) + 1
        if len(self.stop) == 0:
            raise ValueError("No terminated records")
        self.start = np.r_[0, self.stop[:-1]]
        self.lengths = self.stop - self.start
        if np.min(self.lengths) < 2:
            raise ValueError("Empty record")
        fits = self.lengths <= width
        # To include [a,b) in [offset,offset+width), b-width <= offset <= a.
        self.lo = np.maximum(0, self.stop[fits] - width)
        self.hi = np.minimum(self.limit, self.start[fits])

    def inside(self, offset):
        if not 0 <= offset <= self.limit:
            raise ValueError("Window exceeds training data")
        left = self.start.searchsorted(offset)
        right = self.stop.searchsorted(offset + self.width, side="right")
        return range(int(left), int(right))

    def nearest(self, offset):
        if not len(self.lo):
            raise ValueError("No complete record fits")
        if not 0 <= offset <= self.limit:
            raise ValueError("Bad start")
        # Ordered endpoints let us check just the two flanking intervals.
        j = int(self.hi.searchsorted(offset))
        candidates = []
        if j < len(self.lo):
            candidates.append(max(offset, int(self.lo[j])))
        if j:
            candidates.append(int(self.hi[j - 1]))
        return min(candidates, key=lambda x: (abs(x - offset), x))

    def describe(self):
        return {
            "records": len(self.lengths),
            "tail": int(self.limit + self.width - self.stop[-1]),
            "median": float(np.median(self.lengths)),
            "p95": int(np.quantile(self.lengths, 0.95, method="inverted_cdf")),
            "fit": {str(c): int(np.count_nonzero(self.lengths <= (c + 1))) for c in CONTEXTS},
        }


def materialize(root, cfg, stage):
    if cfg["steps"] != 56 or cfg["eval_windows"] != 14 or cfg["seeds"] != [73, 137, 211]:
        raise ValueError("Use the common 56-step lesson settings")
    screen = Path("docs/studies") / cfg["screen"] / "report.json"
    if digest(screen) != cfg["screen_sha256"]:
        raise ValueError("Unexpected screen")
    checks = json.loads(screen.read_bytes())["checked"]
    inv = json.loads((root / "inventory.json").read_bytes())["sources"]
    records = [inv[k] for k in STREAMS]
    if set(inv) != set(STREAMS) or inv["proofs"].get("derived_from") != "ruletaker":
        raise ValueError("Check the stream inventory")
    for k, r in zip(STREAMS, records, strict=True):
        if r["tokenizer_sha256"] != SHA256 or any(
            r["checksums"][split] != checks[f"linked/{k}/{split}"]["sha256"]
            for split in ("train", "validation")
        ):
            raise ValueError("The training library changed")
    shape = (cfg["steps"], 1, WIDTH)
    ids = {}
    states = {}
    selected = {}
    populated = {}
    for seed in cfg["seeds"]:
        for policy in (*POLICIES, "whole"):
            key = f"{policy}-{seed}"
            selected[key] = select(records, "train", shape, seed, balanced=policy != "proportional")
            ids[key] = np.empty(shape, dtype=np.int64)
            populated[key] = set()
            states[key] = {"streams": {}}
    info = {}
    for i, k in enumerate(STREAMS):
        src = root / "packed" / k / "v1/train.bin"
        data = np.fromfile(src, dtype="<u2")
        if (
            src.stat().st_size != data.nbytes
            or len(data) != inv[k]["tokens"]["train"]
            or hashlib.sha256(data).hexdigest() != inv[k]["checksums"]["train"]
            or data.max() > EOT
        ):
            raise ValueError(f"Training stream mismatch for {k}")
        boundaries = Boundaries(data, WIDTH)
        info[k] = boundaries.describe()
        for key, offsets in selected.items():
            shifts = []
            closed = set()
            counts = []
            for raw, slot in offsets.get(i, ()):
                fixed = key.startswith("whole-") and k in TASKS
                start = boundaries.nearest(raw) if fixed else raw
                indices = boundaries.inside(start)
                if (fixed and not indices) or slot in populated[key]:
                    raise ValueError("Clipped or repeated slot")
                populated[key].add(slot)
                closed.update(indices)
                counts.append(len(indices))
                shifts.append(abs(raw - start))
                ids[key][slot, 0] = data[start : start + WIDTH]
            states[key]["streams"][k] = {
                "windows": len(shifts),
                "with_record": sum(n > 0 for n in counts),
                "complete": sum(counts),
                "unique": len(closed),
                "moved": sum(n > 0 for n in shifts),
                "max_shift": max(shifts, default=0),
                "total_shift": sum(shifts),
            }
        del data
    valid, _ = sweep(root, STREAMS, records, "validation", [14, WIDTH], [(73, "balanced")])
    for key, table in ids.items():
        if populated[key] != set(range(56)):
            raise ValueError("Incomplete plan")
        state = states[key]
        state["repeated_windows"] = 56 - len({a.tobytes() for a in table})
        state["tasks"] = {
            field: sum(state["streams"][k][field] for k in TASKS)
            for field in ("windows", "with_record", "complete", "unique", "moved", "total_shift")
        }
        content = {"train": table, "validation": valid[0]}
        state["sha256"] = hashlib.sha256(save(content)).hexdigest()
        if key.startswith("whole-"):
            dest = stage / (key + ".safetensors")
            save_file(content, dest)
            if digest(dest) != state["sha256"]:
                raise ValueError("Serialization mismatch")
    return dict(
        settings=cfg,
        contexts=list(CONTEXTS),
        target_streams=list(TASKS),
        profiles=info,
        plans=states,
        hashes={k: inv[k]["checksums"] for k in STREAMS},
        tokenizer_sha256=SHA256,
        numpy=np.__version__,
        torch=str(torch.__version__),
        script_sha256=digest(Path(__file__)),
    )


def build(root, config, output):
    if output.exists() or output.is_symlink():
        raise FileExistsError("Use a new plan folder")
    torch.set_num_threads(1)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        stage = Path(folder) / "plans"
        stage.mkdir()
        result = materialize(root, json.loads(config.read_bytes()), stage)
        write(stage / "records.json", result)
        stage.rename(output)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("datasets/with-proofs"))
    p.add_argument("--config", type=Path, default=Path("configs/sampling.json"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    info = build(args.data, args.config, args.output)
    for name, plan in info["plans"].items():
        print(name, plan["tasks"], "duplicate windows", plan["repeated_windows"])

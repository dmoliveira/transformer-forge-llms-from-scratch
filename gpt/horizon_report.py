"""Export audited stopping-time curves, repeat costs, selection and held-out performance."""

import argparse
import gzip
import json
import os
from itertools import product
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from .benchmark import digest, write
from .dsir_data import check, read
from .dsir_logits import replay
from .dsir_report import compare, emit, generate, score, write_csv
from .dsir_study import candidates
from .horizon_design import ARMS, ENGINES, inspect, require, summary
from .horizon_study import PREVIOUS, ROOT, distances
from .horizon_tables import keys, phases, tables, totals
from .moment_report import efficiency
from .moment_study import sealed


def receipts(root):
    """Rebuild the order of events from the original files before exporting hashes."""
    meta = sealed(root, "metadata")
    choice = sealed(root, "rate-choice")
    pre = sealed(root, "preflight")
    restarts = sealed(root, "restart-checks")
    selection = sealed(root, "validation-summary")
    for source, key, pin in (
        (choice, "design", "design_sha256"),
        (choice, "preflight", "preflight_sha256"),
        (meta, "rate-choice", "rate_choice_sha256"),
        (selection, "metadata", "metadata_sha256"),
        (selection, "restart-checks", "restart_sha256"),
    ):
        check(root / (key + ".json"), source[pin])
    training = {
        k: read(check(root / (k + "-train.json"), pin))
        for k, pin in selection["receipts"].items()
    }
    data = dict(
        metadata=meta,
        selection=selection,
        selection_sha256=digest(root / "validation-summary.json"),
        rate_choice=choice,
        preflight=pre,
        restarts=restarts,
        training=training,
        scoring={},
        generation={},
    )
    batches = [
        ["design.json"],
        ["preflight/*-train.jsonl", "preflight/*-train.json"],
        ["preflight.json"],
        ["search/*-train.jsonl", "search/*-train.json"],
        ["rate-choice.json"],
        ["metadata.json"],
        ["restart/*-train.jsonl", "restart/*-train.json"],
        ["restart-checks.json"],
        ["*-train.jsonl", "*-train.json"],
        ["validation-summary.json"],
        ["*-score-*.jsonl", "*-generate-*.jsonl"],
    ]
    previous = 0
    for group in batches:
        stamp = [f.stat().st_mtime_ns for pat in group for f in root.glob(pat)]
        require(stamp and previous < min(stamp), "Invalid phase order: " + str(group))
        previous = max(stamp)
    for name, row in training.items():
        check(root / name / "config.json", row["config_sha256"])
        check(root / name / "weights.safetensors", row["weights_sha256"])
        check(root / (name + "-train.jsonl"), row["log_sha256"])
    return data


def traces(root, data, dest):
    meta = data["metadata"]
    curves = {}
    with (dest / "training.jsonl").open("wb") as out:
        for stage, records in phases(data).items():
            if stage in ("scoring", "generation"):
                continue
            folder = root if stage == "confirmation" else root / stage
            for key, r in records.items():
                path = check(folder / (key + "-train.jsonl"), r["log_sha256"])
                require(read(folder / (key + "-train.json")) == r, "Modified receipt")
                check(folder / key / "weights.safetensors", r["weights_sha256"])
                for name, snap in r["snapshots"].items():
                    check(folder / key / (name + ".safetensors"), snap["sha256"])
                raw = [json.loads(s) for s in path.read_text().splitlines()]
                checked = inspect(
                    meta["settings"],
                    meta["models"][r["family"]],
                    meta["plans"][str(r["seed"])],
                    r["arm"],
                    r["peak_lr"],
                    raw,
                    r["mode"],
                )
                require(
                    all(r[k] == v for k, v in checked.items()),
                    "Trace differs from receipt",
                )
                curves[stage, key] = raw
                for row in raw:
                    emit(out, dict(stage=stage, run=key, **row))
    for name, r in data["restarts"].items():
        ref = r["reference"]
        orig = curves["search", ref]
        rows = curves["restart", name]
        previous = [x for x in orig if x["step"] > meta["settings"]["restart_step"]]
        require(len(previous) == len(rows), "Restart length mismatch")
        for file in ("weights", "next", "last"):
            filename = file + ".safetensors"
            require(
                distances(
                    root / "search" / ref / filename, root / "restart" / name / filename
                )
                == r["tensors"][file],
                "Restart tensor mismatch",
            )
    pairs = {}
    cfg = meta["settings"]
    for f, s, a in product(cfg["families"], cfg["selection_seeds"], ARMS):
        prefix = f"{f}-{s}-{a}"
        names = [f"{prefix}-{t}" for t in ENGINES]

        def curve(name):
            alias = data["selection"]["reused"].get(name)
            return curves["search", alias] if alias else curves["confirmation", name]

        left, right = map(curve, names)
        pairs[prefix] = dict(
            final=distances(*(root / k / "weights.safetensors" for k in names)),
            **{
                key: max(
                    abs(x[k] - y[k]) for x, y in zip(left, right, strict=True) if k in x
                )
                for key, k in [
                    ("max_update_loss_abs", "train_loss"),
                    ("max_validation_loss_abs", "val_loss"),
                ]
            },
        )
    data["training_pairs"] = pairs


def export(root, base, logits, dest, tool):
    data = receipts(root)
    meta = data["metadata"]
    cfg = meta["settings"]
    prior = read(check(PREVIOUS, meta["prior_report_sha256"]))
    numeric = read(logits / "logits.json")
    replay(root, logits, numeric)
    rows = load_file(
        check(root / "test.safetensors", meta["evaluation"]["test"]["sha256"])
    )["ids"]
    prompts = load_file(check(root / "prompts.safetensors", meta["prompts_sha256"]))[
        "ids"
    ]
    require(np.array_equal(rows[:, : cfg["prompt_tokens"]], prompts), "Prompts differ")
    dest.mkdir(parents=True, exist_ok=False)
    traces(root, data, dest)
    details, outputs = {}, {}
    with (
        (dest / "observations.jsonl").open("wb") as obs,
        (dest / "scores.jsonl.gz").open("wb") as handle,
        gzip.GzipFile(
            filename="", mode="wb", fileobj=handle, mtime=0, compresslevel=6
        ) as scores,
        (dest / "outcomes.jsonl").open("wb") as outcomes,
    ):
        for label, engine in product(candidates(cfg), ENGINES):
            k = f"{label}-{engine}"
            data["scoring"][k], details[k] = score(
                root, meta, f"{label}-score-{engine}", rows, obs, scores
            )
            data["generation"][k], outputs[k] = generate(
                root, meta, f"{label}-generate-{engine}", rows, obs, outcomes
            )
            require(
                all(
                    data[p][k]["weights_sha256"]
                    == data["training"][label]["weights_sha256"]
                    for p in ("scoring", "generation")
                ),
                "Unmatched checkpoint",
            )
    with open(os.devnull, "wb") as discard:
        for k, v in prior["scoring"].items():
            label, engine = k.rsplit("-", 1)
            old = prior["metadata"]
            r, details[k] = score(base, old, f"{label}-score-{engine}", rows, discard)
            g, outputs[k] = generate(
                base, old, f"{label}-generate-{engine}", rows, discard, discard
            )
            require(r == v and g == prior["generation"][k], "Historical scores differ")
    comparisons = {
        key: dict(
            kind=kind,
            before=a,
            after=b,
            **compare(details[a], details[b], outputs[a], outputs[b]),
        )
        for key, (kind, a, b) in keys(cfg).items()
    }
    data.update(
        logits=numeric,
        comparisons=comparisons,
        summary=summary(cfg, data["training"], data["scoring"]),
        history=dict(
            study="projection-001",
            counted_in_totals=False,
            keys=sorted(prior["scoring"]),
        ),
        **totals(data),
    )
    write(dest / "efficiency.json", efficiency(tool, comparisons, details))
    write(dest / "logits.json", numeric)
    for filename, records in tables(data, prior).items():
        write_csv(dest / filename, records)
    data["files"] = {p.name: digest(p) for p in sorted(dest.iterdir())}
    write(dest / "report.json", data)
    print(
        "Exported",
        data["total_updates"],
        "unique updates and",
        len(comparisons),
        "matched contrasts",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT)
    parser.add_argument("--base", type=Path, default=Path("runs/projection-001"))
    parser.add_argument("--logits", type=Path, default=Path("runs/horizon-001-logits"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tool", type=Path, required=True)
    args = parser.parse_args()
    export(args.input, args.base, args.logits, args.output, args.tool)

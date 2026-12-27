"""Rebuild scoring costs from public traces, or export a private run after verifying its inputs."""

import argparse
import csv
import hashlib
import io
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory

from .review_holdouts import load_screen, read

ENGINES = ("python", "rust")
CLOCKS = ("ms", "cpu_ms")
STUDY = "scoring-001"


def canonical(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def records(file):
    return [json.loads(line) for line in file.read_text().splitlines()]


def percentiles(values):
    ordered = sorted(values)
    if not ordered or any(not math.isfinite(x) or x <= 0 for x in ordered):
        raise ValueError("Invalid timing or memory measurement")
    ranks = {f"p{n}": ordered[math.ceil(len(ordered) * n / 100) - 1] for n in (50, 95, 99)}
    return dict(n=len(values), min=ordered[0], median=median(values), max=ordered[-1], **ranks)


def selection(site, meta):
    spec = meta["settings"]
    screen = load_screen(site, spec)
    rng = random.Random(spec["seed"])
    expected = {k: rng.sample(v, spec["rows_per_source"]) for k, v in screen.items()}
    if spec.get("all_windows"):
        for name, rows in expected.items():
            prefix = set(rows)
            rows.extend(i for i in screen[name] if i not in prefix)
    if list(meta["selected"].items()) != list(expected.items()):
        raise ValueError("Expected the same screened windows and order")
    return [(k, v) for k, rows in expected.items() for v in rows]


def batch_stats(rows, batch, cfg, n):
    if batch < 1 or n < 1:
        raise ValueError("Empty scoring batch")
    warm = cfg["warmup_rows"] // batch
    if cfg["warmup_rows"] % batch or len(rows) != warm + math.ceil(n / batch):
        raise ValueError("Expected complete evaluation and warmup batches")
    for i, r in enumerate(rows):
        if (
            set(r) != {"rows", "ms", "cpu_ms", "warmup"}
            or r["warmup"] is not (i < warm)
            or type(r["rows"]) is not int
            or r["rows"] != (batch if i < warm else min(batch, n - (i - warm) * batch))
        ):
            raise ValueError("Incorrect batch or warmup")
        if not all(math.isfinite(r[k]) and r[k] > 0 for k in CLOCKS):
            raise ValueError("Expected positive times")
    result = {"warmup_ms": sum(r["ms"] for r in rows[:warm]), "batches": math.ceil(n / batch)}
    count = cfg["targets_per_row"] * n
    for k in CLOCKS:
        times = [r[k] for r in rows[warm:]]
        result[k] = sum(times)
        result[k + "_percentiles"] = percentiles(times)
    result["targets_per_s"] = 1000 * count / result["ms"]
    result["cpu_us_per_target"] = 1000 * result["cpu_ms"] / count
    return result


def profile(rows, ref, keys):
    if len(rows) != len(keys) or len(rows) != len(ref):
        raise ValueError("Missing evaluation results")
    gap = []
    hits = [0, 0]
    groups = defaultdict(list)
    for i, (r, (k, pos)) in enumerate(zip(rows, keys, strict=True)):
        if (
            set(r) != {"source", "position", "losses", "top1", "top5", "rank_sha256", "first_sha256"}
            or r["source"] != k
            or r["position"] != pos
            or len(r["losses"]) != 32
            or not all(math.isfinite(x) and x >= 0 for x in r["losses"])
            or not all(re.fullmatch("[a-f0-9]{64}", r[q]) for q in ("rank_sha256", "first_sha256"))
            or any(type(r[k]) is not int for k in ("top1", "top5", "position"))
            or not 0 <= r["top1"] <= r["top5"] <= 32
        ):
            raise ValueError("Invalid quality record")
        gap.append(abs(mean(r["losses"]) - ref[i]["loss"]))
        groups[k].append(r)
        for j, f in enumerate(("top1", "top5")):
            hits[j] += abs(r[f] - ref[i][f])

    def stats(parts):
        return dict(
            targets=32 * len(parts),
            loss=mean(mean(p["losses"]) for p in parts),
            top1=sum(p["top1"] for p in parts),
            top5=sum(p["top5"] for p in parts),
        )

    return {
        **stats(rows),
        "sources": {k: stats(v) for k, v in groups.items()},
        "reference_max_window_gap": max(gap),
        "reference_abs_hit_difference": hits,
    }


def compare(left, right, limit):
    """Compare every target, including numerical differences hidden by the mean."""
    delta = []
    windows = []
    changed = {"first_sha256": 0, "rank_sha256": 0}
    for a, b in zip(left, right, strict=True):
        if (a["source"], a["position"]) != (b["source"], b["position"]):
            raise ValueError("Mismatched windows")
        gaps = [y - x for x, y in zip(a["losses"], b["losses"], strict=True)]
        windows.append(abs(mean(gaps)))
        delta.extend(gaps)
        for k in changed:
            changed[k] += int(a[k] != b[k])
    return dict(
        loss=mean(delta),
        max_token_gap=max(map(abs, delta)),
        tokens_over_limit=sum(abs(d) > limit for d in delta),
        max_window_gap=max(windows),
        windows_over_limit=sum(d > limit for d in windows),
        changed_top1_windows=changed["first_sha256"],
        changed_top5_windows=changed["rank_sha256"],
    )


def validate_design(meta):
    """Check the study plan before trusting labels, device assignments or weight names."""
    plan = read(Path(__file__).resolve().parents[1] / "configs/scoring.json")
    cfg = meta["settings"]
    if "metal" not in cfg["policies"]:
        plan["policies"].pop("metal")
    if "all_windows" in cfg:
        plan["all_windows"] = True
    if (
        canonical(cfg) != canonical(plan)
        or list(cfg["policies"]) != list(plan["policies"])
        or meta["dtype"] != "float32"
        or meta["rss_interval_ms"] != 10
        or list(meta["models"]) != list(plan["checkpoints"])
    ):
        raise ValueError("Unexpected scoring design or device order")
    manifest = Path(__file__).with_name("SHA256SUMS")
    checksums = {file: h for h, file in (s.split() for s in manifest.read_text().splitlines())}
    for family, name in plan["checkpoints"].items():
        spec = meta["models"][family]
        if (
            spec["checkpoint"] != name
            or spec["config_sha256"] != checksums[name + ".json"]
            or spec["sha256"] != checksums[name + ".safetensors"]
        ):
            raise ValueError("Expected immutable released weights and configuration")
    for key in ["selected_sha256", "rust_binary"]:
        if not re.fullmatch("[0-9a-f]{64}", meta[key]):
            raise ValueError("Invalid input or executable digest")


def summarize(site, meta, workers, ticks, scores):
    validate_design(meta)
    cfg = meta["settings"]
    policies = list(cfg["policies"])
    inputs = selection(site, meta)
    if len(inputs) != (1421 if cfg.get("all_windows") else 96):
        raise ValueError("Unexpected number of windows")
    reference = read(site / "rescore-001/report.json")
    old = {}
    for k, info in meta["models"].items():
        name = k + "-logic-python"
        saved = reference["runs"][name]
        if info["sha256"] != saved["weights_sha256"] or info["config"] != saved["config"]:
            raise ValueError("Different weights or model configuration")
        baseline = records(site / "rescore-001" / (name + ".jsonl"))
        offsets = {s: i * 128 for i, s in enumerate(saved["datasets"])}
        old[k] = [baseline[offsets[s] + pos] for s, pos in inputs]
    expected = {
        f"{m}-{trial}-{p}-{e}"
        for m in ("gpt1", "gpt2")
        for trial in range(1, 5)
        for e in ENGINES
        for p in policies
    }
    if set(workers) != expected or set(ticks) != expected or list(workers) != meta["order"]:
        raise ValueError("Missing or additional worker results")
    if {r["profile"] for r in workers.values()} != set(scores):
        raise ValueError("Unexpected score profiles")
    for fingerprint, rows in scores.items():
        if sha(canonical(rows).encode()) != fingerprint:
            raise ValueError("Score profile digest changed")
    runs = {}
    profiles = {}
    profile_family = {}
    for key, w in workers.items():
        m, num, p, e = key.split("-")
        device, batch = cfg["policies"][p]
        idx = w["profile"]
        if profile_family.setdefault(idx, m) != m:
            raise ValueError("A single quality record cannot represent different checkpoints")
        if idx not in profiles:
            profiles[idx] = profile(scores[idx], old[m], inputs)
        clock = batch_stats(ticks[key], batch, cfg, len(inputs))
        if set(w) != {"wall_s", "peak_rss_mib", "rss_samples", "profile"} or any(
            not math.isfinite(w[k]) or w[k] <= 0 for k in ("wall_s", "peak_rss_mib", "rss_samples")
        ):
            raise ValueError("Invalid worker")
        if 1000 * w["wall_s"] < clock["ms"] + clock["warmup_ms"]:
            raise ValueError("Worker shorter than its phases")
        runs[key] = {
            **w,
            **clock,
            "model": m,
            "policy": p,
            "device": device,
            "batch": batch,
            "runtime": e,
            "trial": int(num),
        }
    groups = {}
    changes = {}
    limits = cfg["loss_tolerance"]
    for model in meta["models"]:
        for i, p in enumerate(policies):
            for e in ENGINES:
                label = f"{model}-{p}-{e}"
                keys = [f"{model}-{j}-{p}-{e}" for j in range(1, 5)]
                parts = [runs[k] for k in keys]
                values = {r["profile"] for r in parts}
                if len(values) != 1:
                    raise ValueError(
                        f"Unstable predictions between repeats for {label}. Review before comparing."
                    )
                idx = parts[0]["profile"]
                groups[label] = dict(
                    profile=idx,
                    **{
                        k: percentiles([r[k] for r in parts])
                        for k in (
                            "ms",
                            "cpu_ms",
                            "wall_s",
                            "warmup_ms",
                            "targets_per_s",
                            "peak_rss_mib",
                            "cpu_us_per_target",
                        )
                    },
                    latency=percentiles(
                        [r["ms"] for key in keys for r in ticks[key] if not r["warmup"]]
                    ),
                )
                for title, before in [
                    ("previous", f"{model}-{policies[i - 1]}-{e}" if i else None),
                    ("python", f"{model}-{p}-python" if e == "rust" else None),
                ]:
                    if before is None:
                        continue
                    arch, method, engine = before.split("-")
                    prior = [runs[f"{arch}-{j}-{method}-{engine}"] for j in range(1, 5)]
                    ratios = {
                        k: percentiles([x[k] / y[k] for x, y in zip(prior, parts, strict=True)])
                        for k in ("ms", "cpu_ms", "wall_s", "peak_rss_mib")
                    }
                    changes.setdefault(label, {})[title] = dict(
                        baseline=before,
                        ratios=ratios,
                        **compare(scores[groups[before]["profile"]], scores[idx], limits),
                    )
    return dict(
        metadata=meta,
        total_s=sum(r["wall_s"] for r in runs.values()),
        runs=runs,
        profiles=profiles,
        summary=groups,
        changes=changes,
    )


def flat(report):
    records = []
    for key, r in report["runs"].items():
        quality = report["profiles"][r["profile"]]
        values = {k: v for k, v in r.items() if not isinstance(v, dict)}
        values.update({k: quality[k] for k in ("targets", "loss", "top1", "top5")})
        for clock in CLOCKS:
            for q in ("p50", "p95", "p99"):
                values[f"{q}_{clock}"] = r[clock + "_percentiles"][q]
        name = "-".join([r["model"], r["policy"], r["runtime"]])
        for title in ("previous", "python"):
            ref = report["changes"].get(name, {}).get(title)
            if ref:
                model, policy, engine = ref["baseline"].split("-")
                prev = report["runs"][f"{model}-{r['trial']}-{policy}-{engine}"]
            for c in ("ms", "cpu_ms", "wall_s"):
                values[f"ratio_{title}_over_current_{c}"] = prev[c] / r[c] if ref else ""
        records.append({"run": key, **values})
    stream = io.StringIO()
    out = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(records)
    return stream.getvalue()


def dataset_csv(report, profiles):
    """One quality observation per condition and source, without multiplying it by four timing trials."""
    groups = {}
    for fingerprint, windows in profiles.items():
        grouped = defaultdict(list)
        for window in windows:
            grouped[window["source"]].append(window)
        groups[fingerprint] = grouped
    settings = report["metadata"]["settings"]
    limit = settings["loss_tolerance"]
    rows = []
    for label, group in report["summary"].items():
        model, policy, engine = label.split("-")
        key = group["profile"]
        device, batch = settings["policies"][policy]
        for source, score in report["profiles"][key]["sources"].items():
            sample = groups[key][source]
            n = score["targets"]
            rec = dict(
                study="scoring-002" if settings.get("all_windows") else STUDY,
                model=model,
                runtime=engine,
                policy=policy,
                device=device,
                batch=batch,
                source=source,
                windows=len(sample),
                targets=n,
                loss_nats=score["loss"],
                top1_hits=score["top1"],
                top5_hits=score["top5"],
                top1_pct=100 * score["top1"] / n,
                top5_pct=100 * score["top5"] / n,
                profile_sha256=key,
                tolerance_nats=limit,
            )
            for contrast in ("previous", "python"):
                change = report["changes"].get(label, {}).get(contrast)
                baseline = change["baseline"] if change else ""
                rec[contrast + "_baseline"] = baseline
                if change:
                    prior = report["summary"][baseline]["profile"]
                    diff = compare(groups[prior][source], sample, limit)
                    stats = report["profiles"][prior]["sources"][source]
                for field in (
                    "loss",
                    "max_token_gap",
                    "tokens_over_limit",
                    "max_window_gap",
                    "windows_over_limit",
                    "changed_top1_windows",
                    "changed_top5_windows",
                ):
                    name = "loss_delta_nats" if field == "loss" else field
                    rec[contrast + "_" + name] = diff[field] if change else ""
                for k in ("top1", "top5"):
                    rec[contrast + "_" + k + "_hit_delta"] = score[k] - stats[k] if change else ""
            rows.append(rec)
    stream = io.StringIO()
    output = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    output.writeheader()
    output.writerows(rows)
    return stream.getvalue()


def export(source, site):
    """Use the private files here only. Serialize timings, loss values, counts and digests."""
    import numpy as np
    from safetensors.numpy import load_file

    meta = read(source / "metadata.json")
    validate_design(meta)
    selected = selection(site, meta)
    path = source / "selected.safetensors"
    if sha(path.read_bytes()) != meta["selected_sha256"]:
        raise ValueError("Changed test sample")
    ids = load_file(path)["ids"]
    if ids.shape != (len(selected), 33) or ids.dtype != np.int64 or ids.min() < 0 or ids.max() >= 40478:
        raise ValueError("Unexpected scoring data")
    targets = ids[:, 1:].reshape(-1)
    workers = {}
    scores = {}
    timings = defaultdict(list)
    for key in meta["order"]:
        if not re.fullmatch("gpt[12]-[1-4]-(single|batch|metal)-(python|rust)", key):
            raise ValueError("Unexpected worker key")
        worker = read(source / (key + ".json"))
        trace = source / (key + ".jsonl")
        if sha(trace.read_bytes()) != worker.pop("sha256"):
            raise ValueError("Raw trace changed")
        losses = []
        ranks = []
        for r in records(trace):
            n = r["rows"] * 32
            ll = r.pop("losses")
            rank = r.pop("ranks")
            if (
                len(ll) != n
                or any(not math.isfinite(x) or x < 0 for x in ll)
                or len(rank) != 5 * n
                or any(type(k) != int or k < 0 or k >= 40478 for k in rank)
            ):
                raise ValueError("Bad output dimensions or token rank")
            if not r["warmup"]:
                losses.extend(ll)
                ranks.extend(rank)
            timings[key].append(r)
        # Rust writes the shortest decimal representation of each f32. Convert
        # both traces to FP32 before comparing the actual returned values.
        ll = np.array(losses, dtype=np.float32).reshape(len(selected), 32)
        top = np.array(ranks, dtype="<i4").reshape(len(selected), 32, 5)
        if np.any(np.diff(np.sort(top, axis=2), axis=2) == 0):
            raise ValueError("Repeated token in top five")
        hits = top == targets.reshape(len(selected), 32, 1)
        rows = [
            dict(
                source=s,
                position=pos,
                losses=ll[i].tolist(),
                top1=int(hits[i, :, 0].sum()),
                top5=int(hits[i].sum()),
                first_sha256=sha(top[i, :, 0].tobytes()),
                rank_sha256=sha(top[i].tobytes()),
            )
            for i, (s, pos) in enumerate(selected)
        ]
        fingerprint = sha(canonical(rows).encode())
        scores[fingerprint] = rows
        workers[key] = dict(**worker, profile=fingerprint)
    report = summarize(site, meta, workers, timings, scores)
    return report, timings, scores


def audit(site, study=STUDY):
    folder = site / study
    main = read(folder / "report.json")
    if (study == "scoring-002") != bool(main["metadata"]["settings"].get("all_windows")):
        raise ValueError("Wrong test size for study")
    ticks = defaultdict(list)
    scores = {}
    for obs in records(folder / "observations.jsonl"):
        ticks[obs.pop("run")].append(obs)
    for group in records(folder / "scores.jsonl"):
        key = group["sha256"]
        if set(group) != {"sha256", "windows"}:
            raise ValueError("Unexpected fields in score profile")
        if key in scores:
            raise ValueError("Repeated score profile")
        scores[key] = group["windows"]
    workers = {
        key: {f: r[f] for f in ("wall_s", "peak_rss_mib", "rss_samples", "profile")}
        for key, r in main["runs"].items()
    }
    rebuilt = summarize(site, main["metadata"], workers, ticks, scores)
    if canonical(main) != canonical(rebuilt) or flat(rebuilt) != (folder / "runs.csv").read_text():
        raise ValueError("Rebuilt measurement differs from public report")
    if dataset_csv(rebuilt, scores) != (folder / "datasets.csv").read_text():
        raise ValueError("Dataset table differs from per-window observations")
    return main


def publish(source, site):
    report, timings, scores = export(source, site)
    study = "scoring-002" if report["metadata"]["settings"].get("all_windows") else STUDY
    target = site / study
    if target.exists() or target.is_symlink():
        raise FileExistsError("Keep original results and choose a fresh site directory")
    with TemporaryDirectory(dir=site) as tmp:
        stage = Path(tmp) / study
        stage.mkdir()
        (stage / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        (stage / "runs.csv").write_text(flat(report))
        (stage / "datasets.csv").write_text(dataset_csv(report, scores))
        (stage / "observations.jsonl").write_text(
            "".join(canonical(dict(run=k, **r)) + "\n" for k in timings for r in timings[k])
        )
        (stage / "scores.jsonl").write_text(
            "".join(canonical(dict(sha256=k, windows=v)) + "\n" for k, v in scores.items())
        )
        stage.rename(target)
    return audit(site, study)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, default=Path("docs/studies"))
    parser.add_argument("--export", type=Path)
    parser.add_argument(
        "--study",
        choices=("scoring-001", "scoring-002"),
        default=STUDY,
        help="ID to audit when not exporting",
    )
    args = parser.parse_args()
    record = publish(args.export, args.site) if args.export else audit(args.site, args.study)
    print(
        len(record["runs"]),
        "scoring workers verified,",
        len(record["profiles"]),
        "score profiles,",
        round(record["total_s"], 2),
        "worker seconds",
    )
    for k, v in record["summary"].items():
        prior = record["changes"].get(k, {}).get("previous")
        ratio = prior["ratios"]["ms"]["median"] if prior else 1.0
        print(
            k,
            round(v["targets_per_s"]["median"], 1),
            "targets/s",
            round(ratio, 3),
            "x prior, max token loss gap",
            round(prior["max_token_gap"], 7) if prior else 0,
        )

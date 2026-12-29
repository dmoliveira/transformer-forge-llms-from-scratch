"""Restore fixed input margins for the exploratory reference-bank replay."""

import hashlib
import json
from itertools import product
from pathlib import Path

CONFIG = Path("configs/prior-001.json")
REFERENCE = Path("docs/studies/calibration-001")
TEST = Path("docs/studies/contextual-001")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def names(cfg):
    return [
        f"{trainer}-{engine}"
        for trainer, engine in product(cfg["models"], cfg["engines"])
    ]


def reference(cfg, site=REFERENCE):
    record = site / "report.json"
    if digest(record) != cfg["reference_report_sha256"]:
        raise ValueError("Reference report differs from frozen selection")
    previous = read(record)
    path = site / "margins.jsonl"
    if (
        digest(path) != cfg["reference_margins_sha256"]
        or digest(path) != previous["files"][path.name]
    ):
        raise ValueError("The calibration scores changed")
    series = {f"256-{name}": [] for name in names(cfg)}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["split"] == "calibration" and row["run"] in series:
                bank = series[row["run"]]
                if row["index"] != len(bank):
                    raise ValueError("Calibration questions out of order")
                # Use only the physical margin. The truth field is deliberately ignored.
                bank.append(row["margin"])
    if any(len(values) != cfg["focus"] for values in series.values()) or any(
        n % 2 or n < 2 or n > cfg["focus"] for n in cfg["sizes"]
    ):
        raise ValueError("Incomplete reference pairs")
    return {
        f"{name}-{n}": series["256-" + name][:n]
        for name in names(cfg)
        for n in cfg["sizes"]
    }


def test_bank(cfg, site=TEST):
    report = read(site / "report.json")
    previous = read(REFERENCE / "report.json")
    meta = report["metadata"]
    if (
        meta["previous_sha256"] != cfg["reference_report_sha256"]
        or meta["settings"]["study"] != cfg["test_study"]
    ):
        raise ValueError("Unexpected test bank")
    for key in cfg["models"]:
        if meta["models"]["256-" + key] != previous["metadata"]["models"]["256-" + key]:
            raise ValueError("Models differ between studies")
    path = site / "margins.jsonl"
    if digest(path) != report["files"][path.name]:
        raise ValueError("Test scores changed")
    groups = {name: [] for name in names(cfg)}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["setting"].startswith("none-"):
                name = row["setting"][5:]
                if row["index"] != len(groups[name]):
                    raise ValueError("Test questions out of order")
                groups[name].append((row["physical"], row["truth"]))
    labels = [y for _, y in next(iter(groups.values()))]
    if (
        len(labels) != 2 * cfg["test_theories"]
        or any([y for _, y in v] != labels for v in groups.values())
        or any(y + z != 1 for y, z in zip(labels[::2], labels[1::2], strict=True))
    ):
        raise ValueError("Missing or unmatched claims")
    return report, groups


def inputs(cfg, shifts, bank):
    return {
        f"{name}-{n}": [shifts[f"{name}-{n}"], *[m for m, _ in bank[name]]]
        for name in names(cfg)
        for n in cfg["sizes"]
    }

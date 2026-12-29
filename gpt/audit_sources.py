"""Verify recorded study source hashes against immutable, local Git objects."""

import hashlib
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Single-revision tests record only the files participating in the experiment.
STUDIES = {
    "decisions-001": "831765b",
    "decisions-002": "0286b80",
    "rules-001": "701d191",
    "steps-001": "86ddac2",
    "arithmetic-001": "86ddac2",
    "arithmetic-002": "f59449e",
    "active-001": "003085d",
    "decoding-001": "bcb04cf",
    "decoding-002": "53f3e53",
    "devices-001": "9bb5592",
    "rescore-001": "7fae1cd",
    "packing-001": "a31a511",
    "sampling-001": "a8438ff",
    "whole-001": "4081292",
    "scoring-001": "45eb589",
    "scoring-002": "a89d6b5",
    "prompt-001": "6b8c51d",
    "prompt-002": "69f7264",
    "practice-001": "13c3ed7",
    "rehearsal-001": "f35a9ed",
    "curriculum-001": "f10d523",
    "bpe-001": "38df778",
    "dsir-001": "0f424ff",
    "calibration-001": "2fd2f49",
    "contextual-001": "d9f8eeb",
    "prior-001": "cebc523",
    "moment-001": "baa6d8d",
    "projection-001": "58fef24",
    "adapter-001": "0e5fd71",
}
# paired-006 recorded the entire source tree. These edits were present during
# collection, outside the model/training/runtime modules.
EXTRAS = {
    "gpt/arithmetic_report.py",
    "gpt/arithmetic_study.py",
    "gpt/blend_probe.py",
    "gpt/choice_report.py",
    "gpt/loss_intervals.py",
    "gpt/report.py",
    "gpt/rule_report.py",
    "gpt/rule_study.py",
}


def check(revision, hashes):
    if not re.fullmatch(r"[a-f0-9]{7,40}", revision) or not hashes:
        raise ValueError("Expected a Git commit and at least one source checksum")
    # Read from the object store without checking out or executing old code.
    keys = list(hashes)
    permitted = re.compile(
        r"(?:gpt|rust)/[-a-zA-Z0-9_./]+|configs/(?:curriculum|bpe|dsir|calibration|contextual|prior|moment|projection|adapter|horizon)-001[.]json"
        r"|(?:DSIR|CALIBRATION|CONTEXTUAL|PRIOR|MOMENT|PROJECTION|ADAPTER|HORIZON)_PLAN[.]md"
    )
    if any(not permitted.fullmatch(k) or ".." in k for k in keys):
        raise ValueError("Unexpected source path")
    req = "".join(f"{revision}:{k}\n" for k in keys)
    raw = subprocess.check_output(["git", "cat-file", "--batch"], input=req.encode("ascii"), cwd=ROOT)
    offset = 0
    diff = defaultdict(list)
    for k in keys:
        end = raw.index(b"\n", offset)
        header = raw[offset:end].split()
        offset = end + 1
        if header[-1] == b"missing":
            diff["missing"].append(k)
            continue
        if len(header) != 3 or header[1] != b"blob":
            raise ValueError(f"Unexpected object for {k}")
        size = int(header[-1])
        blob = raw[offset : offset + size]
        offset += size + 1
        if hashlib.sha256(blob).hexdigest() != hashes[k]:
            diff["changed"].append(k)
    return set(diff["missing"] + diff["changed"])


def audit():
    def read(section, study):
        path = ROOT / "docs" / section / study / "report.json"
        return json.loads(path.read_text())["metadata"]

    if not (ROOT / ".git").exists():
        raise SystemExit("Run in a Git checkout with the full history.")
    for study, rev, file in (
        ("window-audit-001", "7fae1cd", "gpt/window_audit.py"),
        ("coverage-001", "7b110e4", "gpt/whole_windows.py"),
    ):
        report = ROOT / "docs/studies" / study / "report.json"
        script = json.loads(report.read_text())["script_sha256"]
        if check(rev, {file: script}):
            raise ValueError(f"{study} script differs from the recorded revision")
        print(f"{study} · {rev} · script matches")
    for study, rev in STUDIES.items():
        hashes = read("studies", study)["sources"]
        mismatch = check(rev, hashes)
        if mismatch:
            raise ValueError(f"Check Git history and sources for {study}: {sorted(mismatch)}")
        print(f"{study} · {rev} · all {len(hashes)} files match")
    for study in ("paired-005", "paired-006"):
        meta = read("experiments", study)
        rev, hashes = meta["git_base"], meta["source_hashes"]
        mismatch = check(rev, hashes)
        expected = EXTRAS if study == "paired-006" else set()
        if mismatch != expected:
            raise ValueError(f"Unexpected file differences in {study}: {sorted(mismatch ^ expected)}")
        print(f"{study} · {rev[:7]} · {len(hashes) - len(mismatch)} of {len(hashes)} files match")
        for path in sorted(mismatch):
            print(f"  outside the base revision · {path}")


if __name__ == "__main__":
    audit()

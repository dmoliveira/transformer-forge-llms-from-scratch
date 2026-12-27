"""Build a supplementary, query-free training stream of verified RuleTaker steps."""

import argparse
import json
import shutil
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq

from .deduction import PACK as BASE_PACK
from .deduction import RAW, SOURCE, partition, theory_id
from .library import checksum, mirror
from .proof import Indeterminate, lesson, solve
from .tokenizer import SHA256, load_tokenizer

PACK = Path("packed/proofs/v1")
SPLITS = ("train", "validation")
FILENAMES = tuple(
    map(
        Path,
        [
            "tokenizer.json",
            "deduction.json",
            "index.html",
            "steps-train.jsonl",
            "steps-validation.jsonl",
            "requirements.json",
        ],
    )
) + tuple(PACK / name for name in ("manifest.json", "train.bin", "validation.bin"))


def theories(path):
    """Select unique normalized theories. Never read a question or label column."""
    seen = set()
    last = None
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=1024, columns=["context"], use_threads=False
    ):
        for text in batch.column(0).to_pylist():
            if text == last:
                continue
            last = text
            context = " ".join(text.split())
            key = theory_id(context)
            if key in seen:
                continue
            seen.add(key)
            split = partition(key)
            if split in SPLITS:
                yield split, key, context


def antecedents(rule):
    """Record only two positive properties of one subject. Exclude relations and repetitions."""
    if len(rule.body) != 2:
        return None
    a, b = rule.body
    if (
        a.negated
        or b.negated
        or a.atom.obj
        or b.atom.obj
        or a.atom.subject != b.atom.subject
        or a.atom.predicate == b.atom.predicate
    ):
        return None
    return tuple(sorted((a.atom.predicate, b.atom.predicate)))


def create(source, folder):
    manifest = json.loads((source / BASE_PACK / "manifest.json").read_text())
    if (
        manifest["source"] != SOURCE
        or checksum(source / RAW) != SOURCE["shard"]["lfs"]["sha256"]
        or checksum(source / "tokenizer.json") != SHA256
    ):
        raise ValueError("Unexpected source or tokenizer")
    shutil.copyfile(source / "tokenizer.json", folder / "tokenizer.json")
    (folder / "deduction.json").write_text(json.dumps(SOURCE, indent=2) + "\n")
    tok = load_tokenizer(folder)
    target = folder / PACK
    target.mkdir(parents=True)
    stats = {
        s: {
            "theories": 0,
            "indeterminate": 0,
            "without_steps": 0,
            "documents": 0,
            "steps": 0,
            "depth": Counter(),
            "fits": Counter({str(w): 0 for w in (32, 128, 256, 512)}),
        }
        for s in SPLITS
    }
    requirements = Counter()
    with ExitStack() as stack:
        tokens = {s: stack.enter_context((target / f"{s}.bin").open("wb")) for s in SPLITS}
        traces = {s: stack.enter_context((folder / f"steps-{s}.jsonl").open("w")) for s in SPLITS}
        for number, (split, key, context) in enumerate(theories(source / RAW), 1):
            summary = stats[split]
            summary["theories"] += 1
            if number % 5000 == 0:
                print(number, "theories", stats["train"]["steps"], "training deductions", flush=True)
            try:
                known = solve(context)
            except Indeterminate:
                summary["indeterminate"] += 1
                continue
            text = lesson(context, known)
            if not text:
                summary["without_steps"] += 1
                continue
            steps = [p for p in known.values() if p.level]
            ids = tok.encode(text).ids
            if 40477 in ids or max(ids) >= 40478:
                raise ValueError("Unexpected token in a proof")
            tokens[split].write(np.array([*ids, 40477], dtype="<u2").tobytes())
            traces[split].write(
                json.dumps({"theory_id": key.hex(), "steps": len(steps), "text": text}) + "\n"
            )
            summary["documents"] += 1
            summary["steps"] += len(steps)
            summary["depth"].update(str(p.level) for p in steps)
            for w in summary["fits"]:
                summary["fits"][w] += int(len(ids) <= int(w))
            if split == "train":
                requirements.update(pair for p in steps if (pair := antecedents(p.rule)))
    for split, s in stats.items():
        if (
            s["theories"] != manifest["sampling"]["theories"][split]
            or s["documents"] == 0
            or s["theories"] != s["documents"] + s["indeterminate"] + s["without_steps"]
        ):
            raise ValueError("Incomplete proof data")
    keys = [[*key, n] for key, n in sorted(requirements.items())]
    (folder / "requirements.json").write_text(json.dumps(keys, indent=2) + "\n")
    info = {
        "format": 1,
        "source": SOURCE,
        "tokenizer_sha256": SHA256,
        "derived_from": "ruletaker",
        "code": {
            name: checksum(Path(name))
            for name in ("gpt/proof.py", "gpt/proof_data.py", "gpt/deduction.py")
        },
        "documents": {s: stats[s]["documents"] for s in SPLITS},
        "tokens": {s: (target / f"{s}.bin").stat().st_size // 2 for s in SPLITS},
        "checksums": {s: checksum(target / f"{s}.bin") for s in SPLITS},
        "steps_sha256": {s: checksum(folder / f"steps-{s}.jsonl") for s in SPLITS},
        "requirements_sha256": checksum(folder / "requirements.json"),
        "requirement_pairs": len(keys),
        "sampling": stats,
    }
    (target / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    index(folder, info)
    lines = [f"{checksum(folder / name)}  {name}" for name in FILENAMES]
    (folder / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    return info


def index(folder, info):
    rows = "".join(
        f"<tr><th>{s}</th><td>{v['documents']:,}</td><td>{v['steps']:,}</td>"
        f'<td>{info["tokens"][s]:,}</td><td><a href="steps-{s}.jsonl">Read steps</a> · '
        f'<a href="{PACK}/{s}.bin">Token IDs</a></td></tr>'
        for s, v in info["sampling"].items()
    )
    (folder / "index.html").write_text(f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Proof steps · Transformer Forge</title>
<style>
body{{margin:6vh auto;padding:0 5%;max-width:880px;background:#09111d;color:#e5ecfa;font:17px/1.65 system-ui}}
small{{color:#ffa357;letter-spacing:.1em}}h1{{line-height:1.1;font-size:clamp(2.4rem,7vw,4.5rem)}}
a{{color:#83dce8}}strong{{color:#6de3c3}}div,pre{{overflow:auto}}
table{{width:100%;text-align:left;border-collapse:collapse}}th,td{{padding:.6rem;border-bottom:1px solid #344556}}
pre{{padding:1rem;background:#142130;border-radius:.8rem}}
</style>
<small>TRANSFORMER FORGE / LOGIC</small>
<h1>Follow the deductions</h1>
<p><strong>{info["sampling"]["train"]["steps"]:,} training steps of reasoning</strong> from the
<a href="https://huggingface.co/datasets/tasksource/ruletaker">RuleTaker</a> training shard.
Each example lists a theory followed by deductions with sentence numbers and supporting conditions.
This material reuses theories in the existing collection. No test theory, question or answer label enters this directory.</p>
<div><table><tr><th>Split</th><th>Theories</th><th>Deductions</th><th>Tokens</th><th>Files</th></tr>{rows}</table></div>
<p>In a negative condition, a missing positive fact counts as false after inference. Cases without a consistent solution or new deductions are excluded. The data are derived locally under the source card’s Apache-2.0 terms.</p>
<p>From the project root with the library linked, try this short training run.</p>
<pre>python -m gpt.train --root datasets/extended/proofs --sources proofs --config configs/gpt2-256.json --steps 50 --output runs/proof-lesson</pre>
<p><a href="{PACK}/manifest.json">Manifest</a> · <a href="SHA256SUMS">Checksums</a> ·
<a href="https://doi.org/10.24963/ijcai.2020/537">Research paper</a> ·
<a href="https://github.com/dmoliveira/transformer-forge-llms-from-scratch">Source code</a></p></html>
""")


def files(folder):
    expected = [f"{checksum(folder / n)}  {n}" for n in FILENAMES]
    if (folder / "SHA256SUMS").read_text().splitlines() != expected:
        raise ValueError("Changed proof library")
    for name in (*FILENAMES, Path("SHA256SUMS")):
        file = folder / name
        if file.is_symlink() or not file.is_file():
            raise ValueError("Invalid library entry")
        yield file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("datasets/extended/deduction"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mirror", type=Path, help="Existing destination directory")
    args = p.parse_args()
    output = args.output
    if not output.exists():
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as tmp:
            stage = Path(tmp) / "proofs"
            stage.mkdir()
            create(args.source, stage)
            stage.rename(output)
    list(files(output))
    info = json.loads((output / PACK / "manifest.json").read_text())
    if info["source"] != SOURCE or info["tokenizer_sha256"] != SHA256:
        raise ValueError("Unexpected local proof dataset")
    print(info["tokens"], info["sampling"], info["requirement_pairs"], flush=True)
    if args.mirror:
        mirror(output, args.mirror, files=files)
        print(
            "Verified",
            sum(1 for _ in files(output)),
            "files",
            sum(p.stat().st_size for p in files(output)),
            "bytes",
        )


if __name__ == "__main__":
    main()

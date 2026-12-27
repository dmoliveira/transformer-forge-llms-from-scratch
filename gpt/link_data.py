"""Make one training root for the four original samples, eight new sources and RuleTaker."""

import argparse
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .deduction import SOURCE
from .library import SOURCES, checksum, mirror
from .prepare import CATALOG
from .tokenizer import SHA256

CORE = json.loads((Path(__file__).parents[1] / "datasets/core-snapshot.json").read_text())
NAMES = (*CORE, *SOURCES, "ruletaker")


def keep_validation(data, expected):
    """Match the benchmark's first-half split exactly. Do not copy the second half."""
    ends = np.flatnonzero(data == 40477)
    if len(ends) != expected or expected % 2 or expected < 2 or ends[-1] != len(data) - 1:
        raise ValueError("Expected an even number of complete held-out records")
    return data[: ends[expected // 2 - 1] + 1]


def base_files(root):
    for name in CORE:
        for f in ("train.bin", "validation.bin", "manifest.json"):
            yield root / "packed" / name / "v1" / f
    yield root / "SHA256SUMS"


def add_base(src, library):
    """Pin the precise 3M-token snapshots used in the paired suite. No raw records are copied."""
    if not library.is_dir() or not (library / "inventory.json").is_file():
        raise ValueError("Mount and select a verified extension library first")
    dest = library / "core"
    if dest.is_symlink():
        raise ValueError("Core storage must be inside the library")
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for name, pin in CORE.items():
            path = src / "packed" / name / "sample"
            manifest = json.loads((path / "manifest.json").read_text())
            if (
                manifest["source"] != CATALOG[name]
                or manifest["tokenizer_sha256"] != SHA256
                or pin["revision"] != manifest["source"]["revision"]
                or any(pin[k] != manifest[k] for k in ("file", "sha256"))
                or checksum(path / "train.bin") != pin["packed_sha256"]
                or checksum(path / "validation.bin") != pin["held_out_sha256"]
                or pin["train_documents"] != manifest["documents"]["train"]
            ):
                raise ValueError(f"Use the matched core snapshot for {name}")
            target = stage / "packed" / name / "v1"
            target.mkdir(parents=True)
            shutil.copyfile(path / "train.bin", target / "train.bin")
            valid = keep_validation(np.fromfile(path / "validation.bin", dtype="<u2"), 256)
            valid.tofile(target / "validation.bin")
            manifest["tokens"]["validation"] = len(valid)
            manifest["documents"]["validation"] = pin["validation_documents"]
            manifest["checksums"] = {
                "train": pin["packed_sha256"],
                "validation": checksum(target / "validation.bin"),
            }
            (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        lines = [
            f"{checksum(p)}  {p.relative_to(stage)}\n"
            for p in base_files(stage)
            if p.name != "SHA256SUMS"
        ]
        (stage / "SHA256SUMS").write_text("".join(lines))
        dest.mkdir(exist_ok=True)
        mirror(stage, dest, files=base_files)


def layout(library, name):
    if name in CORE:
        return library / "core", CATALOG[name]
    if name == "proofs":
        return library / "proofs", SOURCE
    if name == "ruletaker":
        return library / "deduction", SOURCE
    return library, SOURCES[name]


def build(library, output, include_proofs=False):
    if output.exists() or output.is_symlink():
        raise FileExistsError("Choose a fresh local output. Existing data will not be replaced.")
    if output.resolve().is_relative_to(library.resolve()):
        raise ValueError("Place the link directory outside the mounted library")
    if not library.is_dir() or checksum(library / "tokenizer.json") != SHA256:
        raise ValueError("Missing or incompatible library")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".forge-staging-") as tmp:
        stage = Path(tmp) / "combined"
        stage.mkdir()
        total, rows, summary = 0, [], {}
        names = (*NAMES, "proofs") if include_proofs else NAMES
        for name in names:
            parent, source = layout(library, name)
            path = parent / "packed" / name / "v1"
            if not path.is_dir() or not path.resolve().is_relative_to(library.resolve()):
                raise ValueError(f"Missing or external directory for {name}")
            info = json.loads((path / "manifest.json").read_text())
            if info["source"] != source or info["tokenizer_sha256"] != SHA256:
                raise ValueError(f"Source mismatch for {name}")
            for split in ("train", "validation"):
                f = path / (split + ".bin")
                if (
                    f.is_symlink()
                    or f.stat().st_size != 2 * info["tokens"][split]
                    or checksum(f) != info["checksums"][split]
                ):
                    raise ValueError(f"Checksum or length mismatch for {name}/{split}")
            if name in CORE and info["checksums"]["train"] != CORE[name]["packed_sha256"]:
                raise ValueError(f"Wrong core version for {name}")
            target = stage / "packed" / name / "v1"
            target.mkdir(parents=True)
            # Target and final path have different parents. Calculate from the final directory.
            base = (output / "packed" / name / "v1").absolute()
            (target / "train.bin").symlink_to(os.path.relpath((path / "train.bin").absolute(), base))
            valid = np.fromfile(path / "validation.bin", dtype="<u2")
            reserved = info["documents"]["validation"]
            if name in SOURCES:
                if reserved != 256:
                    raise ValueError("Use the standard 256-record extension holdout")
                valid = keep_validation(valid, reserved)
                reserved //= 2
            if name in CORE and reserved != CORE[name]["validation_documents"]:
                raise ValueError("Unexpected core validation size")
            valid.tofile(target / "validation.bin")
            count = info["tokens"]["train"]
            total += count
            record = dict(
                source=source,
                tokenizer_sha256=SHA256,
                file=name + "/v1",
                tokens=dict(train=count, validation=len(valid)),
                documents=dict(train=info["documents"]["train"], validation=reserved),
                checksums=dict(
                    train=info["checksums"]["train"], validation=checksum(target / "validation.bin")
                ),
            )
            if name == "proofs":
                if info.get("derived_from") != "ruletaker":
                    raise ValueError("Unrecognized proof provenance")
                record["derived_from"] = "ruletaker"
            (target / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")
            rows.append(
                f'<tr><td><a href="packed/{name}/v1/manifest.json">{name}</a></td><td>{count:,}</td>'
                f'<td>{reserved:,}</td><td><a href="https://huggingface.co/datasets/{source["repo"]}">Source</a></td></tr>'
            )
            summary[name] = record
        info = dict(training_tokens=total, sources=summary)
        note, example = "", "pg19 finemath ruletaker"
        if include_proofs:
            info["derived_training_tokens"] = summary["proofs"]["tokens"]["train"]
            note = (f'<p>The total includes {info["derived_training_tokens"]:,} tokens of proof steps '
                    'derived from RuleTaker. These steps reuse training theories.</p>')
            example += " proofs"
        (stage / "inventory.json").write_text(json.dumps(info, indent=2) + "\n")
        example_dir = "datasets/combined" if output == Path("datasets/combined") else "YOUR_DATA_ROOT"
        if output == Path("datasets/with-proofs"):
            example_dir = "datasets/with-proofs"
        (stage / "index.html").write_text(
            f"""<!doctype html><html lang="en"><meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>All training sources · Transformer Forge</title>
        <style>body{{background:#0c151f;color:#e5eff6;font:17px/1.55 system-ui;margin:6vh auto;width:90%;max-width:900px}}
        small{{color:#ffbb7a}}h1{{font-size:clamp(2rem,7vw,4rem);letter-spacing:-.055em;line-height:1;margin:.5em 0}}
        a{{color:#70e7cd}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
        div,pre{{overflow:auto}}td,th{{border-bottom:1px solid #304453;padding:.6em;text-align:right}}
        :is(th,td):first-child{{text-align:left}}th,p{{color:#c4d4df}}pre{{padding:1em;background:#142433;border-radius:12px}}</style>
        <small>TRANSFORMER FORGE / LOCAL TRAINING</small><h1>{total:,} tokens</h1>
        <p>Training files stay on the mounted library drive. Validation excludes the test records.
        Each source name opens its manifest. The total counts available training tokens.</p>{note}
        <div><table><thead><tr><th>Key</th><th>Training tokens</th><th>Validation records</th><th>Terms</th></tr></thead>
        <tbody>{"".join(rows)}</tbody></table></div>
        <p>From the repository root, choose the sources you want. Sampling weights follow the number of available windows.</p>
        <pre>python -m gpt.train --root {example_dir} --config configs/gpt2-256.json --sources {example} --steps 50 --output runs/first-combined</pre>
        <p><a href="inventory.json">Save inventory</a> · <a href="https://dmoliveira.github.io/transformer-forge-llms-from-scratch/data.html">Training library</a></p></html>"""
        )
        stage.rename(output)
    print(f"Linked {len(names)} streams and {total:,} training IDs to {output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, default=Path("datasets/extended"))
    p.add_argument(
        "--add-base", type=Path, help="Copy the verified original four samples into the mounted library"
    )
    p.add_argument("--include-proofs", action="store_true", help="Also link the derived RuleTaker steps")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.add_base:
        add_base(a.add_base, a.library)
    dest = a.output or Path("datasets/with-proofs" if a.include_proofs else "datasets/combined")
    build(a.library, dest, a.include_proofs)

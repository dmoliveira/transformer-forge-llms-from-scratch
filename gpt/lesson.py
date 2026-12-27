"""Package a small private, offline training lesson from the verified 14-stream library."""

import argparse
import html
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from safetensors.numpy import load_file

from .library import checksum, mirror
from .link_data import CORE, NAMES
from .tokenizer import SHA256

LABELS = {
    "tinystories": "TinyStories",
    "wiki": "English Wikipedia",
    "books": "English-PD · original",
    "edu": "FineWeb-Edu",
    "openbooks": "English-PD · extra",
    "pg19": "PG-19",
    "finemath": "FineMath 4+",
    "openmath": "OpenMathInstruct-2",
    "gsm8k": "GSM8K",
    "arc_easy": "ARC Easy",
    "arc_hard": "ARC Challenge",
    "synlogic": "SynLogic Easy",
    "ruletaker": "RuleTaker",
    "proofs": "RuleTaker · derived steps",
}
ASSETS = ("windows.safetensors", "manifest.json", "inventory.json", "SHA256SUMS", "index.html")


def entries(root):
    return (root / f for f in ASSETS)


def package(root, plan, dest):
    names = (*NAMES, "proofs")
    inv = json.loads((root / "inventory.json").read_text())
    sources = inv["sources"]
    info = json.loads((plan / "manifest.json").read_text())
    spec = info["recipe"]
    windows = plan / "windows.safetensors"
    if (
        set(sources) != set(names)
        or spec["sources"] != list(names)
        or spec.get("sampling") != "balanced"
        or spec["tokenizer_sha256"] != SHA256
        or spec["hashes"] != [sources[k]["checksums"] for k in names]
        or checksum(windows) != info["sha256"]
        or windows.stat().st_size != info["bytes"]
    ):
        raise ValueError("Lesson plan and inventory do not match")
    data = load_file(windows)
    shapes = {"train": (56, 1, 257), "validation": (14, 257)}
    if set(data) != set(shapes):
        raise ValueError("Unexpected lesson tensors")
    for key, shape in shapes.items():
        if (
            info["windows"][key] != dict.fromkeys(names, 4 if key == "train" else 1)
            or data[key].shape != shape
            or str(data[key].dtype) != "int64"
            or data[key].min() < 0
            or data[key].max() >= 40478
        ):
            raise ValueError("Unexpected lesson window layout")
    total = sum(v["tokens"]["train"] for v in sources.values())
    derived = sources["proofs"]["tokens"]["train"]
    if (
        sources["proofs"].get("derived_from") != "ruletaker"
        or total != inv["training_tokens"]
        or derived != inv["derived_training_tokens"]
        or spec["step_seed"] != 73
    ):
        raise ValueError("Incomplete proof provenance or mismatched token counts")
    maximum = max(v["tokens"]["train"] for v in sources.values())
    cards = []
    for name in names:
        path = (
            "core/" if name in CORE else {"ruletaker": "deduction/", "proofs": "proofs/"}.get(name, "")
        )
        count = sources[name]["tokens"]["train"]
        cards.append(
            f'<a class="stream" href="../../{path}packed/{name}/v1/manifest.json">'
            f"<strong>{html.escape(LABELS[name])}</strong><span>{count:,} tokens ↗</span>"
            f'<i style="width:{100 * count / maximum:.3f}%"></i></a>'
        )
    page = Path(__file__).parents[1] / "datasets/lesson.html.in"
    body = page.read_text()
    for key, value in {
        "STREAMS": "".join(cards),
        "TOTAL": f"{total:,}",
        "ORIGINAL": f"{total - derived:,}",
        "PROOFS": f"{derived:,}",
        "SIZE": f"{info['bytes']:,}",
        "SHA256": info["sha256"],
    }.items():
        body = body.replace("[[" + key + "]]", value)
    if "[[" in body:
        raise ValueError("Unresolved page fields")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Pick a fresh lesson folder")
    with TemporaryDirectory(dir=dest.parent, prefix=".forge-staging-") as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        for source in (windows, plan / "manifest.json", root / "inventory.json"):
            shutil.copyfile(source, stage / source.name)
        (stage / "index.html").write_text(body)
        hashes = "".join(f"{checksum(p)}  {p.name}\n" for p in entries(stage) if p.name != "SHA256SUMS")
        (stage / "SHA256SUMS").write_text(hashes)
        stage.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/with-proofs"))
    parser.add_argument("--plan", type=Path, default=Path("runs/lesson-balanced"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mirror", type=Path, help="Existing mounted library root")
    args = parser.parse_args()
    package(args.root, args.plan, args.output)
    if args.mirror:
        if not (args.mirror / "inventory.json").is_file():
            raise ValueError("Select a mounted training library")
        dest = args.mirror / "lessons/balanced-56"
        if not dest.resolve().is_relative_to(args.mirror.resolve()):
            raise ValueError("The destination must be in the library")
        dest.mkdir(parents=True, exist_ok=True)
        mirror(args.output, dest, files=entries)
    print(
        len(ASSETS),
        "verified lesson files",
        sum(p.stat().st_size for p in entries(args.output)),
        "bytes",
    )

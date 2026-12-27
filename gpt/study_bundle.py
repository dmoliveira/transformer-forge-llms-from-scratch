"""Bundle the reviewed lessons and experiment log for local browsers with no web server or external dependencies."""

import argparse
import hashlib
import html
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .checked_plans import verify
from .library import checksum, mirror
from .link_data import CORE, SOURCES

SITE = "https://dmoliveira.github.io/transformer-forge-llms-from-scratch/"
PAGES = {
    "holdouts": ("window-audit-001", "rescore-001"),
    "sampling": ("sampling-001", "packing-001", "whole-001", "coverage-001"),
    "records": ("coverage-001",),
    "lessons": (),
    "scoring": ("scoring-001", "scoring-002"),
}
STATIC = (
    "assets/mini.png",
    "assets/decoder.svg",
    "assets/gpt2.svg",
    "assets/d3.v7.min.js",
    "assets/d3.LICENSE",
    "style.css",
    "studies.css",
    "evidence.css",
    "lessons.css",
    "lessons.js",
    "studies/lessons.json",
    "studies/lessons.csv",
    "study-tools.js",
    "evidence.js",
    "holdouts.js",
    "sampling.js",
    "records.js",
    "batch-trace.js",
    "scoring.js",
    "scoring.css",
)
RUN_KEY = {
    "rescore-001": r"gpt[12]-(parent|base|literature|math|logic)-(python|rust)",
    "whole-001": r"gpt[12]-(73|137|211)-whole-(python|rust)",
    "sampling-001": r"gpt[12]-(73|137|211)-(balanced|proportional)-(python|rust)",
}


def entries(root):
    return sorted(p for p in root.rglob("*") if p.is_file())


def include(content, tables):
    """Keep local anchors intact and prevent data strings from closing the script tag."""

    def link(match):
        url = match.group(1)
        base = url.split("#")[0].split("?")[0]
        if base == "index.html" or base.removesuffix(".html") in PAGES:
            return match.group(0)
        return 'href="' + SITE + url + '"'

    content = re.sub(r'href="([a-z-]+\.html[^"]*)"', link, content)
    payload = json.dumps(tables, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    marker = "</head>"
    if content.count(marker) != 1:
        raise ValueError("Unexpected HTML structure")
    return content.replace(
        marker, '  <script type="application/json" id="study-data">' + payload + "</script>\n" + marker
    )


def lesson(stage, folder, report):
    target = stage / "whole-plans"
    target.mkdir()
    files = verify(folder, report)
    for src in files:
        shutil.copyfile(src, target / src.name)
    verify(target, report)
    shutil.copyfile(report, target / "records.json")
    if checksum(target / "records.json") != checksum(report):
        raise ValueError("Plan inventory failed verification")
    links = " · ".join(f'<a href="whole-plans/{p.name}" download>{p.stem}</a>' for p in files)
    return f"""<section>
<p class="label">Private / Three replay plans</p>
<h2>Try 56 steps offline</h2>
<p>Copy the <code>whole-plans</code> folder beside this page into <code>runs/</code> in your local checkout. Keep the files private. Each plan holds 56 training windows and the same 14 validation windows. Once dependencies are installed and Rust is built, these commands need no network or training drive.</p>
<p>{links}</p>
<div class="filters">
<label>Model<select id="model"><option value="gpt1">GPT-1</option><option value="gpt2">GPT-2</option></select></label>
<label>Runtime<select id="backend"><option>Python</option><option>Rust</option></select></label>
<label>Seed<select id="seed"><option>73</option><option>137</option><option>211</option></select></label>
<label>Device<select id="device"><option value="cpu">CPU</option><option value="mps">Apple GPU</option></select></label>
</div>
<p>Run in the repository after activating the benchmark environment. Choose Apple GPU to match the study. Use a fresh output path for a rerun.</p>
<pre id="command" aria-live="polite"></pre>
<script>
const val=k=>document.getElementById(k).value;
function show(){{
 const m=val("model"),s=val("seed"),py=val("backend")==="Python",d=val("device");
 const cfg="configs/"+m+"-256.json",w="runs/initial-"+m+"-256-"+s+".safetensors";
 const setup="python -m gpt.checked_plans &&\\npython -m gpt.initial_weights --config "+cfg+" --seed "+s+" --output "+w+" &&\\n";
 const cmd=py?"python -m gpt.train":"source rust/env.sh &&\\nrust/target/debug/transformer-forge";
 const opts=" --config "+cfg+" --threads 1 --seed "+s+" --weights "+w+" --device "+d+(py?"":" train");
 const data=" --batch-plan runs/whole-plans/whole-"+s+".safetensors --step-seed "+s;
 const run=" --steps 56 --eval-windows 14 --eval-every 14 --micro-batch 1 --metrics --output runs/whole-lesson-"+m+"-"+s+"-"+d+(py?"-python":"-rust");
 document.getElementById("command").textContent=setup+cmd+opts+data+run;
}}
document.querySelectorAll("select").forEach(s=>s.addEventListener("change",show));show();
</script></section>"""


def private_inputs(stage, folder, report):
    """Copy only the historical inputs listed in the original report."""
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Select the local reference folder itself")
    meta = json.loads(report.read_text())["metadata"]
    names = (*CORE, *SOURCES)
    if tuple(meta["datasets"]) != names or len(names) != 12:
        raise ValueError("Expected the original twelve-source evaluation")
    expected = {k: meta["datasets"][k]["test_sha256"] for k in names}
    expected.update({k: meta[k + "_sha256"] for k in ("prompts", "ordering")})
    out = stage / "evaluation"
    out.mkdir(mode=0o700)
    for key, sha in expected.items():
        if not re.fullmatch("[a-z][a-z0-9_]*", key):
            raise ValueError("Unexpected evaluation key")
        src = folder / (key + ".safetensors")
        if src.is_symlink() or not src.is_file() or src.stat().st_size > 1024**2 or checksum(src) != sha:
            raise ValueError(f"Evaluation input differs for {key}")
        target = out / src.name
        shutil.copyfile(src, target)
        if checksum(target) != sha:
            raise ValueError("Evaluation input failed copy verification")
    return """<section>
<p class="label">Private / Reproduce the evaluation</p>
<h2>Score the same questions</h2>
<p>The <code>evaluation</code> folder holds the 12 test sets, the ordering questions and the generation prompts. Keep it separate from training. The scoring script verifies each file against the original experiment and removes the 115 excluded rows before scoring.</p>
<p>For the <a href="scoring.html">scoring experiment</a>, copy <code>evaluation</code> to <code>runs/lesson-evaluation</code>. Follow the <a href="https://github.com/dmoliveira/transformer-forge-llms-from-scratch/blob/main/BENCHMARKS.md#timing-frozen-checkpoint-evaluation">timing protocol</a> with <code>--reference runs/lesson-evaluation</code>. This requires the released weights and no training corpus.</p>
<p>To repeat the training study on a second machine, copy <code>evaluation</code> to <code>runs/lesson-evaluation</code> in a clean checkout. Link the complete training library and add <code>--reference runs/lesson-evaluation</code> to the first training command in the <a href="https://github.com/dmoliveira/transformer-forge-llms-from-scratch/blob/main/BENCHMARKS.md#three-ways-to-spend-56-updates">benchmark protocol</a>. Use a fresh output folder for the study.</p>
</section>"""


def package(site, dest, plans=None, evaluation=None):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a fresh study folder")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()

        def copy(name):
            src = site / name
            if src.is_symlink() or not src.resolve().is_relative_to(site.resolve()):
                raise ValueError("Use regular published files")
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, target)
            if checksum(src) != checksum(target):
                raise ValueError("Copy verification failed")
            return target

        for name in STATIC:
            copy(name)
        for page, suites in PAGES.items():
            tables = {}
            if page == "scoring":
                tables["checkpoints.json"] = json.loads(copy("checkpoints.json").read_text())
            if page == "sampling":
                tables["studies/sampling.csv"] = copy("studies/sampling.csv").read_text()
            for suite in suites:
                folder = "studies/" + suite + "/"
                key = folder + "report.json"
                data = json.loads(copy(key).read_text())
                tables[key] = data
                if page == "scoring":
                    if len(data["runs"]) != 48:
                        raise ValueError("Incomplete timing study")
                    copy(folder + "runs.csv")
                    copy(folder + "datasets.csv")
                    key = folder + "observations.jsonl"
                    tables[key] = copy(key).read_text()
                    key = folder + "scores.jsonl"
                    tables[key] = copy(key).read_text()
                if suite == "packing-001":
                    copy(folder + "observations.jsonl")
                if suite not in RUN_KEY:
                    continue
                if len(data["runs"]) != {"rescore-001": 20, "sampling-001": 24, "whole-001": 12}[suite]:
                    raise ValueError("Incomplete experiment")
                for run in data["runs"]:
                    if not re.fullmatch(RUN_KEY[suite], run):
                        raise ValueError("Unexpected public run key")
                    if suite == "rescore-001":
                        copy(folder + run + ".jsonl")
                    else:
                        for phase in ("metrics", "test", "ordering", "inference"):
                            copy(folder + run + "/" + phase + ".jsonl")
            source = (site / (page + ".html")).read_text()
            (stage / (page + ".html")).write_text(include(source, tables))
        private = ""
        if plans is not None or evaluation is not None:
            if dest.resolve().is_relative_to(site.resolve()) or not dest.resolve().is_relative_to(
                Path("runs").resolve()
            ):
                raise ValueError("Keep plans and evaluation inputs under runs/")
        if plans is not None:
            private = lesson(stage, plans, site / "studies/coverage-001/report.json")
        if evaluation is not None:
            private += private_inputs(stage, evaluation, site / "experiments/paired-006/report.json")
        links = "".join(
            f'<a href="{name}.html"><span>{title}</span><strong>{q}</strong><small>{text}</small></a>'
            for name, title, q, text in (
                (
                    "sampling",
                    "01 / Training",
                    "Which sources get a turn?",
                    "Compare 36 runs, inspect coverage and see how to prepare six plans in one pass.",
                ),
                (
                    "holdouts",
                    "02 / Testing",
                    "Did the gains survive?",
                    "Inspect all 1,536 windows and compare 20 evaluations after removing repeated text.",
                ),
                (
                    "records",
                    "03 / Context",
                    "Can the whole problem fit?",
                    "Try a toy window, check all 14 length profiles and compare the task records in each plan.",
                ),
                (
                    "lessons",
                    "04 / Findings",
                    "What went wrong?",
                    "Search the lessons and failures, inspect the evidence and choose the next check.",
                ),
                (
                    "scoring",
                    "05 / Performance",
                    "Does a faster test save time?",
                    "Examine 96 workers, compare two test sizes and inspect changes in the loss at each position.",
                ),
            )
        )
        body = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Offline experiments · Transformer Forge</title>
<link rel="icon" href="assets/mini.png"><link rel="stylesheet" href="style.css">
<link rel="stylesheet" href="studies.css"></head>
<body><nav><a href="index.html">Transformer Forge</a><a href="SHA256SUMS">Checksums</a></nav>
<main><section><p class="label">Offline experiments / Python and Rust</p>
<h1>What did the data change?</h1>
<p>Explore the results for books, math, science and reasoning. The experiment log and four reports with charts and raw measurements work offline. Links to the full training guide, other experiments and model downloads require a connection.</p>
<div class="lab-map">{links}</div></section>{private}</main>
<footer><a href="{html.escape(SITE)}data.html?lesson=balanced-56#combined">Open the lesson online</a></footer>
</body></html>"""
        (stage / "index.html").write_text(body)
        manifest = "".join(f"{checksum(f)}  {f.relative_to(stage)}\n" for f in entries(stage))
        (stage / "SHA256SUMS").write_text(manifest)
        stage.rename(dest)


def verified_files(source):
    """Return only regular files covered by the local manifest, plus that manifest itself."""
    manifest = source / "SHA256SUMS"
    if source.is_symlink() or not manifest.is_file() or manifest.is_symlink():
        raise ValueError("Expected a local study bundle with a checksum list")
    members = entries(source)
    if any(f.is_symlink() or not f.resolve().is_relative_to(source.resolve()) for f in members):
        raise ValueError("Bundle contains a link")
    actual = "".join(f"{checksum(f)}  {f.relative_to(source)}\n" for f in members if f != manifest)
    if actual != manifest.read_text():
        raise ValueError("Study files or checksum list changed")
    return members


def archive(source):
    """Compress the verified bundle into a reproducible ZIP for high-latency drives."""
    out = source.with_name(source.name + "-archive")
    if out.exists() or out.is_symlink():
        raise FileExistsError("Choose a fresh archive folder")
    members = verified_files(source)
    with TemporaryDirectory(dir=source.parent) as tmp:
        stage = Path(tmp) / "archive"
        stage.mkdir(mode=0o700)
        path = stage / "transformer-forge.zip"
        files = {f"transformer-forge/{f.relative_to(source).as_posix()}": f for f in members}
        with ZipFile(path, "x") as z:
            for name, f in files.items():
                info = ZipInfo(name)
                info.create_system = 3
                info.external_attr = 0o100600 << 16
                z.writestr(info, f.read_bytes(), compress_type=ZIP_DEFLATED)
        with ZipFile(path) as z:
            if z.namelist() != list(files) or any(
                hashlib.sha256(z.read(name)).hexdigest() != checksum(f) for name, f in files.items()
            ):
                raise ValueError("Archive differs from the verified offline report")
        (stage / "SHA256SUMS").write_text(f"{checksum(path)}  {path.name}\n")
        stage.rename(out)
    return out


def publish(source, root):
    if not (root / "inventory.json").is_file():
        raise ValueError("Select the mounted Transformer Forge library root")
    # Each edition has an immutable location. A ZIP and the expanded pages can coexist.
    members = verified_files(source)
    if (source / "transformer-forge.zip").is_file() and len(members) == 2:
        suffix = "scoring-002-archive"
    elif (source / "index.html").is_file() and (source / "sampling.html").is_file():
        suffix = "scoring-002" if (source / "scoring.html").is_file() else "sampling-001"
    else:
        raise ValueError("Expected a complete archived or expanded study")
    dest = root / "lessons" / suffix
    if not dest.resolve().is_relative_to(root.resolve()):
        raise ValueError("Keep study files in the library")
    dest.mkdir(parents=True, exist_ok=True)
    # Reject a different edition before copying anything else. The sorted manifest
    # is also the first mirrored file, so retries can identify a partial transfer.
    target_list = dest / "SHA256SUMS"
    if target_list.is_symlink() or (
        target_list.exists() and checksum(target_list) != checksum(source / "SHA256SUMS")
    ):
        raise FileExistsError("A different bundle already occupies this version")
    mirror(source, dest, files=lambda _: members)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument(
        "--resume", type=Path, help="Recheck and finish mirroring an existing bundle or archive folder"
    )
    p.add_argument("--mirror", type=Path)
    p.add_argument(
        "--archive",
        action="store_true",
        help="Also make a verified ZIP. Mirror only the ZIP and checksum if requested.",
    )
    p.add_argument("--plans", type=Path, help="Include verified private whole-record plans under runs/")
    p.add_argument("--evaluation", type=Path, help="Include the 14 original private evaluation tensors")
    args = p.parse_args()
    if args.resume:
        if not args.mirror or args.plans or args.evaluation or args.archive:
            p.error("Use --resume with --mirror only. Select the local output or archive folder.")
        transfer = args.resume
    else:
        package(Path("docs"), args.output, args.plans, args.evaluation)
        print(len(entries(args.output)), "files in the offline reports")
        transfer = archive(args.output) if args.archive else args.output
        if args.archive:
            print("Verified archive", transfer / "transformer-forge.zip")
    if args.mirror:
        publish(transfer, args.mirror)

"""Stage or publish only the validation selections from the reviewed language studies."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import requests

from .checkpoints import SELECTION_PREFIXES, STUDY_IMPORTS, selection_filename
from .download import GPT2_HUB, HASHES, HUB

OWNER = "dmztheone"
MODELS = {
    "gpt1": ("transformer-forge-gpt1-2.7m", HUB, "MODEL_CARD.md"),
    "gpt2": ("transformer-forge-gpt2-mini", GPT2_HUB, "GPT2_MODEL_CARD.md"),
}
STUDIES = {
    study: (arm, SELECTION_PREFIXES[study], label)
    for study, arm, label in STUDY_IMPORTS
}
STAGING = Path("runs/selection-release-003")
CODE = "https://github.com/dmoliveira/transformer-forge-llms-from-scratch"
SITE = "https://dmoliveira.github.io/transformer-forge-llms-from-scratch/"
ROOT = "https://huggingface.co/"


def sha(value):
    return hashlib.sha256(value).hexdigest()


def identity(family):
    slug, pin, _ = MODELS[family]
    model = f"{OWNER}/{slug}"
    expected = ROOT + model + "/resolve/"
    rev = pin.removeprefix(expected).rstrip("/")
    if not re.fullmatch(r"[0-9a-f]{40}", rev):
        raise ValueError(
            "Expected an immutable revision of the configured Forge repository"
        )
    return model, rev


def fetch(url):
    response = requests.get(url, timeout=90)
    response.raise_for_status()
    return response.content


def manifest(raw):
    result = {}
    for line in raw.decode().splitlines():
        digest, name = line.split()
        if (
            name in result
            or not re.fullmatch("[a-f0-9]{64}", digest)
            or not re.fullmatch(r"[-a-z0-9_]+\.(json|safetensors)", name)
        ):
            raise ValueError("Malformed or duplicate manifest entry")
        result[name] = digest
    if not result:
        raise ValueError("Empty manifest")
    return result


def existing(family):
    model, rev = identity(family)
    info = json.loads(fetch(ROOT + "api/models/" + model))
    if info["sha"] != rev or info["private"] or info["id"] != model:
        raise ValueError("Unexpected upstream repository or revision")
    base = fetch(MODELS[family][1] + "SHA256SUMS")
    if manifest(base) != {
        k: v for k, v in HASHES.items() if k.startswith("gpt2-") == (family == "gpt2")
    }:
        raise ValueError("Existing model manifest changed")
    return base, {v["rfilename"] for v in info["siblings"]}


def safe_load(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular file at " + str(path))
    return path.read_bytes()


def filename(family, study, trainer):
    return selection_filename(family, study, trainer)


def card(family, picks, weights):
    model, _ = identity(family)
    url = ROOT + model + "/resolve/main/"
    text = safe_load(Path(MODELS[family][2])).decode()
    text = (
        text.replace("docs/assets/forge.png", "./forge.png")
        .replace("docs/assets/decoder.svg", "./decoder.png")
        .replace("docs/assets/gpt2.svg", "./gpt2.png")
    )
    for old in (
        "The projected Adam selections are available locally pending Hub publication.",
    ):
        text = text.replace(
            old, "Use the download table above for this experimental selection."
        )
    if "pending Hub publication" in text or "not yet released on the Hub" in text:
        raise ValueError("Unreviewed release wording")
    rows = [
        "## 🧪 Validation-selected experiments",
        "",
        "Each row pairs the exact model weights with the network configuration. A validation draw selects one seed per model family and study. These studies include regressions. Check the full comparison against the matched control before choosing a checkpoint.",
        "",
        "| Study | Seed | Trainer | Weights | Config |",
        "|---|---:|---|---|---|",
    ]
    for study in reversed(STUDIES):
        slug = study.split("-")[0]
        section = "answers" if study == "curriculum-001" else "quality"
        for trainer in ("python", "rust"):
            name = filename(family, study, trainer)
            size = len(weights[name + ".safetensors"]) / 1_000_000
            rows.append(
                f"| [{STUDIES[study][2]}]({SITE}{slug}.html#{section}) | {picks[study]} | {trainer.title()} | [{size:.2f} MB]({url}{name}.safetensors?download=true) | [JSON]({url}{name}.json?download=true) |"
            )
    rows.extend(
        [
            "",
            f"[Checksums]({url}SHA256SUMS) · [Lessons and failures]({SITE}lessons.html) · [Browser inference]({SITE}playground.html#local-files) · [Python and Rust code]({CODE})",
            "",
            "### Run the selection locally",
            "",
            "After the project setup, save one matching pair under the standard run filenames. This example uses the Python-trained importance-resampling weights. Both native inference engines can load the same file.",
            "",
            "\x60\x60\x60sh",
            "mkdir -p runs/selection-download",
        ]
    )
    for ext, local in (("safetensors", "weights.safetensors"), ("json", "config.json")):
        name = filename(family, "dsir-001", "python") + "." + ext
        rows.append(f"curl -fL '{url}{name}' -o runs/selection-download/{local}")
        rows.append(
            f"echo '{sha(weights[name])}  runs/selection-download/{local}' | shasum -a 256 -c - || exit 1"
        )
    rows.extend(
        [
            "python -m gpt.playground runs/selection-download",
            "\x60\x60\x60",
            "",
            "Open the local playground to choose Python or Rust and see individual tokens, total time and throughput. Browser-only inference uses JavaScript. Select the downloaded weights under local files.",
            "",
        ]
    )
    for study in reversed(STUDIES):
        slug = study.split("-")[0]
        rows.append(
            f"- **{STUDIES[study][2]}** · [Report]({url}{study}.json) · [Runs]({url}{study}.csv) · [Datasets]({url}{slug}-datasets.csv)"
        )
    rows.extend(
        [
            *(
                [
                    f"- **Optimizer diagnostics** · [Training]({url}moment-training.csv) · [Source losses]({url}moment-source-training.csv) · [Matched comparisons]({url}moment-contrasts.csv) · [Vocabulary agreement]({url}moment-logits.json)"
                ]
                if "moment-001" in STUDIES
                else []
            ),
            *(
                [
                    f"- **Gradient projection** · [Training]({url}projection-training.csv) · [SVD refresh]({url}projection-refresh.csv) · [Phase costs]({url}projection-phase-timing.csv) · [Time budgets]({url}projection-time-budget.csv) · [Prior validation]({url}projection-validation-change.csv) · [Changes]({url}projection-contrasts.csv)"
                ] if "projection-001" in STUDIES else []
            ),
            f"- **Selection diagnostics** · [Training]({url}dsir-training.csv) · [Vocabulary agreement]({url}dsir-logits.json)",
            "",
            "",
        ]
    )
    start = text.index("## ")
    return (text[:start] + "\n".join(rows) + text[start:]).encode()


def payload(family):
    base, remote_files = existing(family)
    result = {}
    picks = {}
    registry = json.loads(safe_load(Path("docs/checkpoints.json")))
    imports = {
        alias.get("run") or alias.get("name") or row.get("run") or row["name"]: {
            **row,
            **alias,
        }
        for row in [*registry["imports"], *registry["models"]]
        if "seed" in row
        for alias in [{}, *row.get("aliases", [])]
    }
    old = manifest(base)
    unchanged = set()
    for study, (arm, _, _) in STUDIES.items():
        site = Path("docs/studies") / study
        slug = study.split("-")[0]
        files = {
            "report.json": study + ".json",
            "runs.csv": study + ".csv",
            "datasets.csv": slug + "-datasets.csv",
        }
        if study in ("dsir-001", "moment-001", "projection-001"):
            files.update(
                {
                    "training.csv": slug + "-training.csv",
                    "logits.json": slug + "-logits.json",
                }
            )
        if study in ("moment-001","projection-001"):
            files.update(
                {
                    "source-training.csv": slug + "-source-training.csv",
                    "contrasts.csv": slug + "-contrasts.csv",
                }
            )
        if study == "projection-001":
            for name in ("refresh", "phase-timing", "validation-change", "time-budget"):
                files[name+".csv"]=slug+"-"+name+".csv"
        related = set(files.values())
        checkpoint_files = set()
        for source, name in files.items():
            result[name] = safe_load(site / source)
        data = json.loads(result[study + ".json"])
        seed = data["selection"]["selected"][family]["seed"]
        if type(seed) is not int or seed < 0:
            raise ValueError("Invalid validation seed")
        picks[study] = seed
        for trainer in ("python", "rust"):
            key = f"{family}-{seed}-{arm}-{trainer}"
            entry = imports[key]
            network = data["metadata"]["models"][family]
            row = data["training"][key]
            config = safe_load(Path("runs") / study / (family + "-config.json"))
            weights = safe_load(Path("runs") / study / key / "weights.safetensors")
            if (
                entry["experiment"] != study
                or entry["trainer"] != trainer
                or entry["seed"] != seed
                or len(weights) != entry["size"]
                or sha(weights) != entry["sha256"]
                or sha(weights) != row["weights_sha256"]
                or sha(config) != entry["config_sha256"]
                or sha(config) != network["config_sha256"]
                or json.loads(config) != network["config"]
            ):
                raise ValueError("Unreviewed network configuration or weights")
            name = filename(family, study, trainer)
            result[name + ".json"] = config
            result[name + ".safetensors"] = weights
            checkpoint_files.update((name + ".json", name + ".safetensors"))
        if checkpoint_files.intersection(old):
            if not checkpoint_files.issubset(old) or not (
                checkpoint_files | related
            ).issubset(remote_files):
                raise ValueError("Incomplete previous study on the pinned Hub revision")
            if any(sha(result[k]) != old[k] for k in checkpoint_files):
                raise ValueError(
                    "A previous Hub checkpoint differs from this selection"
                )
            unchanged.update(related | checkpoint_files)
    for name in ("lessons.csv", "lessons.json"):
        result[name] = safe_load(Path("docs/studies") / name)
    rendered = card(family, picks, result)
    for name in unchanged:
        del result[name]
    additions = {
        k: sha(v)
        for k, v in result.items()
        if k.endswith(".safetensors") or k[:-5] + ".safetensors" in result
    }
    if len(additions) % 4 or set(additions) & set(old):
        raise ValueError("Missing or existing checkpoints")
    result["SHA256SUMS"] = (
        base.rstrip(b"\n")
        + b"\n"
        + "".join(f"{digest}  {name}\n" for name, digest in additions.items()).encode()
    )
    result["README.md"] = rendered
    allowed_overwrites = {"README.md", "SHA256SUMS", "lessons.csv", "lessons.json"}
    if set(result) & remote_files - allowed_overwrites:
        raise ValueError("A new release file would replace an unreviewed Hub file")
    for key, value in result.items():
        if not key.endswith(".safetensors") and re.search(
            rb"/Users/|/Volumes/|/private/tmp/|hf_[a-zA-Z0-9]{20,}|gh[pousr]_[a-zA-Z0-9]{20,}",
            value,
        ):
            raise ValueError("Private reference in " + key)
    model, rev = identity(family)
    return result, {
        "model": model,
        "base_revision": rev,
        "seeds": picks,
        "files": {k: sha(v) for k, v in sorted(result.items())},
    }


def compare_local(folder, expected, info):
    if folder.is_symlink() or {p.name for p in folder.iterdir()} != set(expected):
        raise ValueError("Unexpected release files")
    if json.loads(safe_load(folder.with_suffix(".json"))) != info:
        raise ValueError("Release manifest differs from the reviewed inputs")
    for path, content in expected.items():
        if safe_load(folder / path) != content:
            raise ValueError("Modified release file " + path)


def verify(family, revision):
    if not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("Expected a new immutable revision")
    model, _ = identity(family)
    folder = STAGING / family
    info = json.loads(safe_load(folder.with_suffix(".json")))
    if model != info["model"]:
        raise ValueError("Different model repository")
    for path, digest in info["files"].items():
        if (
            Path(path).name != path
            or path in (".", "..")
            or sha(safe_load(folder / path)) != digest
        ):
            raise ValueError("Changed local file")
        if sha(fetch(ROOT + model + "/resolve/" + revision + "/" + path)) != digest:
            raise ValueError("Unverified Hub file " + path)
    print("Verified", model, revision, len(info["files"]), "files")


def process(family, action):
    folder = STAGING / family
    items, record = payload(family)
    if action == "stage":
        folder.mkdir(mode=0o700, exist_ok=False, parents=True)
        for key, content in items.items():
            with (folder / key).open("xb") as out:
                out.write(content)
        with folder.with_suffix(".json").open("x") as out:
            json.dump(record, out, indent=2)
            out.write("\n")
    compare_local(folder, items, record)
    print("Checked", record["model"], len(items), "files", record["seeds"], flush=True)
    if action == "upload":
        if not any(k.endswith(".safetensors") for k in items):
            raise SystemExit("These study checkpoints are already published.")
        from huggingface_hub import CommitOperationAdd, HfApi, get_token

        token = get_token()
        if not token:
            raise SystemExit("Sign in to the target account using hf auth login first.")
        api = HfApi(endpoint="https://huggingface.co", token=token)
        if api.whoami()["name"] != OWNER:
            raise SystemExit("Not signed in as the model owner.")
        result = api.create_commit(
            repo_id=record["model"],
            repo_type="model",
            parent_commit=record["base_revision"],
            commit_message="Publish validation-selected Python and Rust language studies with matched measurements",
            operations=[
                CommitOperationAdd(path_in_repo=name, path_or_fileobj=content)
                for name, content in items.items()
            ],
        )
        print("Committed", record["model"], result.oid, flush=True)
        with (STAGING / (family + ".revision")).open("x") as f:
            f.write(result.oid + "\n")
        verify(family, result.oid)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("stage", "check", "upload", "verify"))
    cli.add_argument("family", choices=tuple(MODELS))
    args = cli.parse_args()
    if args.action == "verify":
        verify(
            args.family,
            safe_load(STAGING / (args.family + ".revision")).decode().strip(),
        )
    else:
        process(args.family, args.action)


if __name__ == "__main__":
    main()

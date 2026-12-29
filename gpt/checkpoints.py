"""Generate the browser catalogue from the same checkpoint pins as both native clients."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from .download import CHECKPOINTS, GPT2_HUB, HASHES, HUB, config_name
from .tokenizer import SHA256, URL

SITE = Path("docs/checkpoints.json")
# Prefix, menu label, training description, language benchmark.
SERIES = (
    ("stories-10k", "TinyStories · Python · 10k", "10,000 updates on TinyStories", 2),
    (
        "blend12",
        "GPT-1 · 12 sources",
        "12,000 earlier updates + 1,600 on the 12-source mix",
        5,
    ),
    (
        "practice-arithmetic",
        "GPT-1 · arithmetic practice",
        "Experimental: 800 answer-token updates · language loss increased",
        "practice-001",
    ),
    (
        "rehearsal-mixed",
        "GPT-1 · 50/50 rehearsal",
        "Experimental: mixed arithmetic and language · language loss increased versus parent",
        "rehearsal-001",
    ),
    (
        "gpt2-rotary-rehearsal-mixed",
        "GPT-2 · 50/50 rehearsal",
        "Experimental: mixed arithmetic and language · language loss increased versus parent",
        "rehearsal-001",
    ),
    (
        "gpt2-rotary-practice-arithmetic",
        "GPT-2 · arithmetic practice",
        "Experimental: 800 answer-token updates · language loss increased",
        "practice-001",
    ),
    (
        "gpt2-rotary-blend12",
        "GPT-2 · 12 sources",
        "400 rotary updates + 1,600 on the 12-source mix",
        6,
    ),
    (
        "gpt2-rotary",
        "GPT-2 RoPE",
        "400 updates from scratch · four sources · rotary positions",
        4,
    ),
    (
        "gpt2",
        "GPT-2 Mini",
        "400 updates from scratch · four sources · pre-norm and scaled residuals",
        4,
    ),
    (
        "mixed",
        "Four sources",
        "10k story updates + 2k on stories, Wikipedia, books and educational web text",
        2,
    ),
    ("baseline", "Baseline", "300 updates on TinyStories and Wikipedia", 1),
    (
        "lower-lr",
        "Lower LR",
        "300 updates on TinyStories and Wikipedia · lower rate",
        1,
    ),
)


# Only a match against the native release manifest enables a Hub download.
# A study can still be opened locally by digest before it is released.
SELECTION_PREFIXES = {
    "curriculum-001": "curriculum-adaptive",
    "bpe-001": "bpe-dropout",
    "dsir-001": "dsir",
    "moment-001": "adam-factored",
    "projection-001": "adam-projected",
}

STUDY_IMPORTS = (
    ("curriculum-001", "adaptive", "Adaptive curriculum"),
    ("bpe-001", "equal_targets-dropout", "BPE-dropout"),
    ("dsir-001", "dsir", "Importance resampling"),
    ("moment-001", "factored", "Factored Adam"),
    ("projection-001", "projected", "Projected Adam"),
)


def study_imports(released, studies=STUDY_IMPORTS):
    known = {row["sha256"] for row in released}
    imports = []
    by_digest = {}
    for study, arm, label in studies:
        data = json.loads((SITE.parent / "studies" / study / "report.json").read_text())
        for family in ("gpt1", "gpt2"):
            seed = data["selection"]["selected"][family]["seed"]
            network = data["metadata"]["models"][family]
            config = network["config"]
            config_bytes = (json.dumps(config, indent=2) + "\n").encode()
            if hashlib.sha256(config_bytes).hexdigest() != network["config_sha256"]:
                raise ValueError("Study configuration digest mismatch")
            second = family == "gpt2"
            required = {
                "vocab_size": 40478,
                "context": 32,
                "layers": 2,
                "width": 64,
                "heads": 4,
                "passes": 1,
                "architecture": family,
                "rotary": second,
            }
            if any(config[k] != v for k, v in required.items()):
                raise ValueError("Unsupported Mini architecture")
            for trainer in ("python", "rust"):
                run = f"{family}-{seed}-{arm}-{trainer}"
                row = data["training"][run]
                digest = row["weights_sha256"]
                if digest in known:
                    continue
                if not re.fullmatch("[a-f0-9]{64}", digest):
                    raise ValueError("Invalid weight digest")
                size = 10773320 if second else 10772648
                if row.get("weight_bytes", size) != size:
                    raise ValueError(
                        "Weight file size differs from the supported Mini format"
                    )
                if digest in by_digest:
                    # The two CPU trainers can emit the very same safetensors bytes.
                    # Preserve both receipts without presenting two different files.
                    entry = by_digest[digest]
                    if (
                        entry["experiment"] != study
                        or entry["seed"] != seed
                        or entry["config_sha256"] != network["config_sha256"]
                        or entry["architecture"] != family
                        or entry["size"] != size
                        or entry["trainer"] == trainer
                        or entry.get("aliases")
                    ):
                        raise ValueError("Conflicting identities for one checkpoint")
                    entry["aliases"] = [{"name": run, "trainer": trainer}]
                    entry["title"] = (
                        f"GPT-{2 if second else 1} · Python + Rust · {label}"
                    )
                    entry["description"] = (
                        f"Experimental · {label} · Python and Rust saved identical weights · validation-selected seed {seed}"
                    )
                    continue
                imports.append(
                    {
                        "name": run,
                        "title": f"GPT-{2 if second else 1} · {trainer.title()} · {label}",
                        "trainer": trainer,
                        "seed": seed,
                        "description": f"Experimental · {label} · trained in {trainer.title()} · validation-selected seed {seed}",
                        "architecture": family,
                        "rotary": second,
                        "context": 32,
                        "size": size,
                        "parameters": 2692736 if second else 2692608,
                        "sha256": digest,
                        "config_sha256": network["config_sha256"],
                        "experiment": study,
                    }
                )
                by_digest[digest] = imports[-1]
    return imports


def selection_filename(family, study, trainer):
    prefix = "gpt2-rotary-" if family == "gpt2" else ""
    return prefix + SELECTION_PREFIXES[study] + "-" + trainer


def published_selection(entry, hashes):
    """Resolve both public aliases of one file or keep the selection local."""
    family, study = entry["architecture"], entry["experiment"]
    mapped = []
    missing = 0
    for row in [entry, *entry.get("aliases", [])]:
        name = selection_filename(family, study, row["trainer"])
        cfg, file = name + ".json", name + ".safetensors"
        if file not in hashes and cfg not in hashes:
            missing += 1
            continue
        if (
            hashes.get(file) != entry["sha256"]
            or hashes.get(cfg) != entry["config_sha256"]
        ):
            raise ValueError("Hub selection differs from the reviewed checkpoint")
        mapped.append(
            dict(name=name, config=cfg, trainer=row["trainer"], run=row["name"])
        )
    if not mapped:
        return None
    if missing:
        raise ValueError("Incomplete trainer aliases")
    result = {**entry, **mapped[0], "hub": GPT2_HUB if family == "gpt2" else HUB}
    if len(mapped) > 1:
        result["aliases"] = mapped[1:]
    return result


def catalog():
    entries = []
    for prefix, label, description, suite in SERIES:
        for name in sorted(CHECKPOINTS):
            if name != prefix and name not in {prefix + "-python", prefix + "-rust"}:
                continue
            second = name.startswith("gpt2-")
            filename = name + ".safetensors"
            config = config_name(name)
            engine = "" if name == prefix else " · " + name.split("-")[-1].title()
            entry = {
                "name": name,
                "title": label + engine,
                "description": description,
                "architecture": "gpt2" if second else "gpt1",
                "rotary": name.startswith("gpt2-rotary-"),
                "context": 32,
                "size": 10773320 if second else 10772648,
                "parameters": 2692736 if second else 2692608,
                "hub": GPT2_HUB if second else HUB,
                "sha256": HASHES[filename],
                "config": config,
                "config_sha256": HASHES[config],
                "experiment": f"paired-{suite:03d}"
                if isinstance(suite, int)
                else suite,
            }
            if not re.fullmatch(
                r"https://huggingface[.]co/[-\w.]+/[-\w.]+/resolve/[0-9a-f]{40}/",
                entry["hub"],
            ):
                raise ValueError("Pin an immutable model revision")
            if any(
                not re.fullmatch("[a-f0-9]{64}", entry[k])
                for k in ("sha256", "config_sha256")
            ):
                raise ValueError("Invalid public digest")
            entries.append(entry)
    imports = []
    for candidate in study_imports(entries):
        model = published_selection(candidate, HASHES)
        if model is None:
            imports.append(candidate)
        else:
            entries.append(model)
    names = [row["name"] for e in entries for row in [e, *e.get("aliases", [])]]
    if sorted(names) != sorted(CHECKPOINTS):
        raise ValueError("Define exactly one browser recipe for each Mini release")
    return {
        "models": entries,
        "tokenizer": {"url": URL, "sha256": SHA256},
        "imports": imports,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Update the checked-in registry"
    )
    args = parser.parse_args()
    text = json.dumps(catalog(), indent=2, ensure_ascii=False) + "\n"
    if args.write:
        SITE.write_text(text)
    if not SITE.is_file() or SITE.read_text() != text:
        raise SystemExit(
            "Browser catalogue is stale. Run python -m gpt.checkpoints --write"
        )
    print(f"Verified {len(CHECKPOINTS)} published checkpoint entries")

"""Rebuild the direct comparisons and share the same FP32 factors and batch order."""

import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .adapter_design import check_recipe, require
from .arithmetic_study import number_ids, outside, validate
from .benchmark import digest, write
from .dsir_data import check, read
from .model import Config
from .qv import factors
from .tasks import addition, encode
from .tokenizer import SHA256, load_tokenizer

CONFIG = Path("configs/adapter-001.json")
ARITH = Path("docs/studies/arithmetic-002/report.json")
RETENTION = Path("docs/studies/projection-001/report.json")


def multiple_groups(rows, ids):
    """Recheck every arithmetic truth and whole group before hiding the operands."""
    lut = {int(t): i for i, t in enumerate(ids)}
    for chunk in rows.split(8):
        a, b = lut[int(chunk[0, 1])], lut[int(chunk[0, 3])]
        for j, row in enumerate(chunk):
            require((a, b) == (lut[int(row[1])], lut[int(row[3])]), "Mixed operands")
            change = lut[int(row[6])] - (a + b)
            require(change == (-2, -1, 1, 2)[j // 2], "Wrong comparison threshold")
            require(
                int(row[-1]) == int(change > 0 if j % 2 else change < 0),
                "Wrong arithmetic label",
            )


def order(cfg, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.stack(
        [
            torch.randint(cfg["training_rows"], (cfg["task_batch"],), generator=g)
            for _ in range(cfg["steps"])
        ]
    )


def saved(path, **args):
    save_file({k: x.contiguous() for k, x in args.items()}, path)
    path.chmod(0o600)
    return digest(path)


def arithmetic(root, cfg):
    previous = read(ARITH)["metadata"]
    tok = load_tokenizer(Path("datasets"))
    require(previous["tokenizer_sha256"] == SHA256, "Tokenizer changed")
    ids = number_ids(tok)
    data = {}
    seen = set()
    for split in ("train", "validation", "test", "larger"):
        inputs = outside(cfg["stress_seed"]) if split == "larger" else addition(split)
        rows = encode(list(inputs), tok)
        groups = validate(rows, tok, ids, torch.arange(39000, 39049))
        multiple_groups(rows, ids)
        require(
            len(groups) * 8 == len(rows) and not (groups & seen),
            "Leaked or incomplete comparison groups",
        )
        seen.update(groups)
        require(
            saved(root / f"task-{split}.safetensors", ids=rows)
            == previous["original"][split],
            "Historic task differs",
        )
        data[split] = rows
    data["test"] = torch.cat((data["test"], data.pop("larger")))
    dest = root / "choices"
    dest.mkdir()
    for split, rows in data.items():
        require(
            saved(dest / f"addition-{split}.safetensors", ids=rows)
            == previous["inputs"]["direct"][split]["sha256"],
            "Arithmetical task drift",
        )
    return data, previous["inputs"]["direct"]


def make_inputs(root, base, cfg):
    check_recipe(cfg)
    prior = read(RETENTION)["metadata"]
    require(
        read(base / "metadata.json") == prior, "Use the verified prior retention inputs"
    )
    for field in (
        "families",
        "selection_seeds",
        "sources",
        "test_per_source",
        "validation_per_source",
        "context",
        "batch",
        "prompt_tokens",
        "generated_tokens",
        "threads",
    ):
        require(
            cfg[field] == prior["settings"][field], "Changed language input " + field
        )
    task, details = arithmetic(root, cfg)
    for name, pin in (
        ("test", prior["evaluation"]["test"]["sha256"]),
        ("prompts", prior["prompts_sha256"]),
    ):
        path = base / (name + ".safetensors")
        destination = root / path.name
        shutil.copyfile(check(path, pin), destination)
        check(destination, pin)
    models = {}
    for family in cfg["families"]:
        previous = prior["models"][family]
        config = dict(
            previous["config"],
            peak_lr=cfg["peak_lr"],
            warmup=cfg["warmup"],
            batch_size=cfg["task_batch"],
            dropout=cfg["dropout"],
        )
        path = root / f"{family}-config.json"
        write(path, config)
        conf = Config.load(path)
        require(
            conf.width == 64 and conf.layers == 2 and conf.architecture == family,
            "Unexpected parent",
        )
        parent = check(
            Path("runs") / previous["parent"] / "weights.safetensors",
            previous["parent_sha256"],
        )
        total = sum(x.numel() for x in load_file(parent).values())
        require(total == previous["parameters"], "Wrong parameter count")
        models[family] = {
            **previous,
            "config": config,
            "config_sha256": digest(path),
            "task_batch": cfg["task_batch"],
        }
    plans = {}
    for seed in cfg["selection_seeds"]:
        indices = order(cfg, seed)
        sha = saved(
            root / f"plan-{seed}.safetensors",
            train=task["train"],
            validation=task["validation"],
            order=indices,
        )
        init_seed = cfg["factor_seed"] + seed
        init = saved(root / f"initial-{seed}.safetensors", **factors(conf, init_seed))
        plans[str(seed)] = {
            "sha256": sha,
            "initial_sha256": init,
            "factor_seed": init_seed,
            "sampled_rows": indices.numel(),
            "distinct_rows": indices.unique().numel(),
            "distinct_groups": (indices // 8).unique().numel(),
        }
    return dict(
        prior_report_sha256=digest(RETENTION),
        arithmetic_sha256=digest(ARITH),
        models=models,
        task=details,
        plans=plans,
        **{
            k: prior[k]
            for k in ("datasets", "tokenizer", "evaluation", "prompts_sha256", "screen")
        },
    )

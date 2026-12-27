"""Compare full and compact Adam updates on the same tied token rows.

Only training and validation inputs are used to build the working vocabulary.
Before testing, scatter the trained rows back into the complete parent table.
"""
import argparse
from pathlib import Path
import platform
import subprocess
import sys

import torch
from safetensors.torch import load_file, save_file

from .benchmark import write, launch, digest
from .choice_study import order
from .download import resolve_run
from .model import Config
from .report import read
from .tasks import TASKS, ordering, canonical, encode
from .tokenizer import load_tokenizer

METHODS = ("gentle", "full", "compact", "regular", "varied")
KEY = "tokens.weight"


def varied_rows(tokenizer):
    """Reverse both facts for a quarter of training pairs, balanced for fact order."""
    rows = []
    for i, (q, a) in enumerate(ordering("train")):
        if (i // 2) % 8 in (0, 1):
            q = q.replace("taller", "shorter", 2)
            a = "no" if a == "yes" else "yes"
        rows.append((canonical(q), a))
    return encode(rows, tokenizer)


def compress(tensors):
    """Preserve answer order and labels. Return local IDs and their original vocabulary rows."""
    vocab = torch.unique(torch.cat([r[:, :-1].flatten() for r in tensors.values()]), sorted=True)
    mapped = {}
    for key, row in tensors.items():
        local = torch.searchsorted(vocab, row[:, :-1].contiguous())
        if not torch.equal(vocab[local], row[:, :-1]):
            raise ValueError("ID remapping failed")
        mapped[key] = torch.cat([local, row[:, -1:]], dim=1)
    return vocab, mapped


def restore(compact, parent, vocab):
    if compact.ndim != 2 or compact.shape != (len(vocab), parent.shape[1]):
        raise ValueError("Wrong number of remapped rows")
    if torch.unique(vocab).numel() != vocab.numel():
        raise ValueError("Repeated row in vocabulary")
    return parent.index_copy(0, vocab, compact)


def prepare(data, folder, parent, varied=False):
    tables = {}
    for name in ("aliased", "boolean", "addition"):
        for split in ("train", "validation"):
            filename = f"{name}-{split}.safetensors"
            if varied and name == "aliased" and split == "train":
                tables[filename] = varied_rows(load_tokenizer(data.parent))
            else:
                tables[filename] = load_file(data / filename)["ids"]
    vocab, inputs = compress(tables)
    folder.mkdir()
    for key, row in inputs.items():
        save_file({"ids":row}, folder / key)
    state = load_file(parent)
    state[KEY] = state[KEY].index_select(0, vocab)
    save_file(state, folder / "initial.safetensors")
    save_file({"ids":vocab}, folder / "vocabulary.safetensors")
    return vocab, dict(size=len(vocab), hashes={p.name:digest(p) for p in sorted(folder.glob("*.safetensors"))})


def run(args):
    cfg, data, root, binary = read(args.config), args.data, args.output, args.binary
    cpu_clock = cfg.get("cpu_clock", False)
    selected = ("full", "compact") if cpu_clock else METHODS
    if cpu_clock and not 0 < cfg["exclude_first"] < cfg["steps"]:
        raise ValueError("Select an initial warmup period shorter than training")
    if tuple(cfg["methods"]) != selected or cfg["trials"] != 0:
        raise ValueError("Use the active vocabulary comparison recipe")
    base = resolve_run(cfg["initial"])
    weights = base / "weights.safetensors"
    config = vars(Config.load(base / "config.json")).copy()
    config.update(peak_lr=cfg["peak_lr"], warmup=cfg["warmup"], batch_size=cfg["batch"])
    torch.set_num_threads(cfg["threads"])
    inputs = read(data / "manifest.json")
    for split, sources in inputs["splits"].items():
        for name, spec in sources.items():
            if digest(data / f"{name}-{split}.safetensors") != spec["sha256"]:
                raise ValueError("Input drift")
    root.mkdir(parents=True)
    maps, versions = {}, {}
    for variation in (("compact",) if cpu_clock else ("compact", "varied")):
        maps[variation], versions[variation] = prepare(data, root / variation, weights, variation == "varied")
    methods = {}
    for name in selected:
        version = {"compact":"compact", "regular":"compact", "varied":"varied"}.get(name)
        model = {**config, "dropout":0.0 if name in ("regular", "varied") else config["dropout"]}
        write(root / (name+".json"), model)
        size = versions[version]["size"] if version else config["vocab_size"]
        methods[name] = dict(config=model, vocabulary=version, rows=size,
                             train_table=(name!="gentle"), varied_training_fraction=0.25 if name=="varied" else 0)
    metadata = dict(settings=cfg, config=config, inputs=inputs, device="cpu", dtype="float32",
                    machine=platform.machine(), os=platform.system(), torch=torch.__version__,
                    python=platform.python_version(), rust_binary=digest(binary), initial_sha256=digest(weights),
                    rust=subprocess.check_output(["rustc","--version"], text=True).strip(),
                    optimizer="Adam", betas=[0.9,0.999], epsilon=1e-8, grad_clip=1., methods=methods,
                    working_vocabularies=versions, schedule="linear warmup, cosine decay",
                    task_cycle=TASKS, warmup_batches=3, alias=True, shortlist=True,
                    sources={str(p):digest(p) for p in map(Path,["gpt/tasks.py","gpt/decide.py",
                        "gpt/model.py","gpt/train.py","gpt/adapt.py","gpt/choice_study.py",
                        "rust/src/model.rs","rust/src/decide.rs","rust/src/main.rs"])})
    if cpu_clock:
        for source in ("rust/src/bench.rs", "rust/Cargo.lock"):
            metadata["sources"][source] = digest(Path(source))
        metadata["clock"] = "process CPU and elapsed wall time per update"
    write(root/"metadata.json", metadata)
    parent_table = load_file(weights)[KEY]

    for i, seed in enumerate(cfg["seeds"]):
        # Rotate which method starts first when timing a matched pair.
        order_methods = selected[::-1] if cpu_clock and i % 2 else selected
        for j, name in enumerate(order_methods):
            spec = methods[name]
            version = spec["vocabulary"]
            training_data = root / version if version else data
            initial = training_data / "initial.safetensors" if version else weights
            for backend in order(i+j):
                key = f"{name}-{seed}-{backend}"
                print(key, flush=True)
                output = root / f"{key}.safetensors"
                local = root / f"{key}.local.safetensors" if version else output
                prefix = [sys.executable,"-m","gpt.decide"] if backend == "python" else [binary]
                prefix += ["--config",root / (name+".json"),"--seed",str(seed),"--threads",str(cfg["threads"])]
                def worker(phase, source, checkpoint, flags):
                    command = [*prefix,"--weights",checkpoint]
                    if backend == "rust":
                        command.append("decide")
                    command += ["--data",source,"--batch",str(cfg["batch"]),"--alias","--shortlist",*flags]
                    info = launch(command,root/f"{phase}-{key}.jsonl")
                    write(root / f"{phase}-{key}.json",info)
                flags = ["--steps",str(cfg["steps"]),"--output",local,"--eval-every",str(cfg["eval_every"])]
                if cpu_clock:
                    flags += ["--cpu-clock"]
                if spec["train_table"]:
                    flags += ["--active-rows",str(spec["rows"])]
                worker("train",training_data,initial,flags)
                if version:
                    state = load_file(local)
                    state[KEY] = restore(state[KEY],parent_table,maps[version])
                    save_file(state,output)
                worker("test",data,output,[])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=Path("configs/choices-active.json"))
    parser.add_argument("--binary",type=Path,default=Path("rust/target/debug/transformer-forge"))
    parser.add_argument("--data",type=Path,default=Path("datasets/extended/tasks"))
    parser.add_argument("--output",type=Path,required=True)
    run(parser.parse_args())

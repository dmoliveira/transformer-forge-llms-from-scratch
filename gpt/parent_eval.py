"""Re-score the frozen parent on the new suite's test rows, on both native engines."""
import argparse
from pathlib import Path
import sys

from .benchmark import digest, launch, write
from .report import read, rows, quality


def evaluate(folder, binary):
    meta = read(folder / "metadata.json")
    settings = meta["settings"]
    config = folder / (settings["iterations"][0]["name"] + ".json")
    weights = folder / "initial.safetensors"
    if digest(weights) != meta["init_sha256"]:
        raise ValueError("The initial checkpoint changed")
    results = {}
    for backend in ("python", "rust"):
        path = folder / ("parent-" + backend)
        path.mkdir()
        python = backend == "python"
        prefix = [sys.executable, "-m", "gpt.measure"] if python else [binary]
        prefix.extend(["--threads", str(settings["threads"]), "--config", config, "--weights", weights])
        if not python:
            prefix.append("bench")
        datasets, phases, batches = {}, {}, []
        for source in settings["sources"]:
            test = folder / (source + ".safetensors")
            if digest(test) != meta["datasets"][source]["test_sha256"]:
                raise ValueError("Test rows changed")
            log = path / (source + ".jsonl")
            phases[source] = launch([*prefix, "--input", test, "--batch", str(settings["micro_batch"])], log)
            observations = rows(log)
            datasets[source] = quality(observations)
            batches.extend(observations)
        results[backend] = dict(datasets=datasets, test=quality(batches), phases=phases)
        write(path / "phases.json", phases)
    write(folder / "parent.json", dict(name=settings["initial"], runs=results, binary=digest(binary)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("rust/target/debug/transformer-forge"))
    args = parser.parse_args()
    evaluate(args.folder, args.binary)

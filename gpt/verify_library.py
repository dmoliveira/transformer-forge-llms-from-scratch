"""Check the archived 14-stream teaching snapshot without installing an ML framework."""

import argparse
import hashlib
import json
import re
from pathlib import Path

# The original, immutable checksum lists. Lesson bundles have their own manifests.
ARCHIVE = {
    ".": ("38e533e2ae9daeceb9c4f8b4b5065559de9e0711f164888a47f6595cb2c9e58e", 59, 4435621761),
    "core": ("b1bf18fa2ea131f7804f15f77bb2532048241ad5de91d22a56ef323047dd629a", 12, 24069634),
    "deduction": ("c679a3cb5960f5cdf44fa7bab18d48173b4bfa1dfa94fbc6164025a1b57b6ba9", 8, 113609169),
    "proofs": ("391dacddc783e965c6f82bce73ec36a721a95a9601aac02acc65ecdb2377ebc7", 9, 41007802),
}
INVENTORIES = {
    "dba53f844d2d1c3f6ad1cea18f812bc886b131b43a203fa3363ddc950004f6ac": 13,
    "d194347bf8a10dbbc3afb12a8a6fb1095fd15152d96e1823755736609f8bc9df": 14,
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inspect_group(folder, pin, quick=False):
    expected, count, size = pin
    manifest = folder / "SHA256SUMS"
    if folder.is_symlink() or manifest.is_symlink():
        raise ValueError("Open the archive itself")
    content = manifest.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"Unexpected checksum list in {folder.name}")
    entries = {}
    total = 0
    # Only inspect the pinned files, never unrelated projects on the same volume.
    for line in content.decode().splitlines():
        sha, name = line.split("  ", 1)
        path = folder / name
        if (
            not re.fullmatch(r"[a-f0-9]{64}", sha)
            or not re.fullmatch(r"[-a-zA-Z0-9_./]+", name)
            or Path(name).is_absolute()
            or ".." in Path(name).parts
            or path in entries
            or path.is_symlink()
            or not path.is_file()
            or not path.resolve().is_relative_to(folder)
        ):
            raise ValueError(f"Invalid archive entry {name}")
        if not quick and digest(path) != sha:
            raise ValueError(f"Changed file {name}")
        total += path.stat().st_size
        entries[path] = sha
    if len(entries) != count or total != size:
        raise ValueError(f"Unexpected file count or byte total in {folder.name}")
    return entries, total + len(content)


def inspect_links(directory, entries):
    content = (directory / "inventory.json").read_bytes()
    count = INVENTORIES.get(hashlib.sha256(content).hexdigest())
    if count is None:
        raise ValueError("Expected an original 13- or 14-stream inventory")
    data = json.loads(content)
    if len(data["sources"]) != count:
        raise ValueError("Inconsistent stream count")
    for name, rec in data["sources"].items():
        path = directory / "packed" / name / "v1"
        train = path / "train.bin"
        valid = path / "validation.bin"
        if (
            not train.is_symlink()
            or entries.get(train.resolve(strict=True)) != rec["checksums"]["train"]
            or train.stat().st_size != 2 * rec["tokens"]["train"]
            or valid.is_symlink()
            or digest(valid) != rec["checksums"]["validation"]
            or json.loads((path / "manifest.json").read_bytes()) != rec
        ):
            raise ValueError(f"Check the linked files for {name}")
    return count, data["training_tokens"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("datasets/extended"))
    p.add_argument("--links", type=Path, nargs="+", default=[], help="Additional linked training roots")
    p.add_argument("--quick", action="store_true", help="Skip hashing the archived data files")
    a = p.parse_args()
    root = a.root.resolve(strict=True)
    entries = {}
    size = 0
    for name, pin in ARCHIVE.items():
        files, n = inspect_group(root / name, pin, a.quick)
        if entries.keys() & files.keys():
            raise ValueError("An archived entry belongs to multiple groups")
        entries.update(files)
        size += n
        print(name, len(files), "listed files and checksum list verified", flush=True)
    for directory in a.links:
        count, tokens = inspect_links(directory, entries)
        print(count, "streams linked,", tokens, "training tokens")
    mode = "Manifest digests and sizes only" if a.quick else "Full SHA-256 verification"
    print(mode, len(entries) + len(ARCHIVE), "archive files,", size, "bytes")


if __name__ == "__main__":
    main()

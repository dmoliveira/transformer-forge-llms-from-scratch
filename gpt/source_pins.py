"""Pin the sources of a measurement to one immutable tree before launching workers."""

import hashlib
import subprocess
from pathlib import Path


def pin_sources(paths, root=Path(".")):
    """Return revision and verified SHA-256 values using one Git batch read.

    Every source must be a regular tracked file at HEAD and must match its
    working copy. Include this helper when constructing an experiment manifest.
    """
    files = sorted(set(paths))
    if not files or any(
        not p.parts
        or p.is_absolute()
        or ".." in p.parts
        or "\n" in str(p)
        or "\r" in str(p)
        or ":" in str(p)
        for p in files
    ):
        raise ValueError("Expected relative source paths")
    revision = subprocess.check_output(
        ["git", "rev-parse", "--verify", "HEAD"], text=True, cwd=root
    ).strip()
    request = "".join(f"{revision}:{p.as_posix()}\n" for p in files).encode()
    result = subprocess.check_output(
        ["git", "cat-file", "--batch"], input=request, cwd=root
    )
    pins = {}
    offset = 0
    for path in files:
        end = result.find(b"\n", offset)
        info = result[offset:end].split()
        if (
            end < offset
            or len(info) != 3
            or info[1] != b"blob"
            or not info[2].isdigit()
        ):
            raise ValueError(f"Missing source at {revision} for {path}")
        n = int(info[2])
        offset = end + n + 2
        if offset > len(result) or result[offset - 1] != 10:
            raise ValueError("Incomplete Git object")
        blob = result[end + 1 : offset - 1]
        file = root / path
        if file.is_symlink() or not file.is_file() or file.read_bytes() != blob:
            raise ValueError(f"Working copy differs from {revision} at {path}")
        pins[path.as_posix()] = hashlib.sha256(blob).hexdigest()
    if offset != len(result):
        raise ValueError("Unexpected extra source objects")
    return revision, pins

"""Finish one explicitly selected, pinned source file without overwriting raw data.

Local verification is the default. --fetch enables bounded HTTP requests for
missing bytes. --install additionally permits a verified file to move into the
vacant canonical location. A short pre-existing .part file is kept intact.
"""

import argparse
import json
import os
import re
import shutil
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from gpt.expansion_audit import PLAN, hash_file, require, stamp
from gpt.expansion_sources import checked_hash

PIN = "7865e723e185f7ef6841d081859a4cd514caaf7619c29e7fb3a1318f40229d60"
RESERVE = 15_300_000_000
BLOCK = 32 * 1024**2


def read_range(url, start, end, total):
    query = Request(
        url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    )
    with urlopen(query, timeout=120) as stream:
        require(stream.geturl().startswith("https://"), "Invalid download transport")
        require(
            stream.status == 206
            and stream.headers.get("Content-Range") == f"bytes {start}-{end}/{total}",
            "Mismatched HTTP range",
        )
        data = stream.read(end - start + 2)
        if len(data) != end - start + 1:
            raise OSError("Truncated HTTP range")
        return data


def append_ranges(url, path, size, block=BLOCK):
    require(not path.is_symlink() and path.is_file(), "Invalid staging file")
    start = path.stat().st_size
    require(0 <= start <= size, "Staging file is too large")
    with path.open("ab") as out:
        while start < size:
            end = min(start + block, size) - 1
            for attempt in range(6):
                try:
                    data = read_range(url, start, end, size)
                    break
                except OSError as error:
                    if isinstance(error, HTTPError) and error.code in (
                        400,
                        401,
                        403,
                        404,
                    ):
                        raise ValueError(f"Source returned HTTP {error.code}") from None
                    if attempt == 5:
                        raise OSError(
                            "Download interrupted. Recheck the source and resume."
                        ) from None
                    print(stamp(), "Retry at", start, type(error).__name__, flush=True)
                    time.sleep(2**attempt)
            require(
                shutil.disk_usage(path.parent).free >= RESERVE + len(data),
                "Storage reserve reached",
            )
            require(out.tell() == start, "Concurrent staging writer")
            out.write(data)
            out.flush()
            start = out.tell()
            require(start == end + 1, "Short write")
            print(stamp(), "Staged", start, "of", size, flush=True)
        os.fsync(out.fileno())


def finish(root, key, index, fetch=False, install=False, fresh=False):
    require(hash_file(PLAN) == PIN, "Review the input lock before downloading")
    plan = json.loads(PLAN.read_text())
    require(
        key in plan and type(index) is int and 0 <= index < len(plan[key]["shards"]),
        "Unknown source/index",
    )
    recipe = plan[key]
    spec = recipe["shards"][index]
    url = f"https://huggingface.co/datasets/{recipe['repo']}/resolve/{recipe['revision']}/{spec['path']}"
    size, digest = spec["size"], spec["sha256"]
    require(re.fullmatch(r"[a-f0-9]{64}", digest) and size > 0, "Invalid shard pin")
    parent = root / "raw" / key
    require(
        parent.is_dir() and not parent.is_symlink() and not (root / "raw").is_symlink(),
        "Use an existing data directory",
    )
    target = parent / Path(spec["path"]).name
    part = target.with_name(target.name + ".part")
    stage = target.with_name(target.name + (".fresh" if fresh else ".resume"))
    require(
        not any(x.is_symlink() for x in (target, part, stage)),
        "Unexpected linked source",
    )
    if target.exists():
        require(
            checked_hash(target, size) == digest,
            "Existing source does not match the lock",
        )
        print("Already verified", key, index, size)
        return
    prefix = part.stat().st_size if part.exists() and not fresh else 0
    if prefix == size:
        selected = part
    else:
        selected = stage
        require(prefix < size, "Oversized partial source")
        length = stage.stat().st_size if stage.exists() else 0
        if length < size:
            require(
                fetch,
                "Incomplete local file. Use --fetch to transfer the remaining bytes.",
            )
            require(
                shutil.disk_usage(parent).free >= RESERVE + size - length,
                "Insufficient storage reserve",
            )
            if not stage.exists():
                with stage.open("xb") as f:
                    if prefix:
                        with part.open("rb") as src:
                            shutil.copyfileobj(src, f, 4 * 1024**2)
                    require(f.tell() == prefix, "Partial source changed during read")
            print("Resuming", key, index, stage.stat().st_size, flush=True)
            append_ranges(url, stage, size)
    require(
        checked_hash(selected, size) == digest,
        "Staged data differs from its pin. Original files preserved.",
    )
    print("Verified", key, index, size, digest, flush=True)
    if install:
        require(
            not target.exists() and not target.is_symlink(),
            "Source appeared during verification",
        )
        selected.rename(target)
        require(
            checked_hash(target, size) == digest, "Source failed readback after rename"
        )
        print("Installed and verified", key, index, size, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--install", action="store_true")
    p.add_argument(
        "--fresh", action="store_true", help="Start a separate file without .part bytes"
    )
    args = p.parse_args()
    finish(args.root, args.source, args.index, args.fetch, args.install, args.fresh)

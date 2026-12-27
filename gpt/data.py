"""Sample contiguous windows without copying the full token corpus."""

from bisect import bisect_right
from pathlib import Path

import numpy as np
import torch


class Windows:
    def __init__(self, root, sources, split, context):
        self.width = context + 1
        self.shards = []
        self.ends = []
        self.size = 0
        for source in sources:
            paths = sorted((Path(root) / "packed" / source).glob(f"*/{split}.bin"))
            if not paths:
                raise ValueError(f"No {split} shards for {source}. Run gpt.prepare first.")
            before = self.size
            for path in paths:
                if not (path.parent / "manifest.json").is_file():
                    continue
                if path.stat().st_size % 2:
                    raise ValueError(f"Invalid uint16 shard: {path}")
                count = path.stat().st_size // 2 - context
                if count > 0:
                    self.shards.append(np.memmap(path, dtype="<u2", mode="r"))
                    self.size += count
                    self.ends.append(self.size)
            if self.size == before:
                raise ValueError(f"Insufficient {split} data for {source} and context {context}")

    def batch(self, size, device, fixed=False):
        if fixed:
            starts = [i * self.size // size for i in range(size)]
        else:
            starts = torch.randint(self.size, (size,)).tolist()
        windows = np.empty((size, self.width), dtype=np.int64)
        for row, index in enumerate(starts):
            shard = bisect_right(self.ends, index)
            start = index - (self.ends[shard - 1] if shard else 0)
            windows[row] = self.shards[shard][start:start + self.width]
        return torch.from_numpy(windows).to(device)

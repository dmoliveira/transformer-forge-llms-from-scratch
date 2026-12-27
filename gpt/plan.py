"""Validated preselected windows for reproducible, fixed-budget training comparisons."""

from safetensors.torch import load_file
import torch


def load_plan(path, config, steps, eval_windows):
    if not steps:
        raise ValueError("Provide --steps for a fixed batch plan")
    data = load_file(path)
    sizes = {
        "train": (steps, config.batch_size, config.context + 1),
        "validation": (eval_windows, config.context + 1),
    }
    if set(data) != set(sizes):
        raise ValueError("A batch plan requires only train and validation tensors")
    for key, shape in sizes.items():
        value = data[key]
        if (
            value.dtype != torch.int64
            or value.shape != shape
            or value.min() < 0
            or value.max() >= config.vocab_size
        ):
            raise ValueError(f"Invalid batch plan for {key}")
    return data["train"], data["validation"]

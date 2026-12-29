"""Scale, time and numerical checks for the fixed rank-eight intervention.

Keep this module dependency-free so the published JSONL can be reviewed offline.
"""

import math
import re
from statistics import mean

RANK = 8
INTERVAL = 16
CUTS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
FIELDS = {
    "table_first_bytes",
    "basis_bytes",
    "refresh",
    "captured",
    "decomposition_ms",
    "decomposition_cpu_ms",
}


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def config_check(cfg):
    require(
        cfg["arms"] == ["dense", "projected"]
        and cfg["steps"] == 48
        and cfg["optimizer"]["tile_rows"] == 1024
        and cfg["projection"]
        == {
            "rank": RANK,
            "refresh_every": INTERVAL,
            "scale": 1.0,
            "time_cutoffs_s": list(CUTS),
            "on_refresh": "keep_moments",
            "basis": "right_singular_vectors_positive_largest_pivot",
        },
        "Invalid projection recipe",
    )


def projected_bytes(active, m, n, tile):
    require(m >= n >= RANK, "Expected a tall parameter")
    other = active - m * n
    projected = m * RANK * 4
    basis = n * RANK * 4
    return {
        "active_parameters": active,
        "first_bytes": other * 4 + projected,
        "other_second_bytes": other * 4,
        "table_first_bytes": projected,
        "table_second_bytes": projected,
        "basis_bytes": basis,
        "state_bytes": other * 8 + 2 * projected + basis,
        "table_gradient_bytes": m * n * 4,
        "table_square_bytes": projected,
        "reconstruction_tile_bytes": min(m, tile) * n * 4,
        # Thin U, singular values and V or V^T. Excludes library workspace.
        "svd_output_bytes": (m * n + n + n * n) * 4,
    }


def trace_check(row, expected, projected):
    require(
        0 < row["optimizer_cpu_ms"] <= row["train_cpu_ms"]
        and math.isfinite(row["train_cpu_ms"]),
        "Inconsistent step CPU clock",
    )
    if not projected:
        require(not FIELDS.intersection(row), "Dense arm has a projection")
        return
    refresh = (row["step"] - 1) % INTERVAL == 0
    require(FIELDS <= row.keys() and row["refresh"] is refresh, "Wrong basis refresh")
    require(
        all(row[k] == expected[k] for k in ("table_first_bytes", "basis_bytes")),
        "Unexpected projection storage",
    )
    if refresh:
        ratio = row["captured"]
        require(
            0 < row["decomposition_ms"] <= row["optimizer_ms"]
            and 0 < row["decomposition_cpu_ms"] <= row["optimizer_cpu_ms"]
            and isinstance(ratio, (float, int))
            and 0 <= ratio <= 1,
            "Invalid SVD timing or retained energy",
        )
    else:
        require(
            row["decomposition_ms"] == 0
            and row["decomposition_cpu_ms"] == 0
            and row["captured"] is None,
            "Extra decomposition",
        )


def clock(values):
    ordered = sorted(values)
    require(ordered and all(math.isfinite(x) and x > 0 for x in ordered), "Bad clock")
    n = len(ordered)
    return {
        "n": n,
        "mean_ms": mean(ordered),
        "total_ms": sum(ordered),
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
        **{f"p{k}": ordered[math.ceil(n * k / 100) - 1] for k in (50, 95, 99)},
    }


def at_budget(steps, valid):
    """The first record is the step-zero validation, available without an update."""
    elapsed = 0.0
    times = {0: 0.0}
    for row in steps:
        elapsed += row["train_ms"]
        times[row["step"]] = elapsed
    return [
        {
            "seconds": t,
            "step": r["step"],
            "loss": r["val_loss"],
            "elapsed_ms": times[r["step"]],
            "complete": r["step"] == steps[-1]["step"],
        }
        for t in CUTS
        for r in [next(v for v in reversed(valid) if times[v["step"]] <= t * 1000)]
    ]


def diagnose(arm, steps, valid, expected):
    """Compare both arms on the same refresh schedule, including the control."""
    for r in steps:
        trace_check(r, expected, arm == "projected")
    refresh = [s for s in steps if (s["step"] - 1) % INTERVAL == 0]
    normal = [s for s in steps if (s["step"] - 1) % INTERVAL != 0]
    desc = {
        "budget": at_budget(steps, valid),
        "training_cpu": clock(r["train_cpu_ms"] for r in steps),
    }
    for k, subset in (("scheduled", refresh), ("ordinary", normal)):
        desc[k] = {
            field: clock(r[field] for r in subset)
            for field in (
                "optimizer_ms",
                "optimizer_cpu_ms",
                "train_ms",
                "train_cpu_ms",
            )
        }
    if arm == "projected":
        desc["svd"] = {
            field: clock(r[field] for r in refresh)
            for field in ("decomposition_ms", "decomposition_cpu_ms")
        }
        desc["captures"] = [
            {"step": r["step"], "fraction": r["captured"]} for r in refresh
        ]
        desc["mean_capture"] = mean(r["captured"] for r in refresh)
    return desc


def check_probe(item, expected):
    require(
        item["shape"] == [40478, 64]
        and item["rank"] == RANK
        and item["max_orthogonality_error"] < 1e-5,
        "Invalid basis shape or Gram matrix",
    )
    require(
        all(
            re.fullmatch("[0-9a-f]{64}", item[k])
            for k in ("input_sha256", "output_sha256", "basis_sha256", "log_sha256")
        ),
        "Bad shared-basis receipt",
    )
    require(
        0 < item["captured"] <= 1
        and abs(item["direct_capture"] - item["captured"]) < 1e-5,
        "Gradient energy differs",
    )
    for key in ("shared", "native"):
        row = item[key]
        require(
            row["mode"] == key
            and row["refresh"] is True
            and row["first_bytes"] == expected["table_first_bytes"]
            and row["table_second_bytes"] == expected["table_second_bytes"]
            and row["basis_bytes"] == expected["basis_bytes"],
            "Probe state differs",
        )
        require(
            0 <= row["max_abs"] <= 1e-7
            and 0 <= row["mean_abs"] <= row["max_abs"]
            and 0 <= row["values_changed"] <= 40478 * 64,
            "Projected update mismatch",
        )
        if key == "shared":
            require(
                row["captured"] is None
                and row["decomposition_ms"] == row["decomposition_cpu_ms"] == 0,
                "Replay recomputed basis",
            )
        else:
            require(
                abs(row["captured"] - item["captured"]) < 1e-5
                and min(row["decomposition_ms"], row["decomposition_cpu_ms"]) > 0,
                "Native basis mismatch",
            )
    require(
        0 <= item["vs_worker"] <= 1e-7,
        "Shared-basis check does not match the real worker",
    )


def validation_pairs(training, previous):
    output = []
    for name, run in sorted(training.items()):
        for other in ("dense", "factored"):
            f, s, _, t = name.split("-")
            prior = f"{f}-{s}-{other}-{t}"
            old = previous[prior]
            require(
                run["config_sha256"] == old["config_sha256"]
                and run["plan_sha256"] == old["plan_sha256"],
                "Prior training inputs differ",
            )
            for a, b in zip(old["validation"], run["validation"], strict=True):
                require(a["step"] == b["step"], "Unmatched validation step")
                output.append(
                    {
                        "run": name,
                        "prior_run": prior,
                        "step": a["step"],
                        "previous": a["val_loss"],
                        "current": b["val_loss"],
                        "delta": b["val_loss"] - a["val_loss"],
                    }
                )
    return output

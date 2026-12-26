"""Corrupt an uploaded dataset with one fault, its parameters drawn at random (SPEC 2.2).

This adapts any upload to the injectors that the tests and the acceptance run
use, so the demo and the evaluation share the same faults.
"""

from __future__ import annotations

import secrets
from typing import Any

import numpy as np
import pandas as pd

from injectors import inject_contamination, inject_duplicates, inject_imbalance, inject_leak
from preflight.context import build_context
from preflight.io_load import load_csv_bytes
from preflight.profile import Task

FAULTS = ("Leak", "Duplicates", "Contamination", "Imbalance")


def available_faults(task: Task) -> list[str]:
    """The fault types that make sense for a task: regression has no classes."""
    return [f for f in FAULTS if not (f == "Imbalance" and task == "regression")]


def inject_fault(
    raw: bytes, target: str, fault: str, task: Task | None = None, seed: int | None = None
) -> tuple[bytes, dict[str, Any]]:
    """Return corrupted CSV bytes, and what was drawn. The seed is random by default."""
    if fault not in FAULTS:
        raise ValueError(f"unknown fault {fault!r}")
    seed = secrets.randbits(32) if seed is None else seed
    rng = np.random.default_rng(seed)
    ctx = build_context(load_csv_bytes(raw), target, task)

    # The injectors expect a target called `y`, holding class codes or floats.
    names = {c: f"c{i}" for i, c in enumerate(ctx.df.columns)} | {target: "y"}
    df = ctx.df.rename(columns=names).reset_index(drop=True)
    classes = None
    if ctx.task == "regression":
        df["y"] = df["y"].astype(float)
    else:
        codes, classes = pd.factorize(df["y"], sort=True)
        df["y"] = codes

    if fault not in available_faults(ctx.task):
        raise ValueError(f"{fault} does not apply to {ctx.task} targets")
    if fault == "Leak":
        categorical = classes is not None and bool(rng.integers(2))
        out, truth = inject_leak(df, rng, categorical)
        truth["categorical"] = categorical
    elif fault == "Duplicates":
        out, truth = inject_duplicates(df, rng)
    elif fault == "Contamination":
        out, truth = inject_contamination(df, rng, ctx.split.folds)
        truth["test_rows"] = len(truth["test_rows"])
    else:
        out, truth = inject_imbalance(df, rng)
        truth["class"] = str(classes[1])

    if classes is not None:
        out["y"] = np.asarray(classes, dtype=object)[out["y"].to_numpy()]
    out = out.rename(columns={new: old for old, new in names.items()})
    return out.to_csv(index=False).encode(), {"fault": fault, **truth, "seed": seed}


def describe(drawn: dict[str, Any]) -> str:
    """One log line with every drawn parameter."""
    return "INJECTED " + "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in drawn.items())

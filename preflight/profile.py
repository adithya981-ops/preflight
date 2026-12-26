"""Per-column profiling and task inference (SPEC 4.2, stage 2 of section 5)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from preflight.errors import DatasetRejected

Task = Literal["binary", "multiclass", "regression"]
TASKS: tuple[Task, ...] = ("binary", "multiclass", "regression")
MAX_NUMERIC_CLASSES = 20
TOP_VALUES = 10


@dataclass(frozen=True)
class ColumnProfile:
    """Measured facts about one column. Statistics that do not apply are None."""

    name: str
    dtype: str
    numeric: bool
    distinct: int
    null_count: int
    null_rate: float
    memory_bytes: int
    min: float | None = None
    max: float | None = None
    mean: float | None = None
    std: float | None = None
    skew: float | None = None
    top_values: list[tuple[str, int]] | None = None


@dataclass(frozen=True)
class TaskInference:
    """The task in use, and the evidence shown to the user beside it."""

    task: Task
    inferred_task: Task
    overridden: bool
    evidence: dict[str, Any]


def is_numeric(s: pd.Series) -> bool:
    """True for number columns. Booleans count as categories, not numbers."""
    return is_numeric_dtype(s) and not is_bool_dtype(s)


def profile_frame(df: pd.DataFrame) -> dict[str, ColumnProfile]:
    """Profile every column, keyed by column name in file order."""
    return {str(name): _profile_column(str(name), df[name]) for name in df.columns}


def _profile_column(name: str, s: pd.Series) -> ColumnProfile:
    numeric = is_numeric(s)
    common: dict[str, Any] = {
        "name": name,
        "dtype": str(s.dtype),
        "numeric": numeric,
        "distinct": int(s.nunique()),
        "null_count": int(s.isna().sum()),
        "null_rate": float(s.isna().mean()) if len(s) else 0.0,
        "memory_bytes": int(s.memory_usage(index=False, deep=True)),
    }
    if not numeric:
        counts = s.dropna().astype(str).value_counts()
        # Ties are broken by value so that the order is deterministic.
        top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_VALUES]
        return ColumnProfile(**common, top_values=[(str(v), int(c)) for v, c in top])
    with np.errstate(all="ignore"):
        stats = {
            "min": s.min(),
            "max": s.max(),
            "mean": s.mean(),
            "std": s.std(),
            "skew": s.skew(),
        }
    return ColumnProfile(**common, **{k: _finite_or_none(v) for k, v in stats.items()})


def _finite_or_none(value: Any) -> float | None:
    return float(value) if pd.notna(value) and np.isfinite(value) else None


def infer_task(target: pd.Series, override: Task | None = None) -> TaskInference:
    """Infer the task from the target's values, never from its name.

    Non-numeric targets with three or more distinct values are always
    multiclass, however many classes there are.
    """
    y = target.dropna()
    distinct = int(y.nunique())
    if distinct < 2:
        raise DatasetRejected("target_constant", f"The target has {distinct} distinct value(s); there is nothing to predict.")

    numeric = is_numeric(y)
    if numeric and not np.isfinite(y.to_numpy(dtype=float)).all():
        raise DatasetRejected("target_not_finite", "The target contains infinite values.")
    has_fraction = bool((y.to_numpy(dtype=float) % 1 != 0).any()) if numeric else None

    inferred: Task
    if distinct == 2:
        inferred = "binary"
    elif not numeric or (distinct <= MAX_NUMERIC_CLASSES and not has_fraction):
        inferred = "multiclass"
    else:
        inferred = "regression"

    task = override or inferred
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; expected one of {TASKS}")
    if task == "regression" and not numeric:
        raise DatasetRejected("task_mismatch", "Regression needs a numeric target.")
    if task == "binary" and distinct != 2:
        raise DatasetRejected("task_mismatch", f"Binary classification needs 2 target values; found {distinct}.")
    if task == "multiclass" and distinct < 3:
        raise DatasetRejected("task_mismatch", f"Multiclass needs at least 3 target values; found {distinct}.")

    return TaskInference(
        task=task,
        inferred_task=inferred,
        overridden=task != inferred,
        evidence={
            "distinct": distinct,
            "dtype": str(target.dtype),
            "numeric": numeric,
            "has_fractional_values": has_fraction,
        },
    )

"""Synthetic faults with randomised parameters and known ground truth (SPEC 13.1).

Each injector takes a clean frame whose target column is `y`, and returns a
corrupted copy plus a dict saying exactly what it did.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from preflight.splitting import Fold

Injected = tuple[pd.DataFrame, dict[str, Any]]


def _insert(df: pd.DataFrame, values: Any, rng: np.random.Generator) -> tuple[pd.DataFrame, str]:
    out = df.copy()
    name = f"x{rng.integers(1000, 10_000)}"
    out.insert(int(rng.integers(0, df.shape[1])), name, values)
    return out, name


def inject_leak(df: pd.DataFrame, rng: np.random.Generator, categorical: bool = False) -> Injected:
    """Add a column built from the target plus noise."""
    y = df["y"]
    if y.dtype.kind == "f":
        noise = float(rng.uniform(0.0, 0.1))
        values = y + rng.normal(0, noise * y.std(), len(y))
    else:
        noise = float(rng.uniform(0.0, 0.02))
        flip = rng.random(len(y)) < noise
        codes = np.where(flip, rng.permutation(y.to_numpy()), y.to_numpy())
        values = np.array([f"k{c}" for c in codes]) if categorical else codes + rng.uniform(0, 0.4, len(y))
    out, name = _insert(df, values, rng)
    return out, {"column": name, "noise": noise}


def inject_duplicates(df: pd.DataFrame, rng: np.random.Generator) -> Injected:
    """Append copies of randomly chosen rows, then shuffle."""
    count = int(rng.integers(1, len(df) // 3))
    picked = rng.integers(0, len(df), count)
    out = pd.concat([df, df.iloc[picked]]).sample(frac=1, random_state=int(rng.integers(1 << 31)))
    return out.reset_index(drop=True), {"count": count, "largest_group": int(np.bincount(picked).max()) + 1}


def inject_contamination(df: pd.DataFrame, rng: np.random.Generator, folds: Sequence[Fold]) -> Injected:
    """Copy held-out rows' features over training rows, in every fold.

    Each copy sits in a different fold from its source, so with several folds
    both rows are contaminated: each is held out while the other is trained on.
    The target and row count are unchanged, so the split stays the same.
    """
    smallest = min(len(f.test) for f in folds)
    count = int(rng.integers(1, max(2, smallest // 4)))
    held_out = [rng.permutation(f.test) for f in folds]
    sources = np.concatenate([rows[:count] for rows in held_out])
    if len(folds) == 1:
        destinations = rng.choice(folds[0].train, count, replace=False)
        contaminated = sources
    else:
        destinations = np.concatenate([held_out[(i + 1) % len(folds)][count : 2 * count] for i in range(len(folds))])
        contaminated = np.concatenate([sources, destinations])
    features = [c for c in df.columns if c != "y"]
    out = df.copy()
    out.loc[destinations, features] = df.loc[sources, features].to_numpy()
    return out, {"per_fold": count, "test_rows": sorted(int(i) for i in contaminated)}


def inject_imbalance(df: pd.DataFrame, rng: np.random.Generator) -> Injected:
    """Downsample class 1 to a random small fraction of the largest other class."""
    rest, minority = df[df["y"] != 1], df[df["y"] == 1]
    majority = rest[rest["y"] == rest["y"].mode()[0]]
    # A class of one row would be dropped on load, taking the fault with it.
    keep = max(2, int(len(majority) * rng.uniform(0.03, 0.15)))
    out = pd.concat([rest, minority.head(keep)]).sample(frac=1, random_state=int(rng.integers(1 << 31)))
    return out.reset_index(drop=True), {"ratio": keep / len(majority), "minority": keep, "majority": len(majority)}


def inject_id_column(df: pd.DataFrame, rng: np.random.Generator, kind: str) -> Injected:
    """Add a unique column: `sequential` integers, or `uuid`-like strings."""
    if kind == "sequential":
        values: Any = np.arange(len(df)) + int(rng.integers(0, 100_000))
    else:
        values = [rng.bytes(16).hex() for _ in range(len(df))]
    out, name = _insert(df, values, rng)
    return out, {"column": name}


def inject_constant(df: pd.DataFrame, rng: np.random.Generator, exceptions: int = 0) -> Injected:
    """Add a column holding one random value, except on `exceptions` rows."""
    value = int(rng.integers(0, 1000))
    values = np.full(len(df), value)
    values[rng.choice(len(df), exceptions, replace=False)] = value + 1
    out, name = _insert(df, values, rng)
    return out, {"column": name, "value": value, "share": 1 - exceptions / len(df)}

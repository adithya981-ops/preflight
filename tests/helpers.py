"""Clean base data and shortcuts shared by the check tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from preflight.checks.base import Finding, Skipped
from preflight.context import AuditContext, build_context
from preflight.io_load import load_csv_bytes
from preflight.registry import all_checks, run_check


def clean(task: str = "binary", n: int = 600, seed: int = 0) -> pd.DataFrame:
    """Learnable data with none of the faults the checks look for."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.choice(["p", "q", "r"], n)})
    # Spread over enough columns that no single one is dominant.
    df = df.assign(d=rng.normal(size=n), e=rng.normal(size=n), f=rng.normal(size=n))
    signal = df[["a", "b", "d", "e", "f"]].sum(axis=1) + rng.normal(0, 0.5, n)
    if task == "regression":
        return df.assign(y=signal)
    return df.assign(y=pd.qcut(signal, 2 if task == "binary" else 3, labels=False))


def context(df: pd.DataFrame) -> AuditContext:
    """Build a context the way an upload does, through CSV bytes."""
    return build_context(load_csv_bytes(df.to_csv(index=False).encode()), "y")


def _run(df: pd.DataFrame, check: str) -> list[Finding] | Skipped:
    (selected,) = [c for c in all_checks() if c.name == check]
    return run_check(selected, context(df))


def found(df: pd.DataFrame, check: str) -> list[Finding]:
    """The findings one check reports. Fails if that check was skipped."""
    outcome = _run(df, check)
    assert not isinstance(outcome, Skipped), outcome
    return outcome


def skip_of(df: pd.DataFrame, check: str) -> Skipped:
    """The skip record one check reports. Fails if that check ran."""
    outcome = _run(df, check)
    assert isinstance(outcome, Skipped), outcome
    return outcome

"""Identifier columns (SPEC 6.7) and constant or near-constant columns (6.8)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from preflight.checks.base import Check, Finding, Fix, Skipped, make_provenance, plain
from preflight.context import AuditContext
from preflight.profile import is_numeric
from preflight.registry import register

# Candidate generation only: these never set a finding's rank or its cost.
DISTINCT_RATIO_THRESHOLD = 0.99
TOP_SHARE_THRESHOLD = 0.995
SAMPLE_VALUES = 3


def identifier_stats(s: pd.Series) -> dict[str, Any]:
    """Measure how close a column is to having a different value on every row."""
    return {
        "distinct_ratio": s.nunique() / len(s),
        "has_fractional_values": _has_fraction(s),
        "dtype": str(s.dtype),
        "sample_values": [plain(v) for v in s.dropna().head(SAMPLE_VALUES)],
    }


def constant_stats(s: pd.Series) -> dict[str, Any]:
    """Measure the most common value's share.

    Null counts as a value: a column holding one value and many nulls still
    varies, and the model can use that.
    """
    counts = s.value_counts(dropna=False)
    return {
        "distinct_including_null": len(counts),
        "top_value": plain(counts.index[0]),
        "top_value_share": int(counts.iloc[0]) / len(s),
        "variance": plain(s.var()) if is_numeric(s) else None,
    }


def _has_fraction(s: pd.Series) -> bool:
    if not is_numeric(s):
        return False
    values = s.to_numpy(dtype=float, na_value=np.nan)
    return bool((values[np.isfinite(values)] % 1 != 0).any())


@register
class IdentifierColumns(Check):
    name = "identifier_column"

    def run(self, ctx: AuditContext) -> list[Finding] | Skipped:
        findings = []
        for column in ctx.X.columns:
            stats = identifier_stats(ctx.df[column])
            # Decimal measurements are naturally all distinct, so they are exempt.
            if stats["has_fractional_values"] or stats["distinct_ratio"] < DISTINCT_RATIO_THRESHOLD:
                continue
            findings.append(
                Finding(
                    id=f"{self.name}::{column}",
                    check=self.name,
                    severity_hint="medium",
                    column=column,
                    title="Column has a different value on almost every row",
                    statistic={"name": "distinct_ratio", "value": stats["distinct_ratio"]},
                    evidence=stats,
                    proposed_fix=Fix("drop_column", "column", {"column": column}),
                    provenance=make_provenance(
                        "checks.columns.identifier_stats", ctx, candidate_threshold=DISTINCT_RATIO_THRESHOLD
                    ),
                )
            )
        return findings


@register
class ConstantColumns(Check):
    name = "constant_column"

    def run(self, ctx: AuditContext) -> list[Finding] | Skipped:
        findings = []
        for column in ctx.X.columns:
            stats = constant_stats(ctx.df[column])
            if stats["top_value_share"] < TOP_SHARE_THRESHOLD:
                continue
            constant = stats["distinct_including_null"] == 1
            findings.append(
                Finding(
                    id=f"{self.name}::{column}",
                    check=self.name,
                    severity_hint="low",
                    column=column,
                    title="Column has only one value" if constant else "Column has the same value on almost every row",
                    statistic={"name": "top_value_share", "value": stats["top_value_share"]},
                    evidence=stats,
                    proposed_fix=Fix("drop_column", "column", {"column": column}),
                    provenance=make_provenance(
                        "checks.columns.constant_stats", ctx, candidate_threshold=TOP_SHARE_THRESHOLD
                    ),
                )
            )
        return findings

"""Exact duplicate rows (SPEC 6.4)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from preflight.checks.base import Check, Finding, Fix, Skipped, make_provenance
from preflight.context import AuditContext
from preflight.registry import register
from preflight.rows import row_hashes


def duplicate_stats(ctx: AuditContext) -> dict[str, Any]:
    """Measure exact duplicates, and identical features with different targets."""
    group_sizes = pd.Series(row_hashes(ctx.df)).value_counts()
    # Copies beyond the first occurrence: exactly what the fix would remove.
    duplicates = int((group_sizes - 1).sum())
    targets_per_group = ctx.y.groupby(row_hashes(ctx.X)).transform("nunique")
    return {
        "duplicate_count": duplicates,
        "duplicate_fraction": duplicates / len(ctx.df),
        "largest_group_size": int(group_sizes.max()),
        "conflicting_target_rows": int((targets_per_group > 1).sum()),
    }


def duplicated_rows(ctx: AuditContext) -> frozenset[int]:
    """Positions of every row that has at least one exact copy."""
    return frozenset(np.flatnonzero(pd.Series(row_hashes(ctx.df)).duplicated(keep=False)).tolist())


@register
class DuplicateRows(Check):
    name = "duplicate_rows"

    def run(self, ctx: AuditContext) -> list[Finding] | Skipped:
        stats = duplicate_stats(ctx)
        if stats["duplicate_count"] == 0:
            return []
        return [
            Finding(
                id=self.name,
                check=self.name,
                severity_hint="medium",
                column=None,
                title="Some rows are exact copies of other rows",
                statistic={"name": "duplicate_fraction", "value": stats["duplicate_fraction"]},
                evidence=stats,
                proposed_fix=Fix("dedupe", "row_removal", {"key": "all_columns", "keep": "first"}),
                provenance=make_provenance("checks.duplicates.duplicate_stats", ctx),
                affected_rows=duplicated_rows(ctx),
            )
        ]

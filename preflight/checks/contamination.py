"""Train/test contamination: held-out rows that also appear in training (SPEC 6.3)."""

from __future__ import annotations

from typing import Any

import numpy as np

from preflight.checks.base import Check, Finding, Fix, Skipped, make_provenance
from preflight.context import AuditContext
from preflight.registry import register
from preflight.rows import row_hashes

EXAMPLE_ROWS = 3


def split_overlap(ctx: AuditContext) -> tuple[dict[str, Any], np.ndarray]:
    """Find held-out rows whose features match a training row, over every fold.

    Returns the evidence and the positions of those rows.
    """
    hashes = row_hashes(ctx.X)
    folds = ctx.split.folds
    shared = [f.test[np.isin(hashes[f.test], hashes[f.train])] for f in folds]
    rows = np.sort(np.concatenate(shared))
    held_out = sum(len(f.test) for f in folds)
    evidence = {
        "contaminated_test_rows": len(rows),
        "contaminated_test_fraction": len(rows) / held_out,
        "held_out_rows": held_out,
        "contaminated_rows_by_fold": [len(s) for s in shared],
        # 0-based data-row positions in the uploaded file.
        "example_rows": [int(i) for i in ctx.df.index[rows[:EXAMPLE_ROWS]]],
    }
    return evidence, rows


@register
class TrainTestContamination(Check):
    name = "train_test_contamination"

    def run(self, ctx: AuditContext) -> list[Finding] | Skipped:
        overlap, rows = split_overlap(ctx)
        if overlap["contaminated_test_rows"] == 0:
            return []
        return [
            Finding(
                id=self.name,
                check=self.name,
                severity_hint="high",
                column=None,
                title="Some test rows also appear in the training data",
                statistic={"name": "contaminated_test_fraction", "value": overlap["contaminated_test_fraction"]},
                evidence=overlap,
                # Keyed on features, like the detection, so the fix removes all of it
                # without moving the split or touching a held-out row.
                proposed_fix=Fix("drop_contaminated_training_rows", "row_removal", {"key": "features"}),
                provenance=make_provenance("checks.contamination.split_overlap", ctx, folds=len(ctx.split.folds)),
                affected_rows=frozenset(rows.tolist()),
            )
        ]

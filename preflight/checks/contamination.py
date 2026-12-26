"""Train/test contamination: held-out rows that also appear in training (SPEC 6.3)."""

from __future__ import annotations

from typing import Any

import numpy as np

from preflight.checks.base import Check, Finding, Fix, Skipped, make_provenance
from preflight.context import AuditContext
from preflight.registry import register
from preflight.rows import row_hashes

EXAMPLE_ROWS = 3


def split_overlap(ctx: AuditContext) -> dict[str, Any]:
    """Count held-out rows whose features are identical to a training row's."""
    fold = ctx.split.check_fold
    hashes = row_hashes(ctx.X)
    shared = fold.test[np.isin(hashes[fold.test], hashes[fold.train])]
    return {
        "contaminated_test_rows": len(shared),
        "contaminated_test_fraction": len(shared) / len(fold.test),
        # 0-based data-row positions in the uploaded file.
        "example_rows": [int(i) for i in ctx.df.index[shared[:EXAMPLE_ROWS]]],
    }


@register
class TrainTestContamination(Check):
    name = "train_test_contamination"

    def run(self, ctx: AuditContext) -> list[Finding] | Skipped:
        overlap = split_overlap(ctx)
        if overlap["contaminated_test_rows"] == 0:
            return []
        fold = ctx.split.check_fold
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
                provenance=make_provenance(
                    "checks.contamination.split_overlap", ctx, rows_train=len(fold.train), rows_test=len(fold.test)
                ),
            )
        ]

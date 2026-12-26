"""The run receipt: what is needed to repeat an audit and check it matches."""

from __future__ import annotations

import platform
from typing import Any

from preflight.checks.base import library_versions
from preflight.context import AuditContext


def build_receipt(ctx: AuditContext, seconds: float) -> dict[str, Any]:
    """Assemble the receipt from what the session actually did."""
    return {
        "sha256": ctx.sha256,
        "rows_uploaded": ctx.rows_uploaded,
        "rows_used": len(ctx.df),
        "columns": ctx.df.shape[1],
        "encoding": ctx.encoding,
        "delimiter": ctx.delimiter,
        "target": ctx.target,
        "task": ctx.task,
        "task_overridden": ctx.task_inference.overridden,
        "seed": ctx.split.seed,
        "split_mode": ctx.split.mode,
        "folds": len(ctx.split.folds),
        "model_fits": {
            "reference": ctx.reference_fits,
            "variants": ctx.variant_fits,
            "total": ctx.reference_fits + ctx.variant_fits,
        },
        "notes": list(ctx.notes),
        "library_versions": {"python": platform.python_version(), **library_versions()},
        "seconds": seconds,
    }

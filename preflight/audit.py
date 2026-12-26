"""The pipeline end to end: load, detect, measure, rank, receipt."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from preflight.checks.base import Skipped
from preflight.context import build_context
from preflight.impact import measure_findings
from preflight.io_load import load_csv_bytes
from preflight.merging import merge_same_rows
from preflight.profile import Task
from preflight.ranking import Ranking, rank_findings
from preflight.receipt import build_receipt
from preflight.registry import run_checks


@dataclass(frozen=True)
class AuditReport:
    """The result of one audit. The JSON form is exactly what a UI renders."""

    ranking: Ranking
    skipped: list[Skipped]
    receipt: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ranked": [f.to_dict() for f in self.ranking.ranked],
            "negligible": [f.to_dict() for f in self.ranking.negligible],
            "noise": [f.to_dict() for f in self.ranking.noise],
            "unmeasured": [f.to_dict() for f in self.ranking.unmeasured],
            "skipped_checks": [s.to_dict() for s in self.skipped],
            "receipt": self.receipt,
        }


def run_audit(raw: bytes, target: str, task: Task | None = None) -> AuditReport:
    """Audit one CSV. Raises DatasetRejected if it fails the input contract."""
    start = time.perf_counter()
    ctx = build_context(load_csv_bytes(raw), target, task)
    detected = run_checks(ctx)
    ctx.reference  # the receipt reports a reference even when nothing was found
    ranking = rank_findings(measure_findings(ctx, merge_same_rows(detected.findings)))
    return AuditReport(ranking, detected.skipped, build_receipt(ctx, time.perf_counter() - start))

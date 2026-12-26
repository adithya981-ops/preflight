"""Class imbalance (SPEC 6.6)."""

from __future__ import annotations

from typing import Any

from preflight.checks.base import Check, Finding, Fix, Skipped, make_provenance
from preflight.context import AuditContext
from preflight.registry import register

# Candidate generation only: these never set a finding's rank or its cost.
RATIO_THRESHOLD = 0.2
ACCURACY_MARGIN = 0.02


def class_balance(ctx: AuditContext) -> dict[str, Any]:
    """Measure class frequencies, and the baseline against always guessing the majority."""
    counts = ctx.y.value_counts()
    total = int(counts.sum())
    return {
        "imbalance_ratio": float(counts.min() / counts.max()),
        "classes": [{"label": str(k), "count": int(c), "share": int(c) / total} for k, c in counts.items()],
        "majority_only_accuracy": float(counts.max() / total),
        "baseline_accuracy": ctx.reference.mean("accuracy"),
        "baseline_per_class_recall": ctx.reference.mean_recall(),
    }


@register
class ClassImbalance(Check):
    name = "class_imbalance"
    applies_to = frozenset({"binary", "multiclass"})

    def run(self, ctx: AuditContext) -> list[Finding] | Skipped:
        balance = class_balance(ctx)
        triggers = []
        if balance["imbalance_ratio"] < RATIO_THRESHOLD:
            triggers.append("low_imbalance_ratio")
        # A baseline below the majority guess is the same failure, only worse.
        if balance["baseline_accuracy"] - balance["majority_only_accuracy"] <= ACCURACY_MARGIN:
            triggers.append("baseline_no_better_than_majority")
        if not triggers:
            return []
        title = (
            "Classes are heavily imbalanced"
            if "low_imbalance_ratio" in triggers
            else "The baseline barely beats always guessing the most common class"
        )
        return [
            Finding(
                id=self.name,
                check=self.name,
                severity_hint="medium",
                column=None,
                title=title,
                statistic={"name": "imbalance_ratio", "value": balance["imbalance_ratio"]},
                evidence={**balance, "triggers": triggers},
                # ROC-AUC ignores the decision threshold, which is what weighting moves.
                proposed_fix=Fix("class_weight", "model_param", {"class_weight": "balanced"}, metric="macro_f1"),
                provenance=make_provenance(
                    "checks.imbalance.class_balance",
                    ctx,
                    baseline_mode=ctx.reference.mode,
                    ratio_threshold=RATIO_THRESHOLD,
                    accuracy_margin=ACCURACY_MARGIN,
                ),
            )
        ]

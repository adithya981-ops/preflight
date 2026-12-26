"""The impact engine: apply one fix, retrain, measure the paired difference.

It iterates over findings and knows nothing about the checks that made them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import Any

import numpy as np
from lightgbm.basic import LightGBMError
from scipy.stats import ttest_1samp

from preflight.checks.base import Finding, Fix
from preflight.context import AuditContext
from preflight.fixes import apply_fix
from preflight.modeling import METRIC_LABELS, Evaluation, FoldData, evaluate

# The two gates a finding must pass to be ranked (SPEC 7.4).
MAX_P_VALUE = 0.05
MIN_ABS_DELTA = 0.005


class ScopeViolation(RuntimeError):
    """A fix changed something outside its scope. Always a bug, never a skip."""


class NothingLeftToTrain(ValueError):
    """A fix removed every training row, or left only one class to learn."""


def measure_findings(
    ctx: AuditContext, findings: list[Finding], on_stage: Callable[[str], None] = lambda stage: None
) -> list[Finding]:
    """Measure every finding's fix against the one cached reference."""
    measured = []
    for i, f in enumerate(findings, start=1):
        on_stage(f"MEASURING fix {i} of {len(findings)}")
        measured.append(replace(f, measurement=measure_fix(ctx, f.proposed_fix)))
    if findings and ctx.reference_fits != len(ctx.split.folds):
        raise RuntimeError(f"the reference was fit {ctx.reference_fits} times for {len(ctx.split.folds)} fold(s)")
    return measured


def measure_fix(ctx: AuditContext, fix: Fix) -> dict[str, Any]:
    """Retrain with a single fix applied and compare fold by fold."""
    reference = ctx.reference
    try:
        variant = evaluate(ctx.X, ctx.y, ctx.task, ctx.split, partial(apply_within_scope, fix=fix))
    except (ValueError, LightGBMError) as exc:
        return {"status": "skipped", "reason": "fit_failed", "detail": f"{type(exc).__name__}: {exc}"}
    ctx.variant_fits += len(variant.folds)
    return compare(reference, variant, fix)


def apply_within_scope(before: FoldData, fix: Fix) -> FoldData:
    """Apply a fix to one fold, then verify it stayed inside its scope."""
    # The fix gets copies, so not even an in-place edit can reach the originals.
    after = apply_fix(
        FoldData(before.X_train.copy(), before.y_train.copy(), before.X_test.copy(), dict(before.model_overrides)), fix
    )

    def require(ok: bool, what: str) -> None:
        if not ok:
            raise ScopeViolation(f"{fix.scope} fix {fix.kind!r} changed {what}")

    kept = list(after.X_test.columns)
    require(set(kept) <= set(before.X_test.columns), "the held-out columns")
    require(after.X_test.equals(before.X_test[kept]), "held-out rows")
    require(list(after.X_train.columns) == kept, "the training columns only")
    if fix.scope != "column":
        require(kept == list(before.X_test.columns), "the columns")
    if fix.scope != "row_removal":
        require(after.X_train.equals(before.X_train[kept]), "training rows")
        require(np.array_equal(after.y_train, before.y_train), "training targets")
    else:
        # The index is unique, so it shows that rows were dropped, not edited.
        rows = before.X_train.index.get_indexer(after.X_train.index)
        require(bool((rows >= 0).all()) and len(set(rows)) == len(rows), "the set of training rows")
        require(after.X_train.equals(before.X_train.iloc[rows]), "training values")
        require(np.array_equal(after.y_train, before.y_train[rows]), "training targets")
    if fix.scope != "model_param":
        require(after.model_overrides == before.model_overrides, "the model")

    if len(after.y_train) == 0 or len(np.unique(after.y_train)) < 2:
        raise NothingLeftToTrain("the fix leaves fewer than two distinct training targets in a fold")
    return after


def compare(reference: Evaluation, variant: Evaluation, fix: Fix) -> dict[str, Any]:
    """Summarise the paired per-fold differences and apply both gates.

    `noise` fails the statistical gate; `negligible` passes it but fails the
    practical one. A single split has no spread, so only the practical gate
    can apply there.
    """
    metric = fix.metric or reference.metric
    pairs = list(zip(reference.values(metric), variant.values(metric)))
    fold_deltas = [None if r is None or v is None else v - r for r, v in pairs]
    deltas = [d for d in fold_deltas if d is not None]
    kfold = reference.mode == "kfold_5"
    if len(deltas) < (2 if kfold else 1):
        return {
            "status": "skipped",
            "reason": "metric_undefined",
            "detail": f"{METRIC_LABELS[metric]} is defined on {len(deltas)} of {len(pairs)} fold(s).",
        }

    delta = float(np.mean(deltas))
    out: dict[str, Any] = {
        "status": "measured",
        "mode": reference.mode,
        "metric": metric,
        "reference_score": _paired_mean(pairs, 0),
        "variant_score": _paired_mean(pairs, 1),
        "delta": delta,
    }
    practical = abs(delta) >= MIN_ABS_DELTA
    if not practical:
        out["status"] = "negligible"
    if kfold:
        p_value = _paired_p_value(deltas)
        statistical = p_value is not None and p_value < MAX_P_VALUE
        if not statistical:
            out["status"] = "noise"
        out |= {
            "delta_sd": float(np.std(deltas, ddof=1)),
            "delta_range": [min(deltas), max(deltas)],
            "fold_deltas": fold_deltas,
            "p_value": p_value,
            "passes_statistical_gate": statistical,
        }
    out["passes_practical_gate"] = practical
    out["also_reported"] = _other_metrics(reference, variant, metric)
    out["reading"] = _reading(out, fix, len(deltas))
    out["seconds"] = variant.seconds
    return out


def _paired_p_value(deltas: list[float]) -> float | None:
    """Two-sided paired t-test on the per-fold differences.

    None when no fold changed at all: there is no effect to test.
    """
    if not any(deltas):
        return None
    if len(set(deltas)) == 1:
        return 0.0  # the same non-zero change in every fold: t is infinite
    return float(ttest_1samp(deltas, 0.0).pvalue)


def _paired_mean(pairs: list[tuple[float | None, float | None]], side: int) -> float:
    """Mean of one side over the folds where both sides are defined."""
    return float(np.mean([p[side] for p in pairs if None not in p]))


def _other_metrics(reference: Evaluation, variant: Evaluation, judged_on: str) -> dict[str, dict[str, float]]:
    out = {}
    for name in reference.folds[0].metrics:
        pairs = list(zip(reference.values(name), variant.values(name)))
        if name == judged_on or not any(None not in p for p in pairs):
            continue
        before, after = _paired_mean(pairs, 0), _paired_mean(pairs, 1)
        out[name] = {"reference_score": before, "variant_score": after, "delta": after - before}
    return out


def _reading(m: dict[str, Any], fix: Fix, folds: int) -> str:
    """Say what was measured in plain words, without claiming a cause."""
    label, delta = METRIC_LABELS[m["metric"]], m["delta"]
    if delta == 0:
        return f"This fix does not change {label}: no measurable cost."
    text = f"With only this fix applied, {label} {'rises' if delta > 0 else 'falls'} by {abs(delta):.4f}"
    if "delta_sd" not in m:
        text += " (single split, no spread)."
    else:
        text += f", give or take {m['delta_sd']:.4f} across {folds} folds (paired t-test p = {m['p_value']:.3g})."
    if m["status"] == "noise":
        return text + " The change is not consistent enough across folds to tell apart from noise, so we cannot call it real."
    if m["status"] == "negligible":
        consistent = "The change is consistent across folds, but it" if "delta_sd" in m else "The change"
        return text + f" {consistent} is smaller than {MIN_ABS_DELTA}, too small to matter in practice."
    if delta < 0 and fix.scope == "column":
        text += " The model was relying on this column; that is only valid if its value is available before prediction time."
    if delta < 0 and fix.scope == "row_removal":
        text += " The original score was higher with the removed rows in training."
    return text

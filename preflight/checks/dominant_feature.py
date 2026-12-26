"""Columns that predict the target almost as well as the full model (SPEC 6.1).

A high score has two possible causes: the column is a strong, legitimate
predictor, or its value is only known after the outcome. Statistics cannot tell
them apart, so this check reports what it measured and asks the user.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from preflight.checks.base import Check, Finding, Fix, Skipped, make_provenance
from preflight.context import AuditContext
from preflight.modeling import auc_score, encode_target, to_category
from preflight.profile import is_numeric
from preflight.registry import register
from preflight.splitting import SEED

# Candidate generation only: these never set a finding's rank or its cost.
AUC_THRESHOLD = 0.80
R2_THRESHOLD = 0.70
PROBE_DEPTH = 3


@dataclass(frozen=True)
class Probe:
    """The held-out score of a shallow tree that sees a single column."""

    column: str
    score: float
    top_split: dict[str, Any] | None


def single_feature_probe(ctx: AuditContext) -> list[Probe] | None:
    """Score every column alone, best first. None if the metric is undefined."""
    fold = ctx.split.check_fold
    y, classes = encode_target(ctx.y, ctx.task)
    y_train, y_test = y[fold.train], y[fold.test]
    probes = []
    for column in ctx.X.columns:
        values, categories = _encode(ctx.df[column])
        train, test = values[fold.train], values[fold.test]
        score: float | None
        if ctx.task == "regression":
            tree = DecisionTreeRegressor(max_depth=PROBE_DEPTH, random_state=SEED).fit(train, y_train)
            score = float(r2_score(y_test, tree.predict(test)))
        else:
            tree = DecisionTreeClassifier(max_depth=PROBE_DEPTH, random_state=SEED).fit(train, y_train)
            score = auc_score(tree, test, y_test, len(classes))
        if score is None:
            return None
        probes.append(Probe(column, score, _top_split(tree, categories)))
    return sorted(probes, key=lambda p: -p.score)  # stable: ties keep column order


def _encode(s: pd.Series) -> tuple[np.ndarray, list[str] | None]:
    """Return a one-column matrix, plus the category order for non-numeric data."""
    if is_numeric(s):
        # The tree works in float32 and rejects infinities; clipping keeps order.
        limit = float(np.finfo(np.float32).max)
        return s.to_numpy(dtype=float, na_value=np.nan).clip(-limit, limit).reshape(-1, 1), None
    cat = to_category(s).cat
    codes = cat.codes.to_numpy(dtype=float)
    codes[codes < 0] = np.nan
    return codes.reshape(-1, 1), list(cat.categories)


def _top_split(tree: Any, categories: list[str] | None) -> dict[str, Any] | None:
    """Describe the root split, or None if the tree never split."""
    if tree.tree_.node_count == 1:
        return None
    threshold = float(tree.tree_.threshold[0])
    if not np.isfinite(threshold):
        return {"kind": "null_versus_present"}
    if categories is None:
        return {"kind": "numeric", "threshold": threshold}
    return {"kind": "ordered_categories", "last_category_on_left": categories[int(np.floor(threshold))]}


@register
class DominantFeature(Check):
    name = "dominant_feature"

    def run(self, ctx: AuditContext) -> list[Finding] | Skipped:
        probes = single_feature_probe(ctx)
        if probes is None:
            return Skipped(self.name, "class_missing_from_fold", "A class is absent from the held-out rows, so AUC is undefined.")

        regression = ctx.task == "regression"
        threshold = R2_THRESHOLD if regression else AUC_THRESHOLD
        candidates = [p for p in probes if p.score >= threshold]
        if not candidates:
            return []

        short = "r2" if regression else "auc"
        metric = {"binary": "roc_auc", "multiclass": "macro_auc", "regression": "r2"}[ctx.task]
        label = {"binary": "AUC", "multiclass": "macro AUC", "regression": "R2"}[ctx.task]
        # The probe uses one fold, so compare it with the baseline on that fold.
        baseline = ctx.reference.values(metric)[0]
        ratios = {p.column: _ratio(p.score, baseline) for p in candidates}
        # Without a usable baseline every ratio is None and score order stands.
        candidates.sort(key=lambda p: -(ratios[p.column] or 0.0))

        second_highest = probes[1].score
        table = [{"column": p.column, "score": p.score} for p in probes]
        median = float(np.median([p.score for p in probes]))
        fold = ctx.split.check_fold

        return [
            Finding(
                id=f"{self.name}::{p.column}",
                check=self.name,
                severity_hint="high",
                column=p.column,
                title=f"Column alone scores {label} {p.score:.3f}. Is it available before prediction time?",
                statistic={"name": f"single_feature_{short}", "value": p.score},
                evidence={
                    f"single_feature_{short}": p.score,
                    f"baseline_{short}": baseline,
                    f"{short}_ratio_to_baseline": ratios[p.column],
                    # Positive only for the highest column; zero for the second.
                    "gap_to_second_highest": p.score - second_highest,
                    "rank": rank,
                    "median_column_score": median,
                    "top_split": p.top_split,
                    "all_columns": table,
                },
                proposed_fix=Fix("drop_column", "column", {"column": p.column}),
                provenance=make_provenance(
                    "checks.dominant_feature.single_feature_probe",
                    ctx,
                    rows_train=len(fold.train),
                    rows_test=len(fold.test),
                    candidate_threshold=threshold,
                    baseline_metric=metric,
                ),
                reading=_reading(label, p, baseline, ratios[p.column], probes),
            )
            for rank, p in enumerate(candidates, start=1)
        ]


def _ratio(score: float, baseline: float | None) -> float | None:
    """Score over baseline, or None when the baseline is undefined or not positive."""
    return score / baseline if baseline is not None and baseline > 0 else None


def _reading(label: str, probe: Probe, baseline: float | None, ratio: float | None, probes: list[Probe]) -> str:
    """State the measurements, then ask the question that statistics cannot answer."""
    text = f"Used alone, this column scores {label} {probe.score:.3f} on held-out rows."
    if ratio is not None:
        text += f" The model using every column scores {baseline:.3f} on the same rows, a ratio of {ratio:.3f}."
    if probe is probes[0]:
        text += f" The second-highest column scores {probes[1].score:.3f}, a gap of {probe.score - probes[1].score:.3f}."
    else:
        text += f" The highest column scores {probes[0].score:.3f}."
    return text + " Is this column's value available before prediction time?"

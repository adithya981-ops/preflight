"""The whole pipeline: ranking, receipt and determinism."""

import hashlib
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from helpers import clean
from injectors import inject_constant, inject_id_column, inject_leak

from preflight.audit import run_audit
from preflight.checks.base import Finding, Fix
from preflight.ranking import TOP_N, rank_findings


def csv(df) -> bytes:
    return df.to_csv(index=False).encode()


def corrupted(task="binary") -> tuple[bytes, str]:
    rng = np.random.default_rng(3)
    df, truth = inject_leak(clean(task), rng)
    df = inject_id_column(df, rng, "sequential")[0]
    df = inject_constant(df, rng)[0]
    return csv(pd.concat([df, df.head(5)], ignore_index=True)), truth["column"]


def without_timings(value):
    if isinstance(value, dict):
        return {k: without_timings(v) for k, v in value.items() if k != "seconds"}
    return [without_timings(v) for v in value] if isinstance(value, list) else value


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_two_runs_give_identical_fold_deltas(task):
    raw, _ = corrupted(task)
    first, second = (run_audit(raw, "y").to_dict() for _ in range(2))

    def fold_deltas(report):
        return {f["id"]: f["measurement"]["fold_deltas"] for g in ("ranked", "negligible", "noise") for f in report[g]}

    assert len(fold_deltas(first)) >= 4
    assert any(d != 0 for deltas in fold_deltas(first).values() for d in deltas)
    assert fold_deltas(first) == fold_deltas(second)  # exact, not approximate
    assert json.dumps(without_timings(first), allow_nan=False) == json.dumps(without_timings(second), allow_nan=False)


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_injected_leak_ranks_first(task):
    raw, column = corrupted(task)
    report = run_audit(raw, "y")
    top = report.ranking.top[0]
    assert top.column == column
    assert top.measurement["delta"] < 0
    assert "leak" not in top.measurement["reading"].lower()


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_clean_data_ranks_nothing(task):
    assert run_audit(csv(clean(task)), "y").ranking.ranked == []


def test_constant_column_costs_nothing():
    df, truth = inject_constant(clean(), np.random.default_rng(0))
    ranking = run_audit(csv(df), "y").ranking
    (finding,) = ranking.noise
    assert ranking.ranked == [] and finding.column == truth["column"]
    assert finding.measurement["delta"] == 0


def test_receipt():
    raw, _ = corrupted()
    report = run_audit(raw, "y")
    r = report.receipt
    n = sum(len(g) for g in (report.ranking.ranked, report.ranking.negligible, report.ranking.noise))
    assert r["sha256"] == hashlib.sha256(raw).hexdigest()
    assert (r["rows_uploaded"], r["rows_used"], r["columns"]) == (605, 605, 10)
    assert (r["seed"], r["split_mode"], r["folds"]) == (42, "kfold_5", 5)
    assert r["model_fits"] == {"reference": 5, "variants": 5 * n, "total": 5 * (n + 1)}
    assert {"python", "lightgbm", "joblib"} <= set(r["library_versions"])
    assert r["seconds"] > 0


def test_ranking_orders_by_absolute_delta_and_keeps_everything():
    base = Finding("x", "c", "low", None, "t", {}, {}, Fix("k", "column", {}), {"function": "f"})
    specs = [("measured", 0.1), ("measured", -0.3), ("noise", 0.9), ("measured", 0.2), ("skipped", None), ("negligible", 0.004)]
    specs += [("measured", 0.01 * i) for i in range(1, 5)]
    findings = [
        replace(base, id=f"f{i}", measurement={"status": s} | ({} if d is None else {"delta": d}))
        for i, (s, d) in enumerate(specs)
    ]
    ranking = rank_findings([*findings, base])
    assert [f.id for f in ranking.ranked[:3]] == ["f1", "f3", "f0"]
    assert len(ranking.top) == TOP_N and len(ranking.ranked) == 7
    assert [f.id for f in ranking.noise] == ["f2"]
    assert [f.id for f in ranking.unmeasured] == ["f4", "x"]
    assert [f.id for f in ranking.negligible] == ["f5"]

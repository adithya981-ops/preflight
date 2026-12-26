import numpy as np
import pandas as pd
import pytest
from helpers import clean, context, found, skip_of
from injectors import inject_leak

from preflight.checks.dominant_feature import _ratio

CHECK = "dominant_feature"


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize(
    "task, categorical", [("binary", False), ("binary", True), ("multiclass", False), ("multiclass", True), ("regression", False)]
)
def test_injected_leak_is_the_only_finding(task, categorical, seed):
    df, truth = inject_leak(clean(task, seed=seed), np.random.default_rng(seed), categorical)
    (finding,) = found(df, CHECK)
    assert finding.column == truth["column"]
    assert finding.proposed_fix.args == {"column": truth["column"]}
    assert finding.evidence["rank"] == 1
    assert finding.statistic["value"] >= (0.70 if task == "regression" else 0.80)
    assert {r["column"] for r in finding.evidence["all_columns"]} == set(df.columns) - {"y"}


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_clean_data_has_no_finding(task):
    assert found(clean(task), CHECK) == []


def test_a_strong_legitimate_predictor_is_also_a_candidate():
    df = clean()
    signal = df["a"] * 2 + df["b"]
    (finding,) = found(df.assign(y=(signal > signal.median()).astype(int)), CHECK)
    assert finding.column == "a" and 0.80 <= finding.statistic["value"] < 0.95
    assert finding.title.endswith("Is it available before prediction time?")


def test_top_split_reports_the_leak_boundary():
    df = clean()
    (finding,) = found(df.assign(z=df["y"] * 10), CHECK)
    assert finding.evidence["top_split"] == {"kind": "numeric", "threshold": 5.0}
    (finding,) = found(df.assign(z=df["y"].map({0: "early", 1: "late"})), CHECK)
    assert finding.evidence["top_split"] == {"kind": "ordered_categories", "last_category_on_left": "early"}


def test_leak_through_missingness_and_infinities():
    df = clean()
    (finding,) = found(df.assign(z=np.where(df["y"] == 1, np.nan, 1.0)), CHECK)
    assert finding.evidence["top_split"] == {"kind": "null_versus_present"}
    (finding,) = found(df.assign(z=np.where(df["y"] == 1, np.inf, -np.inf)), CHECK)
    assert finding.column == "z"


def test_skips_when_auc_is_undefined():
    df = clean("multiclass")
    df.loc[df.index[-2:], "y"] = 9  # two members cannot reach all five held-out folds
    ctx = context(df)
    assert 9 not in set(ctx.y.iloc[ctx.split.check_fold.test])
    assert skip_of(df, CHECK).reason == "class_missing_from_fold"


@pytest.mark.parametrize("task, short, metric", [("binary", "auc", "roc_auc"), ("multiclass", "auc", "macro_auc"), ("regression", "r2", "r2")])
def test_ratio_and_gap_match_independent_calculation(task, short, metric):
    df, truth = inject_leak(clean(task), np.random.default_rng(0))
    (finding,) = found(df, CHECK)
    e = finding.evidence
    baseline = context(df).reference.values(metric)[0]
    scores = sorted((r["score"] for r in e["all_columns"]), reverse=True)
    assert e[f"baseline_{short}"] == baseline
    assert e[f"{short}_ratio_to_baseline"] == finding.statistic["value"] / baseline
    assert e["gap_to_second_highest"] == scores[0] - scores[1] > 0


def two_dominant():
    df = clean()
    rng = np.random.default_rng(4)
    weaker = np.where(rng.random(len(df)) < 0.03, 1 - df["y"], df["y"])
    return df.assign(weaker=weaker, stronger=df["y"])


def test_candidates_are_ordered_by_ratio():
    first, second = found(two_dominant(), CHECK)
    assert (first.column, second.column) == ("stronger", "weaker")
    assert first.evidence["auc_ratio_to_baseline"] > second.evidence["auc_ratio_to_baseline"]
    assert (first.evidence["rank"], second.evidence["rank"]) == (1, 2)
    assert first.evidence["gap_to_second_highest"] > 0 == second.evidence["gap_to_second_highest"]


@pytest.mark.parametrize("baseline, expected", [(0.5, 1.8), (None, None), (0.0, None), (-0.2, None)])
def test_ratio_is_none_without_a_positive_baseline(baseline, expected):
    assert _ratio(0.9, baseline) == expected


def test_wording_states_measurements_and_asks_without_asserting_a_leak():
    for finding in found(two_dominant(), CHECK):
        e = finding.evidence
        assert f"{e['single_feature_auc']:.3f}" in finding.title
        for key in ("single_feature_auc", "baseline_auc", "auc_ratio_to_baseline"):
            assert f"{e[key]:.3f}" in finding.reading
        for text in (finding.title, finding.reading):
            assert text.endswith("available before prediction time?")
            assert "leak" not in text.lower()

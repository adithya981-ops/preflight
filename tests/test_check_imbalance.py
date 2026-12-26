import numpy as np
import pytest
from helpers import clean, found, skip_of
from injectors import inject_imbalance

CHECK = "class_imbalance"


@pytest.mark.parametrize("seed", range(3))
def test_injected_imbalance_is_measured_exactly(seed):
    df, truth = inject_imbalance(clean(n=1200, seed=seed), np.random.default_rng(seed))
    (finding,) = found(df, CHECK)
    e = finding.evidence
    assert finding.statistic["value"] == truth["ratio"]
    assert "low_imbalance_ratio" in e["triggers"]
    assert [(c["label"], c["count"]) for c in e["classes"]] == [("0", truth["majority"]), ("1", truth["minority"])]
    assert e["majority_only_accuracy"] == truth["majority"] / len(df)
    assert set(e["baseline_per_class_recall"]) == {"0", "1"}
    assert finding.proposed_fix.args == {"class_weight": "balanced"}
    assert finding.proposed_fix.metric == "macro_f1"


def test_injected_imbalance_in_multiclass_keeps_every_class():
    df, truth = inject_imbalance(clean("multiclass"), np.random.default_rng(0))
    (finding,) = found(df, CHECK)
    assert len(finding.evidence["classes"]) == 3
    assert finding.statistic["value"] == truth["ratio"] < 0.2


@pytest.mark.parametrize("task", ["binary", "multiclass"])
def test_balanced_learnable_data_has_no_finding(task):
    assert found(clean(task), CHECK) == []


def test_baseline_no_better_than_majority_triggers_without_a_low_ratio():
    df = clean()
    df["y"] = (np.random.default_rng(5).random(len(df)) < 0.35).astype(int)  # unrelated to the features
    (finding,) = found(df, CHECK)
    assert finding.evidence["imbalance_ratio"] > 0.2
    assert finding.evidence["triggers"] == ["baseline_no_better_than_majority"]


def test_regression_is_skipped_with_a_reason():
    assert skip_of(clean("regression"), CHECK).reason == "task_not_applicable"

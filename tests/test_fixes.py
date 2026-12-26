"""Fix implementations, and the guard that keeps each inside its scope."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from preflight import impact
from preflight.checks.base import Fix
from preflight.fixes import FIXES, InvalidFix, apply_fix
from preflight.impact import NothingLeftToTrain, ScopeViolation, apply_within_scope
from preflight.modeling import FoldData

DEDUPE = Fix("dedupe", "row_removal", {"key": "all_columns", "keep": "first"})
DECONTAMINATE = Fix("drop_contaminated_training_rows", "row_removal", {"key": "features"})
DROP = Fix("drop_column", "column", {"column": "a"})
WEIGHT = Fix("class_weight", "model_param", {"class_weight": "balanced"})


def fold() -> FoldData:
    train = pd.DataFrame({"a": [1, 1, 2, 3, 1], "b": [5.0, 5.0, None, 7.0, 5.0]}, index=[10, 11, 12, 13, 14])
    test = pd.DataFrame({"a": [2, 9, 9], "b": [None, 1.0, 1.0]}, index=[20, 21, 22])
    return FoldData(train, np.array([0, 0, 1, 1, 1]), test)


def test_dedupe_removes_repeats_from_training_only():
    after = apply_within_scope(fold(), DEDUPE)
    assert list(after.X_train.index) == [10, 12, 13, 14]  # 14 has another target, so it is no duplicate
    assert after.y_train.tolist() == [0, 1, 1, 1]
    assert after.X_test.equals(fold().X_test)  # held-out rows 21 and 22 are duplicates, and stay


def test_decontamination_removes_exactly_the_matching_training_rows():
    after = apply_within_scope(fold(), DECONTAMINATE)
    assert list(after.X_train.index) == [10, 11, 13, 14]  # 12 matches held-out row 20, null included
    assert after.X_test.equals(fold().X_test)


def test_drop_column_applies_to_both_parts():
    after = apply_within_scope(fold(), DROP)
    assert list(after.X_train.columns) == list(after.X_test.columns) == ["b"]
    assert len(after.X_train) == 5 and len(after.X_test) == 3


def test_class_weight_changes_only_the_model():
    after = apply_within_scope(fold(), WEIGHT)
    assert after.X_train.equals(fold().X_train) and after.X_test.equals(fold().X_test)
    assert after.model_overrides == {"class_weight": "balanced"}


def test_declared_scope_must_be_valid_and_match_the_kind():
    with pytest.raises(ValueError, match="unknown fix scope"):
        Fix("dedupe", "everything", {})
    with pytest.raises(InvalidFix, match="has scope"):
        apply_fix(fold(), Fix("dedupe", "column", {}))
    with pytest.raises(InvalidFix, match="unknown fix kind"):
        apply_fix(fold(), Fix("nope", "column", {}))
    assert {scope for scope, _ in FIXES.values()} == {"row_removal", "column", "model_param"}


def _mutate_test(d):
    d.X_test.iloc[0, 0] = 99
    return d


def _mutate_train(d):
    d.X_train.iloc[0, 0] = 99
    return d


@pytest.mark.parametrize(
    "fix, rogue",
    [
        (DEDUPE, lambda d: replace(d, X_test=d.X_test.iloc[:2])),
        (DEDUPE, lambda d: replace(d, X_test=d.X_test.iloc[::-1])),
        (DEDUPE, _mutate_test),
        (DEDUPE, _mutate_train),
        (DEDUPE, lambda d: replace(d, y_train=1 - d.y_train)),
        (DEDUPE, lambda d: replace(d, X_train=d.X_train[["a"]], X_test=d.X_test[["a"]])),
        (DEDUPE, lambda d: replace(d, model_overrides={"n_estimators": 1})),
        (DROP, lambda d: replace(d, X_test=d.X_test.iloc[:2])),
        (DROP, lambda d: replace(d, X_train=d.X_train[["b"]])),
        (DROP, lambda d: replace(d, X_train=d.X_train.iloc[:4], y_train=d.y_train[:4])),
        (WEIGHT, lambda d: replace(d, X_train=d.X_train.iloc[:4], y_train=d.y_train[:4])),
        (WEIGHT, _mutate_test),
    ],
)
def test_guard_rejects_any_change_outside_the_scope(monkeypatch, fix, rogue):
    monkeypatch.setattr(impact, "apply_fix", lambda data, _: rogue(data))
    before = fold()
    with pytest.raises(ScopeViolation):
        apply_within_scope(before, fix)
    assert before.X_test.equals(fold().X_test) and before.X_train.equals(fold().X_train)


def test_fix_that_leaves_nothing_to_learn_is_refused():
    data = fold()
    with pytest.raises(NothingLeftToTrain):
        apply_within_scope(replace(data, X_test=data.X_train), DECONTAMINATE)

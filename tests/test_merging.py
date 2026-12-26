"""Merging findings that describe the same rows."""

import json

import numpy as np
import pandas as pd
import pytest
from helpers import clean, context
from injectors import inject_contamination, inject_duplicates, inject_leak

from preflight.audit import run_audit
from preflight.checks.base import Fix
from preflight.fixes import InvalidFix
from preflight.impact import apply_within_scope
from preflight.merging import merge_same_rows
from preflight.modeling import FoldData
from preflight.registry import run_checks

BOTH = {"duplicate_rows", "train_test_contamination"}


def merged(df):
    return merge_same_rows(run_checks(context(df)).findings)


@pytest.mark.parametrize("inject", ["duplicates", "contamination"])
def test_same_rows_become_one_finding_naming_both_causes(inject):
    df, rng = clean(), np.random.default_rng(0)
    if inject == "duplicates":
        df, _ = inject_duplicates(df, rng)
    else:
        df, _ = inject_contamination(df, rng, context(df).split.folds)
    (finding,) = merged(df)
    assert set(finding.causes) == BOTH == set(finding.evidence)
    assert "exact copies" in finding.title and "training data" in finding.title
    assert finding.severity_hint == "high"
    assert len(finding.provenance["sources"]) == 2


def test_different_rows_stay_separate():
    df = clean()
    folds = context(df).split.folds
    features = [c for c in df.columns if c != "y"]
    # An exact copy inside one fold: a duplicate, but never contamination.
    # Same target, so that the stratified split does not move.
    first = folds[0].test[0]
    twin = next(i for i in folds[0].test[1:] if df.loc[i, "y"] == df.loc[first, "y"])
    df.loc[twin] = df.loc[first]
    # The same features in two folds with another target: only contamination.
    a, b = folds[1].test[0], next(i for i in folds[2].test if df.loc[i, "y"] != df.loc[folds[1].test[0], "y"])
    df.loc[b, features] = df.loc[a, features].to_numpy()
    findings = merged(df)
    assert {f.check for f in findings} == BOTH and all(f.causes == () for f in findings)


def test_column_findings_are_never_merged():
    df, _ = inject_leak(clean(), np.random.default_rng(0))
    findings = run_checks(context(df.assign(k=1))).findings
    assert merge_same_rows(findings) == findings and len(findings) == 2


def test_combined_fix_applies_both_removals_to_training_only():
    train = pd.DataFrame({"a": [1, 1, 2, 3]}, index=[10, 11, 12, 13])
    test = pd.DataFrame({"a": [2, 9, 9]}, index=[20, 21, 22])
    fixes = [Fix("dedupe", "row_removal", {}), Fix("drop_contaminated_training_rows", "row_removal", {})]
    data = FoldData(train, np.array([0, 0, 1, 1]), test)
    after = apply_within_scope(data, Fix("combined", "row_removal", {"fixes": fixes}))
    assert list(after.X_train.index) == [10, 13] and after.X_test.equals(test)
    with pytest.raises(InvalidFix):
        apply_within_scope(data, Fix("combined", "row_removal", {"fixes": [Fix("drop_column", "column", {"column": "a"})]}))


def test_merged_finding_reaches_the_json_report():
    df, _ = inject_duplicates(clean(), np.random.default_rng(0))
    report = run_audit(df.to_csv(index=False).encode(), "y").to_dict()
    json.dumps(report, allow_nan=False)
    (finding,) = report["ranked"] + report["negligible"] + report["noise"]
    assert set(finding["causes"]) == BOTH and "affected_rows" not in finding
    assert {f["kind"] for f in finding["proposed_fix"]["args"]["fixes"]} == {"dedupe", "drop_contaminated_training_rows"}

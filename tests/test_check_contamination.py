import numpy as np
import pytest
from helpers import clean, context, found
from injectors import inject_contamination

from preflight import splitting

CHECK = "train_test_contamination"


def copy_features(df, source, destination):
    features = [c for c in df.columns if c != "y"]
    df.loc[destination, features] = df.loc[source, features].to_numpy()


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
@pytest.mark.parametrize("seed", range(3))
def test_injected_overlap_is_counted_exactly_in_every_fold(task, seed):
    df = clean(task, seed=seed)
    corrupted, truth = inject_contamination(df, np.random.default_rng(seed), context(df).split.folds)
    (finding,) = found(corrupted, CHECK)
    e = finding.evidence
    assert e["contaminated_test_rows"] == len(truth["test_rows"])
    assert e["contaminated_rows_by_fold"] == [2 * truth["per_fold"]] * 5
    assert finding.statistic["value"] == len(truth["test_rows"]) / len(df)
    assert e["example_rows"] == truth["test_rows"][:3]
    assert (finding.proposed_fix.scope, finding.proposed_fix.args) == ("row_removal", {"key": "features"})


def test_single_split(monkeypatch):
    monkeypatch.setattr(splitting, "KFOLD_MAX_ROWS", 500)
    df = clean()
    corrupted, truth = inject_contamination(df, np.random.default_rng(0), context(df).split.folds)
    (finding,) = found(corrupted, CHECK)
    assert finding.evidence["contaminated_rows_by_fold"] == [len(truth["test_rows"])]
    assert finding.evidence["held_out_rows"] == 150


def test_clean_data_has_no_finding():
    assert found(clean(), CHECK) == []


def test_overlap_outside_the_first_fold_is_found():
    df = clean()
    folds = context(df).split.folds
    source, destination = int(folds[2].test[0]), int(folds[3].test[0])
    copy_features(df, source, destination)
    (finding,) = found(df, CHECK)
    assert finding.evidence["contaminated_rows_by_fold"] == [0, 0, 1, 1, 0]
    assert finding.evidence["example_rows"] == sorted([source, destination])


def test_copies_that_are_always_held_out_together_are_not_contamination():
    df = clean()
    rows = context(df).split.folds[1].test
    copy_features(df, rows[0], rows[1])
    assert found(df, CHECK) == []


def test_example_rows_are_uploaded_file_positions():
    df = clean().astype({"y": object})
    df.loc[0, "y"] = None  # dropped, so positions and file rows now differ
    ctx = context(df)
    source, destination = ctx.df.index[ctx.split.folds[0].test[5]], ctx.df.index[ctx.split.folds[1].test[5]]
    copy_features(df, source, destination)
    (finding,) = found(df, CHECK)
    assert finding.evidence["example_rows"] == sorted([source, destination])

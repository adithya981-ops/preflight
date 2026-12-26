import numpy as np
import pytest
from helpers import clean, context, found
from injectors import inject_contamination

CHECK = "train_test_contamination"


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
@pytest.mark.parametrize("seed", range(3))
def test_injected_overlap_is_counted_exactly(task, seed):
    df = clean(task, seed=seed)
    fold = context(df).split.check_fold
    corrupted, truth = inject_contamination(df, np.random.default_rng(seed), fold.train, fold.test)
    (finding,) = found(corrupted, CHECK)
    assert finding.evidence["contaminated_test_rows"] == len(truth["test_rows"])
    assert finding.statistic["value"] == len(truth["test_rows"]) / len(fold.test)
    assert finding.evidence["example_rows"] == truth["test_rows"][:3]
    assert (finding.proposed_fix.scope, finding.proposed_fix.args) == ("row_removal", {"key": "features"})


def test_clean_data_has_no_finding():
    assert found(clean(), CHECK) == []


def test_duplicates_within_training_alone_are_not_contamination():
    df = clean()
    train = context(df).split.check_fold.train
    df.loc[train[0], ["a", "b", "c"]] = df.loc[train[1], ["a", "b", "c"]].to_numpy()
    assert found(df, CHECK) == []


def test_example_rows_are_uploaded_file_positions():
    df = clean().astype({"y": object})
    df.loc[0, "y"] = None  # dropped, so positions and file rows now differ
    ctx = context(df)
    source, destination = ctx.df.index[ctx.split.check_fold.test[5]], ctx.df.index[ctx.split.check_fold.train[5]]
    df.loc[destination, ["a", "b", "c"]] = df.loc[source, ["a", "b", "c"]].to_numpy()
    (finding,) = found(df, CHECK)
    assert finding.evidence["example_rows"] == [source]

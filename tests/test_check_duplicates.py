import numpy as np
import pytest
from helpers import clean, found
from injectors import inject_duplicates

CHECK = "duplicate_rows"


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
@pytest.mark.parametrize("seed", range(3))
def test_injected_duplicates_are_counted_exactly(task, seed):
    df, truth = inject_duplicates(clean(task, seed=seed), np.random.default_rng(seed))
    (finding,) = found(df, CHECK)
    assert finding.evidence["duplicate_count"] == truth["count"]
    assert finding.statistic["value"] == truth["count"] / len(df)
    assert finding.evidence["largest_group_size"] == truth["largest_group"]
    assert finding.evidence["conflicting_target_rows"] == 0


def test_clean_data_has_no_finding():
    assert found(clean(), CHECK) == []


def test_rows_with_nulls_can_be_duplicates():
    df = clean()
    df.loc[0, ["a", "c"]] = None
    df.loc[1] = df.loc[0]
    (finding,) = found(df, CHECK)
    assert finding.evidence["duplicate_count"] == 1


def test_conflicting_targets_are_evidence_not_a_finding():
    df = clean()
    conflict = df.copy()
    conflict.loc[1] = conflict.loc[0]
    conflict.loc[1, "y"] = 1 - conflict.loc[0, "y"]
    assert found(conflict, CHECK) == []
    conflict.loc[2] = conflict.loc[3]
    (finding,) = found(conflict, CHECK)
    assert finding.evidence["duplicate_count"] == 1
    assert finding.evidence["conflicting_target_rows"] == 2

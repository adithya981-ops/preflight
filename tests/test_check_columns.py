import numpy as np
import pytest
from helpers import clean, found
from injectors import inject_constant, inject_id_column

IDENTIFIER, CONSTANT = "identifier_column", "constant_column"
TASKS = ["binary", "multiclass", "regression"]


@pytest.mark.parametrize("kind", ["sequential", "uuid"])
@pytest.mark.parametrize("task", TASKS)
def test_injected_identifier_is_the_only_finding(task, kind):
    df, truth = inject_id_column(clean(task), np.random.default_rng(1), kind)
    (finding,) = found(df, IDENTIFIER)
    assert finding.column == truth["column"]
    assert finding.statistic["value"] == 1.0
    assert finding.evidence["sample_values"] == df[truth["column"]].head(3).tolist()


def test_identifier_ratio_boundary():
    df = clean()  # 600 rows, so 0.99 is 594 distinct values
    ids = np.arange(600)
    assert len(found(df.assign(k=np.minimum(ids, 593)), IDENTIFIER)) == 1
    assert found(df.assign(k=np.minimum(ids, 592)), IDENTIFIER) == []


def test_decimal_measurements_are_not_identifiers():
    df = clean()
    assert df["a"].nunique() == len(df)
    assert found(df, IDENTIFIER) == []


@pytest.mark.parametrize("exceptions", [0, 3])  # 3 of 600 is a share of exactly 0.995
@pytest.mark.parametrize("task", TASKS)
def test_injected_constant_is_the_only_finding(task, exceptions):
    df, truth = inject_constant(clean(task), np.random.default_rng(2), exceptions)
    (finding,) = found(df, CONSTANT)
    assert finding.column == truth["column"]
    assert finding.evidence["top_value"] == truth["value"]
    assert finding.statistic["value"] == pytest.approx(truth["share"])
    assert (finding.title == "Column has only one value") == (exceptions == 0)


def test_column_below_the_share_threshold_is_not_constant():
    df, _ = inject_constant(clean(), np.random.default_rng(3), exceptions=4)
    assert found(df, CONSTANT) == []


def test_nulls_count_as_a_value():
    df = clean()
    assert found(df.assign(k=np.where(np.arange(600) % 2, "yes", None)), CONSTANT) == []
    (finding,) = found(df.assign(k=None), CONSTANT)
    assert finding.evidence["top_value"] is None and finding.evidence["top_value_share"] == 1.0

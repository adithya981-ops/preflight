"""Phase 1: result types, loading, profiling, splitting and the baseline."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from preflight import splitting
from preflight.checks.base import Finding, Fix, Skipped
from preflight.context import build_context
from preflight.errors import DatasetRejected
from preflight.io_load import load_csv_bytes
from preflight.modeling import evaluate, preprocess
from preflight.profile import infer_task, profile_frame
from preflight.splitting import KFOLD_MAX_ROWS, make_split


def frame(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.choice(["x", "y", "z"], n)})


def context(df: pd.DataFrame, target: str = "y", task=None):
    return build_context(load_csv_bytes(df.to_csv(index=False).encode()), target, task)


def run(ctx):
    return evaluate(ctx.X, ctx.y, ctx.task, ctx.split)


def rejected(reason: str):
    return pytest.raises(DatasetRejected, check=lambda e: e.reason == reason)


# --- result types ---


def test_finding_serialises_and_requires_provenance():
    args = dict(
        id="k::c", check="k", severity_hint="high", column="c", title="t", statistic={}, evidence={},
        proposed_fix=Fix("drop_column", "column", {"column": "c"}),
    )
    d = Finding(**args, provenance={"function": "f"}).to_dict()
    assert d["proposed_fix"] == {"kind": "drop_column", "scope": "column", "args": {"column": "c"}, "metric": None}
    assert d["measurement"] is None
    with pytest.raises(ValueError):
        Finding(**args, provenance={})
    assert Skipped("k", "too_few_rows", "d").to_dict()["reason"] == "too_few_rows"


# --- loading ---


@pytest.mark.parametrize("sep", [",", ";", "\t", "|"])
def test_delimiters(sep):
    raw = frame().to_csv(index=False, sep=sep).encode()
    loaded = load_csv_bytes(raw)
    assert loaded.delimiter == sep
    assert loaded.df.shape == (300, 3)
    assert loaded.sha256 == hashlib.sha256(raw).hexdigest()


def test_encodings():
    assert list(load_csv_bytes("\ufeffa,b\n1,2\n".encode()).df.columns) == ["a", "b"]
    loaded = load_csv_bytes("a,b\ncaf\u00e9,2\n".encode("latin-1"))
    assert loaded.encoding == "latin-1" and loaded.df["a"][0] == "caf\u00e9"
    assert any("latin-1" in n for n in loaded.notes)


def test_unsniffable_delimiter_is_disclosed():
    loaded = load_csv_bytes(b"only\n1\n2\n")
    assert loaded.delimiter == "," and any("defaulted to comma" in n for n in loaded.notes)


def test_bad_files_are_rejected():
    with rejected("empty_file"):
        load_csv_bytes(b"  \n")
    with rejected("not_csv"):
        load_csv_bytes(b"PK\x03\x04\x00\x00")


# --- profiling and task inference ---


def test_profile_values():
    p = profile_frame(pd.DataFrame({"n": [1.0, 2.0, 3.0, None], "s": ["b", "a", "a", None]}))
    assert (p["n"].mean, p["n"].min, p["n"].max, p["n"].null_count, p["n"].null_rate) == (2.0, 1.0, 3.0, 1, 0.25)
    assert p["n"].top_values is None
    assert p["s"].top_values == [("a", 2), ("b", 1)] and p["s"].mean is None


@pytest.mark.parametrize(
    "values, expected",
    [
        ([0, 1], "binary"),
        ([0.5, 1.5], "binary"),
        (["n", "y"], "binary"),
        ([True, False], "binary"),
        ([1, 2, 3], "multiclass"),
        ([1.0, 2.0, 3.0], "multiclass"),
        ([1.5, 2.0, 3.0], "regression"),
        (list(range(20)), "multiclass"),
        (list(range(21)), "regression"),
        ([f"t{i}" for i in range(30)], "multiclass"),
    ],
)
def test_task_inference(values, expected):
    assert infer_task(pd.Series(values * 3)).task == expected


def test_task_override():
    inference = infer_task(pd.Series([1, 2, 3] * 20), "regression")
    assert inference.task == "regression" and inference.overridden
    with rejected("task_mismatch"):
        infer_task(pd.Series(["a", "b", "c"]), "regression")


# --- splitting ---


@pytest.mark.parametrize("task", ["binary", "regression"])
def test_folds_partition_rows_and_repeat(task):
    y = pd.Series(np.arange(500) % 10 == 0 if task == "binary" else np.arange(500) * 1.0)
    first, second = make_split(y, task), make_split(y, task)
    assert first.mode == "kfold_5" and len(first.folds) == 5
    assert sorted(np.concatenate([f.test for f in first.folds])) == list(range(500))
    for f, g in zip(first.folds, second.folds):
        assert not set(f.train) & set(f.test)
        assert np.array_equal(f.test, g.test) and np.array_equal(f.train, g.train)
        if task == "binary":
            assert y.iloc[f.test].sum() == 10
    assert first.check_fold is first.folds[0]


def test_mode_changes_above_the_row_limit():
    assert make_split(pd.Series(np.arange(KFOLD_MAX_ROWS) % 2), "binary").mode == "kfold_5"
    large = make_split(pd.Series(np.arange(KFOLD_MAX_ROWS + 4) % 2), "binary")
    assert large.mode == "single_split" and len(large.folds) == 1
    assert len(large.check_fold.test) == (KFOLD_MAX_ROWS + 4) // 4


def test_only_splitting_py_splits():
    root = Path(__file__).parent.parent
    pattern = re.compile(r"train_test_split|KFold|ShuffleSplit")
    sources = [*(root / "preflight").rglob("*.py"), root / "run_baseline.py"]
    assert [p.name for p in sources if pattern.search(p.read_text(encoding="utf-8"))] == ["splitting.py"]


# --- context ---


def test_context_rejections():
    df = frame().assign(y=np.arange(300) % 2)
    with rejected("target_missing"):
        context(df, "nope")
    with rejected("too_few_rows"):
        context(df.head(49))
    with rejected("too_few_columns"):
        context(df[["a", "y"]])
    with rejected("target_constant"):
        context(df.assign(y=1))
    with rejected("target_mostly_null"):
        context(df.assign(y=df["y"].where(df.index < 100)))
    with rejected("too_few_classes"):
        context(df.assign(y=[f"id{i}" for i in range(300)]))


def test_unusable_rows_are_dropped_and_recorded():
    y = pd.Series(["p", "q", "r"] * 100, dtype=object)
    y[0], y[1] = None, "singleton"
    ctx = context(frame().assign(y=y))
    assert len(ctx.df) == ctx.split.n_rows == 298 and ctx.rows_uploaded == 300
    assert ctx.df.index[0] == 2  # source row numbers survive the drop
    assert len(ctx.notes) == 2


def test_multiclass_becomes_binary_when_rare_classes_go():
    ctx = context(frame().assign(y=["rare"] + ["p", "q"] * 149 + ["p"]))
    assert ctx.task == "binary"
    assert run(ctx).metric == "roc_auc"


# --- modelling ---


def test_preprocess_keeps_nulls_and_handles_awkward_columns():
    X = pd.DataFrame({'bad{"name"}': [1.0, None], "mixed": [1, "a"], "s": ["u", None], "flag": [True, False]})
    out = preprocess(X)
    assert list(out.columns) == list(X.columns)
    assert out.iloc[:, 0].isna().tolist() == [False, True] and out["s"].isna().tolist() == [False, True]
    assert all(str(out[c].dtype) == "category" for c in ["mixed", "s", "flag"])
    # LightGBM itself rejects the first name, so training must still work.
    awkward = frame().rename(columns={"a": 'bad{"name"}'})
    assert run(context(awkward.assign(y=np.arange(300) % 2))).score is not None


def test_signal_scores_high_and_noise_scores_near_chance():
    df = frame(1000)
    signal = run(context(df.assign(y=(df["a"] + df["b"] > 0).astype(int))))
    noise = run(context(df.assign(y=np.random.default_rng(1).integers(0, 2, 1000))))
    assert signal.score > 0.95
    assert 0.4 < noise.score < 0.6


def test_multiclass_and_regression_scores():
    df = frame(1000)
    multi = run(context(df.assign(y=df["c"].map({"x": "one", "y": "two", "z": "three"}))))
    assert multi.metric == "macro_f1" and multi.score > 0.99 and multi.mean("macro_auc") > 0.99
    reg = run(context(df.assign(y=3 * df["a"] + df["b"])))
    assert reg.metric == "r2" and reg.score > 0.9


def test_evaluation_is_deterministic():
    df = frame(1000)
    df = df.assign(y=(df["a"] + np.random.default_rng(2).normal(size=1000) > 0).astype(int))
    assert run(context(df)).folds == run(context(df)).folds


def test_metric_is_undefined_not_invented_when_a_fold_lacks_a_class():
    ctx = context(frame().assign(y=[1] * 3 + [0] * 297))
    result = run(ctx)
    assert result.values("roc_auc").count(None) == 2
    assert result.score is not None
    assert any("absent from some held-out folds" in n for n in ctx.notes)


def test_single_split_mode_runs(monkeypatch):
    monkeypatch.setattr(splitting, "KFOLD_MAX_ROWS", 5000)
    df = frame(5004)
    result = run(context(df.assign(y=(df["a"] > 0).astype(int))))
    assert result.mode == "single_split" and len(result.folds) == 1 and result.score > 0.99


def test_evaluate_refuses_data_the_split_does_not_cover():
    ctx = context(frame().assign(y=np.arange(300) % 2))
    with pytest.raises(ValueError, match="split covers"):
        evaluate(ctx.X.head(10), ctx.y.head(10), ctx.task, ctx.split)

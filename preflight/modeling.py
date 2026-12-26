"""The one modelling path: preprocessing, model construction and scoring.

The reference and every variant go through `evaluate`, so a difference between
two scores comes from the data or the overrides passed in, never the pipeline.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)

from preflight.profile import Task, is_numeric
from preflight.splitting import SEED, Fold, Split

PRIMARY_METRIC: dict[Task, str] = {
    "binary": "roc_auc",
    "multiclass": "macro_f1",
    "regression": "r2",
}

MODEL_PARAMS: dict[str, Any] = {
    "n_estimators": 200,
    "random_state": SEED,
    "verbosity": -1,
    # LightGBM otherwise picks its histogram layout by timing, which can change
    # results between runs. These two make repeated runs identical.
    "deterministic": True,
    "force_row_wise": True,
}


@dataclass(frozen=True)
class FoldScore:
    """Scores on one held-out fold. None means the metric is undefined there."""

    metrics: dict[str, float | None]
    per_class_recall: dict[str, float | None] | None
    n_train: int
    n_test: int


@dataclass(frozen=True)
class Evaluation:
    """Scores for one dataset variant over the whole locked split."""

    task: Task
    mode: str
    metric: str
    folds: tuple[FoldScore, ...]
    seconds: float

    def values(self, metric: str) -> list[float | None]:
        """The per-fold values of a metric, in fold order."""
        return [f.metrics[metric] for f in self.folds]

    def mean(self, metric: str) -> float | None:
        """Mean over the folds where the metric is defined; None if none are."""
        defined = [v for v in self.values(metric) if v is not None]
        return float(np.mean(defined)) if defined else None

    @property
    def score(self) -> float | None:
        """The primary metric's mean."""
        return self.mean(self.metric)


def preprocess(X: pd.DataFrame) -> pd.DataFrame:
    """Prepare features for LightGBM. No imputation; nulls are passed through.

    Non-numeric columns become pandas categories. Columns are renamed by
    position because LightGBM rejects some characters in feature names.
    """
    columns: dict[str, pd.Series] = {}
    for i in range(X.shape[1]):
        s = X.iloc[:, i]
        if not is_numeric(s):
            # Going through str keeps mixed-type columns sortable; nulls stay null.
            s = s.astype(object).where(s.notna(), None).map(str, na_action="ignore").astype("category")
        columns[f"f{i}"] = s
    return pd.DataFrame(columns, index=X.index)


def encode_target(y: pd.Series, task: Task) -> tuple[np.ndarray, list[str]]:
    """Return the target as an array, plus class labels (empty for regression)."""
    if task == "regression":
        return y.to_numpy(dtype=float), []
    codes, classes = pd.factorize(y, sort=True)
    return codes, [str(c) for c in classes]


def make_model(task: Task, overrides: dict[str, Any] | None = None) -> LGBMClassifier | LGBMRegressor:
    """Construct the baseline model. `overrides` is how a fix alters it."""
    params = {**MODEL_PARAMS, **(overrides or {})}
    return LGBMRegressor(**params) if task == "regression" else LGBMClassifier(**params)


def evaluate(
    X: pd.DataFrame,
    y: pd.Series,
    task: Task,
    split: Split,
    model_overrides: dict[str, Any] | None = None,
) -> Evaluation:
    """Train and score the baseline on every fold of the locked split."""
    if not len(X) == len(y) == split.n_rows:
        raise ValueError(f"split covers {split.n_rows} rows but X has {len(X)} and y has {len(y)}")
    start = time.perf_counter()
    features = preprocess(X)
    target, classes = encode_target(y, task)
    folds = tuple(_score_fold(features, target, classes, task, fold, model_overrides) for fold in split.folds)
    return Evaluation(task, split.mode, PRIMARY_METRIC[task], folds, time.perf_counter() - start)


def _score_fold(
    X: pd.DataFrame,
    y: np.ndarray,
    classes: list[str],
    task: Task,
    fold: Fold,
    overrides: dict[str, Any] | None,
) -> FoldScore:
    model = make_model(task, overrides)
    model.fit(X.iloc[fold.train], y[fold.train])
    X_test, y_test = X.iloc[fold.test], y[fold.test]
    pred = model.predict(X_test)

    metrics: dict[str, float | None]
    recall: dict[str, float | None] | None = None
    if task == "regression":
        metrics = {
            "r2": float(r2_score(y_test, pred)),
            "mae": float(mean_absolute_error(y_test, pred)),
            "rmse": float(root_mean_squared_error(y_test, pred)),
        }
    else:
        auc_name = "roc_auc" if task == "binary" else "macro_auc"
        metrics = {
            auc_name: _auc(model, X_test, y_test, len(classes)),
            "accuracy": float(accuracy_score(y_test, pred)),
            "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
        }
        labels = np.arange(len(classes))
        per_class = recall_score(y_test, pred, labels=labels, average=None, zero_division=0)
        present = set(np.unique(y_test))
        recall = {name: float(per_class[i]) if i in present else None for i, name in enumerate(classes)}
    return FoldScore(metrics, recall, len(fold.train), len(fold.test))


def _auc(model: LGBMClassifier, X_test: pd.DataFrame, y_test: np.ndarray, n_classes: int) -> float | None:
    """ROC-AUC, or macro one-vs-rest AUC. None if a class is missing."""
    if len(np.unique(y_test)) < n_classes or len(model.classes_) < n_classes:
        return None
    proba = model.predict_proba(X_test)
    if n_classes == 2:
        return float(roc_auc_score(y_test, proba[:, 1]))
    return float(roc_auc_score(y_test, proba, multi_class="ovr", average="macro", labels=np.arange(n_classes)))

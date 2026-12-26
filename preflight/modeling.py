"""The one modelling path: preprocessing, model construction and scoring.

The reference and every variant go through `evaluate`, so a difference between
two scores comes from the fix under test, never from the pipeline.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import ClassifierMixin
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
    # LightGBM otherwise picks its histogram layout by timing, and sums floats
    # in thread order. Together these make repeated runs identical.
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 1,
}
# Folds run in parallel instead, since each fit is single-threaded.
N_JOBS = -1
# LightGBM releases the GIL, so threads run folds concurrently without the cost
# of starting processes and copying the data to them.
BACKEND = "threading"

METRIC_LABELS = {
    "roc_auc": "ROC-AUC",
    "macro_auc": "macro AUC",
    "accuracy": "accuracy",
    "macro_f1": "macro-F1",
    "r2": "R2",
    "mae": "MAE",
    "rmse": "RMSE",
}


@dataclass(frozen=True)
class FoldData:
    """The parts of one fold that a fix may see.

    Held-out targets are deliberately absent: no fix has a use for them.
    """

    X_train: pd.DataFrame
    y_train: np.ndarray
    X_test: pd.DataFrame
    model_overrides: dict[str, Any] = field(default_factory=dict)


Transform = Callable[[FoldData], FoldData]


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

    def mean_recall(self) -> dict[str, float | None]:
        """Per-class recall, averaged over the folds that hold each class."""
        recalls = [f.per_class_recall for f in self.folds if f.per_class_recall is not None]
        out: dict[str, float | None] = {}
        for name in recalls[0] if recalls else ():
            defined = [r[name] for r in recalls if r[name] is not None]
            out[name] = float(np.mean(defined)) if defined else None
        return out

    @property
    def score(self) -> float | None:
        """The primary metric's mean."""
        return self.mean(self.metric)


def preprocess(X: pd.DataFrame) -> pd.DataFrame:
    """Prepare features for LightGBM. No imputation; nulls are passed through.

    Non-numeric columns become pandas categories. This runs on all rows, so
    every fold and every variant shares the same category codes.
    """
    return pd.DataFrame({c: X[c] if is_numeric(X[c]) else to_category(X[c]) for c in X.columns}, index=X.index)


def _model_input(X: pd.DataFrame) -> pd.DataFrame:
    """Name columns by position: LightGBM rejects some characters in names."""
    return X.set_axis([f"f{i}" for i in range(X.shape[1])], axis=1)


def to_category(s: pd.Series) -> pd.Series:
    """Cast to categories. Going through str keeps mixed types sortable; nulls stay null."""
    return s.astype(object).where(s.notna(), None).map(str, na_action="ignore").astype("category")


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
    transform: Transform | None = None,
) -> Evaluation:
    """Train and score the baseline on every fold of the locked split.

    `transform` applies the fix under test to each fold; None is the reference.
    """
    if not len(X) == len(y) == split.n_rows:
        raise ValueError(f"split covers {split.n_rows} rows but X has {len(X)} and y has {len(y)}")
    start = time.perf_counter()
    features = preprocess(X)
    target, classes = encode_target(y, task)
    # Results come back in fold order whatever order the workers finish in.
    folds = Parallel(n_jobs=N_JOBS, backend=BACKEND)(
        delayed(_score_fold)(features, target, classes, task, fold, transform) for fold in split.folds
    )
    return Evaluation(task, split.mode, PRIMARY_METRIC[task], tuple(folds), time.perf_counter() - start)


def _score_fold(
    X: pd.DataFrame,
    y: np.ndarray,
    classes: list[str],
    task: Task,
    fold: Fold,
    transform: Transform | None,
) -> FoldScore:
    data = FoldData(X.iloc[fold.train], y[fold.train], X.iloc[fold.test])
    if transform is not None:
        data = transform(data)
    model = make_model(task, data.model_overrides)
    model.fit(_model_input(data.X_train), data.y_train)
    X_test, y_test = _model_input(data.X_test), y[fold.test]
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
            auc_name: auc_score(model, X_test, y_test, len(classes)),
            "accuracy": float(accuracy_score(y_test, pred)),
            "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
        }
        labels = np.arange(len(classes))
        per_class = recall_score(y_test, pred, labels=labels, average=None, zero_division=0)
        present = set(np.unique(y_test))
        recall = {name: float(per_class[i]) if i in present else None for i, name in enumerate(classes)}
    return FoldScore(metrics, recall, len(data.X_train), len(X_test))


def auc_score(model: ClassifierMixin, X_test: pd.DataFrame, y_test: np.ndarray, n_classes: int) -> float | None:
    """ROC-AUC, or macro one-vs-rest AUC. None if a class is missing."""
    if len(np.unique(y_test)) < n_classes or len(model.classes_) < n_classes:
        return None
    proba = model.predict_proba(X_test)
    if n_classes == 2:
        return float(roc_auc_score(y_test, proba[:, 1]))
    return float(roc_auc_score(y_test, proba, multi_class="ovr", average="macro", labels=np.arange(n_classes)))

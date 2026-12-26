"""The single split authority. Nothing else in the repo may split data.

The split is computed once per session and its positional index arrays are
reused by every later stage, which is what makes scores comparable.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from preflight.errors import DatasetRejected
from preflight.profile import Task

SEED = 42
N_FOLDS = 5
TEST_SIZE = 0.25
# The single split applies above this row count. Measured: SPEC 7.4 has the timings.
KFOLD_MAX_ROWS = 200_000


@dataclass(frozen=True)
class Fold:
    """Positional (iloc) row indices of one train/held-out pair."""

    train: np.ndarray
    test: np.ndarray


@dataclass(frozen=True)
class Split:
    """The locked split for a session."""

    mode: Literal["kfold_5", "single_split"]
    folds: tuple[Fold, ...]
    n_rows: int
    seed: int
    stratified: bool

    @property
    def check_fold(self) -> Fold:
        """The one train/test pair used by checks that need a single split.

        This is fold 0 in 5-fold mode and the only fold in single-split mode.
        """
        return self.folds[0]


def make_split(y: pd.Series, task: Task) -> Split:
    """Split by measured row count: 5 folds, or one 75/25 split when large.

    Classification is stratified on the target; regression is random.
    """
    n = len(y)
    stratified = task != "regression"
    # Integer codes sidestep any dtype-specific behaviour in scikit-learn.
    strata = pd.factorize(y, sort=True)[0] if stratified else None
    positions = np.arange(n)

    try:
        if n <= KFOLD_MAX_ROWS:
            splitter = (StratifiedKFold if stratified else KFold)(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
            with warnings.catch_warnings():
                # Classes smaller than the fold count are allowed; the context
                # records them, and modeling reports any undefined metric.
                warnings.filterwarnings("ignore", message="The least populated class")
                folds = tuple(Fold(train, test) for train, test in splitter.split(positions, strata))
            return Split("kfold_5", folds, n, SEED, stratified)

        train, test = train_test_split(positions, test_size=TEST_SIZE, random_state=SEED, stratify=strata)
        return Split("single_split", (Fold(np.sort(train), np.sort(test)),), n, SEED, stratified)
    except ValueError as exc:
        raise DatasetRejected("cannot_split", f"The data could not be split: {exc}") from exc

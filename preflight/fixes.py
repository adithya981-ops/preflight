"""Fix kinds and their implementations, one function per kind.

The scope decides what an implementation can return, so a fix cannot express a
change outside its scope: a row_removal function returns a mask over training
rows, a column function returns columns to drop, and a model_param function
returns constructor arguments.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np

from preflight.checks.base import Fix, FixScope
from preflight.modeling import FoldData
from preflight.rows import row_hashes

Args = dict[str, Any]


class InvalidFix(RuntimeError):
    """A fix that does not exist or misdeclares its scope. Always a bug."""


def _dedupe(data: FoldData, args: Args) -> np.ndarray:
    """Keep the first of each set of identical training rows, target included."""
    hashes = row_hashes(data.X_train.assign(**{_unused_name(data): data.y_train}))
    keep = np.zeros(len(hashes), dtype=bool)
    keep[np.unique(hashes, return_index=True)[1]] = True
    return keep


def _drop_contaminated_training_rows(data: FoldData, args: Args) -> np.ndarray:
    """Drop training rows whose features also appear in the held-out part."""
    return ~np.isin(row_hashes(data.X_train), row_hashes(data.X_test))


def _combined(data: FoldData, args: Args) -> np.ndarray:
    """Keep only the training rows that every listed row_removal fix keeps."""
    keep = np.ones(len(data.X_train), dtype=bool)
    for fix in args["fixes"]:
        scope, implementation = FIXES[fix.kind]
        if scope != "row_removal":
            raise InvalidFix(f"only row_removal fixes can be combined, not {fix.kind!r}")
        keep &= implementation(data, fix.args)
    return keep


def _drop_column(data: FoldData, args: Args) -> list[str]:
    return [args["column"]]


def _class_weight(data: FoldData, args: Args) -> Args:
    return {"class_weight": args["class_weight"]}


def _unused_name(data: FoldData) -> str:
    name = "target"
    while name in data.X_train.columns:
        name += "_"
    return name


FIXES: dict[str, tuple[FixScope, Callable[[FoldData, Args], Any]]] = {
    "dedupe": ("row_removal", _dedupe),
    "drop_contaminated_training_rows": ("row_removal", _drop_contaminated_training_rows),
    "combined": ("row_removal", _combined),
    "drop_column": ("column", _drop_column),
    "class_weight": ("model_param", _class_weight),
}


def apply_fix(data: FoldData, fix: Fix) -> FoldData:
    """Return a copy of one fold with the fix applied, within its declared scope."""
    if fix.kind not in FIXES:
        raise InvalidFix(f"unknown fix kind {fix.kind!r}")
    scope, implementation = FIXES[fix.kind]
    if fix.scope != scope:
        raise InvalidFix(f"fix {fix.kind!r} has scope {scope!r} but was declared as {fix.scope!r}")

    result = implementation(data, fix.args)
    if scope == "row_removal":
        return replace(data, X_train=data.X_train[result], y_train=data.y_train[result])
    if scope == "column":
        return replace(data, X_train=data.X_train.drop(columns=result), X_test=data.X_test.drop(columns=result))
    return replace(data, model_overrides={**data.model_overrides, **result})

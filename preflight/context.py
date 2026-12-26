"""AuditContext: the state shared by every pipeline stage."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property

import pandas as pd

from preflight.errors import DatasetRejected
from preflight.io_load import LoadedCsv
from preflight.modeling import Evaluation, evaluate
from preflight.profile import ColumnProfile, Task, TaskInference, infer_task, profile_frame
from preflight.splitting import N_FOLDS, Split, make_split

MIN_ROWS = 50
MIN_FEATURES = 2
MAX_TARGET_NULL_RATE = 0.5
MIN_CLASS_MEMBERS = 2


@dataclass
class AuditContext:
    """Everything a check or the impact engine may read.

    `df` holds the usable rows. Its index keeps each row's position in the
    uploaded file, so evidence can cite source rows; the split indices are
    positional. `profile` describes the file as uploaded, before any row drop.
    """

    raw: bytes
    sha256: str
    df: pd.DataFrame
    target: str
    task: Task
    task_inference: TaskInference
    profile: dict[str, ColumnProfile]
    split: Split
    rows_uploaded: int
    encoding: str
    delimiter: str
    notes: list[str] = field(default_factory=list)
    # Completed model fits, counted for the receipt and the once-only assertion.
    reference_fits: int = 0
    variant_fits: int = 0

    @property
    def X(self) -> pd.DataFrame:
        return self.df.drop(columns=[self.target])

    @property
    def y(self) -> pd.Series:
        return self.df[self.target]

    @cached_property
    def reference(self) -> Evaluation:
        """The baseline on the unmodified data, trained once per fold.

        Everything that needs the reference reads this one evaluation.
        """
        result = evaluate(self.X, self.y, self.task, self.split)
        self.reference_fits += len(result.folds)
        return result


def build_context(
    loaded: LoadedCsv, target: str, task: Task | None = None, on_stage: Callable[[str], None] = lambda stage: None
) -> AuditContext:
    """Run load validation, profiling, task inference and the split.

    Raises DatasetRejected if the data fails the input contract (SPEC 4.3).
    """
    df = loaded.df
    notes = list(loaded.notes)

    if target not in df.columns:
        raise DatasetRejected("target_missing", f"There is no column named {target!r}.")
    if df.shape[1] - 1 < MIN_FEATURES:
        raise DatasetRejected("too_few_columns", f"Found {df.shape[1] - 1} column(s) besides the target; need {MIN_FEATURES}.")
    _require_rows(len(df), "The file")

    profile = profile_frame(df)
    null_rate = profile[target].null_rate
    if null_rate > MAX_TARGET_NULL_RATE:
        raise DatasetRejected("target_mostly_null", f"The target is null in {null_rate:.1%} of rows.")

    inference = infer_task(df[target], task)
    final_task = inference.task

    # A row without a label can be neither trained on nor scored.
    usable = df[df[target].notna()]
    if len(usable) < len(df):
        notes.append(f"Dropped {len(df) - len(usable)} row(s) with a null target.")

    if final_task != "regression":
        usable = _drop_singleton_classes(usable, target, notes)
        n_classes = usable[target].nunique()
        if n_classes < 2:
            raise DatasetRejected("too_few_classes", f"Only {n_classes} class(es) have {MIN_CLASS_MEMBERS} or more rows.")
        if final_task == "multiclass" and n_classes == 2:
            final_task = "binary"
            notes.append("Two classes remain after dropping rare classes; the task is now binary.")
    _require_rows(len(usable), "After dropping unusable rows, the data")

    on_stage("SPLITTING")
    split = make_split(usable[target], final_task)
    if final_task != "regression" and split.mode == "kfold_5":
        counts = usable[target].value_counts()
        rare = int((counts < N_FOLDS).sum())
        if rare:
            notes.append(f"{rare} class(es) have fewer than {N_FOLDS} rows and are absent from some held-out folds.")

    return AuditContext(
        raw=loaded.raw,
        sha256=loaded.sha256,
        df=usable,
        target=target,
        task=final_task,
        task_inference=inference,
        profile=profile,
        split=split,
        rows_uploaded=len(df),
        encoding=loaded.encoding,
        delimiter=loaded.delimiter,
        notes=notes,
    )


def _require_rows(n: int, subject: str) -> None:
    if n < MIN_ROWS:
        raise DatasetRejected("too_few_rows", f"{subject} has {n} rows; at least {MIN_ROWS} are needed to measure impact.")


def _drop_singleton_classes(df: pd.DataFrame, target: str, notes: list[str]) -> pd.DataFrame:
    counts = df[target].value_counts()
    rare = counts.index[counts < MIN_CLASS_MEMBERS]
    if len(rare) == 0:
        return df
    kept = df[~df[target].isin(rare)]
    notes.append(f"Dropped {len(df) - len(kept)} row(s) in {len(rare)} class(es) with fewer than {MIN_CLASS_MEMBERS} members.")
    return kept

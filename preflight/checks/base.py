"""The Check interface and its result types (SPEC sections 8 and 11)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field, replace
from importlib.metadata import version
from typing import TYPE_CHECKING, Any, ClassVar, Literal, get_args

from preflight.profile import TASKS, Task

if TYPE_CHECKING:
    from preflight.context import AuditContext

LIBRARIES = ("joblib", "lightgbm", "numpy", "pandas", "scikit-learn", "scipy")


# What a fix may change while it is being measured:
#   row_removal  drops rows from the training part of each fold only
#   column       drops columns from the training and held-out parts alike
#   model_param  changes the model constructor and no data
FixScope = Literal["row_removal", "column", "model_param"]


@dataclass(frozen=True)
class Fix:
    """A repair the impact engine can apply, described as data.

    No scope allows a fix to add, drop, reorder or relabel held-out rows.
    `metric` names the score this fix is judged on; None means the task's
    primary metric.
    """

    kind: str
    scope: FixScope
    args: dict[str, Any]
    metric: str | None = None

    def __post_init__(self) -> None:
        if self.scope not in get_args(FixScope):
            raise ValueError(f"unknown fix scope {self.scope!r}")


@dataclass(frozen=True)
class Finding:
    """One defect, emitted by a detector from a computation.

    `measurement` stays None until the impact engine has measured the fix. It
    is never filled with a default. `reading` is an optional plain-language
    account of what the detector measured.
    """

    id: str
    check: str
    severity_hint: str
    column: str | None
    title: str
    statistic: dict[str, Any]
    evidence: dict[str, Any]
    proposed_fix: Fix
    provenance: dict[str, Any]
    reading: str | None = None
    measurement: dict[str, Any] | None = None
    # Ids of the findings merged into this one; empty if it was not merged.
    causes: tuple[str, ...] = ()
    # Positions of the rows a row finding is about. Used to spot findings that
    # describe the same rows; left out of the report, which has the counts.
    affected_rows: frozenset[int] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not self.provenance.get("function"):
            raise ValueError("a Finding must name the function that produced it")

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-shaped form that the report renders."""
        out = asdict(replace(self, affected_rows=None))
        del out["affected_rows"]
        return out


@dataclass(frozen=True)
class Skipped:
    """A check that could not run: a machine-readable reason plus detail."""

    check: str
    reason: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Check(ABC):
    """One detector. Subclasses register with `preflight.registry.register`."""

    name: ClassVar[str]
    applies_to: ClassVar[frozenset[Task]] = frozenset(TASKS)

    @abstractmethod
    def run(self, ctx: AuditContext) -> list[Finding] | Skipped:
        """Return findings (possibly none), or Skipped if the check cannot run."""


def library_versions() -> dict[str, str]:
    """Installed versions of the libraries that can affect a result."""
    return {name: version(name) for name in LIBRARIES}


def make_provenance(function: str, ctx: AuditContext, **inputs: Any) -> dict[str, Any]:
    """Record which function produced a finding, from what, and with which libraries."""
    return {
        "function": function,
        "inputs": {"rows": len(ctx.df), "seed": ctx.split.seed, **inputs},
        "library_versions": library_versions(),
    }


def plain(value: Any) -> Any:
    """Convert a cell to a JSON-safe Python value; nulls become None."""
    if value is None or value != value:
        return None
    return value.item() if hasattr(value, "item") else value

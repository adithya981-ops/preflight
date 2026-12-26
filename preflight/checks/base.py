"""Result types shared by every check (SPEC section 8 and 11.3)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Fix:
    """A repair the impact engine can apply, described as data."""

    kind: str
    args: dict[str, Any]


@dataclass(frozen=True)
class Finding:
    """One defect, emitted by a detector from a computation.

    `measurement` stays None until the impact engine has measured the fix. It
    is never filled with a default.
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
    measurement: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.provenance.get("function"):
            raise ValueError("a Finding must name the function that produced it")

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-shaped form that the report renders."""
        return asdict(self)


@dataclass(frozen=True)
class Skipped:
    """A check that could not run: a machine-readable reason plus detail."""

    check: str
    reason: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

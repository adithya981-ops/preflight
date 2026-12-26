"""Check registration, discovery and execution.

Adding a check means adding one module under `preflight/checks`. Nothing here,
or in any caller, knows an individual check.
"""

from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass, field

from preflight import checks
from preflight.checks.base import Check, Finding, Skipped
from preflight.context import AuditContext

_REGISTRY: dict[str, type[Check]] = {}


@dataclass
class DetectionResult:
    """Everything the registered checks reported."""

    findings: list[Finding] = field(default_factory=list)
    skipped: list[Skipped] = field(default_factory=list)


def register(cls: type[Check]) -> type[Check]:
    """Class decorator that adds a check to the registry."""
    if cls.name in _REGISTRY:
        raise ValueError(f"a check named {cls.name!r} is already registered")
    _REGISTRY[cls.name] = cls
    return cls


def all_checks() -> list[Check]:
    """Import every module under `preflight/checks`; return the checks by name."""
    for module in pkgutil.iter_modules(checks.__path__):
        importlib.import_module(f"{checks.__name__}.{module.name}")
    return [_REGISTRY[name]() for name in sorted(_REGISTRY)]


def run_checks(ctx: AuditContext) -> DetectionResult:
    """Run every registered check against the context."""
    result = DetectionResult()
    for check in all_checks():
        outcome = run_check(check, ctx)
        if isinstance(outcome, Skipped):
            result.skipped.append(outcome)
        else:
            result.findings.extend(outcome)
    return result


def run_check(check: Check, ctx: AuditContext) -> list[Finding] | Skipped:
    """Run one check. A check that does not apply, or fails, becomes a Skipped."""
    if ctx.task not in check.applies_to:
        return Skipped(check.name, "task_not_applicable", f"This check does not apply to {ctx.task} targets.")
    try:
        return check.run(ctx)
    except Exception as exc:  # one failing check must not hide the others' results
        return Skipped(check.name, "check_error", f"{type(exc).__name__}: {exc}")

"""Merge findings that describe the same rows into one finding.

This compares row sets only and knows nothing about individual checks.
"""

from __future__ import annotations

from preflight.checks.base import Finding, Fix

SEVERITY_ORDER = ("low", "medium", "high")


def merge_same_rows(findings: list[Finding]) -> list[Finding]:
    """Merge pairs of row findings where one's rows contain all of the other's.

    Findings without a row set, such as column findings, pass through as they are.
    """
    out: list[Finding] = []
    for finding in findings:
        match = next((i for i, other in enumerate(out) if _same_rows(other, finding)), None)
        if match is None:
            out.append(finding)
        else:
            out[match] = _merge(out[match], finding)
    return out


def _same_rows(a: Finding, b: Finding) -> bool:
    if not a.affected_rows or not b.affected_rows:
        return False
    return a.affected_rows <= b.affected_rows or b.affected_rows <= a.affected_rows


def _merge(a: Finding, b: Finding) -> Finding:
    main = max(a, b, key=lambda f: len(f.affected_rows))
    causes = (*(a.causes or (a.id,)), *(b.causes or (b.id,)))
    return Finding(
        id="+".join(causes),
        check=f"{a.check}+{b.check}",
        severity_hint=max(a.severity_hint, b.severity_hint, key=SEVERITY_ORDER.index),
        column=None,
        title=f"The same rows have two problems: {_lower_first(a.title)}; {_lower_first(b.title)}",
        statistic=main.statistic,
        evidence={a.check: a.evidence, b.check: b.evidence},
        proposed_fix=Fix("combined", "row_removal", {"fixes": [a.proposed_fix, b.proposed_fix]}),
        provenance={
            "function": "merging.merge_same_rows",
            "inputs": {"rows": [len(a.affected_rows), len(b.affected_rows)], "shared": len(a.affected_rows & b.affected_rows)},
            "sources": [a.provenance, b.provenance],
        },
        causes=causes,
        affected_rows=a.affected_rows | b.affected_rows,
    )


def _lower_first(text: str) -> str:
    return text[:1].lower() + text[1:]

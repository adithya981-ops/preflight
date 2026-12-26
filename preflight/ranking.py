"""Order measured findings by cost, and set noise and negligible ones apart."""

from __future__ import annotations

from dataclasses import dataclass

from preflight.checks.base import Finding

TOP_N = 5


@dataclass(frozen=True)
class Ranking:
    """Every finding lands in exactly one list; none is dropped."""

    ranked: list[Finding]
    negligible: list[Finding]
    noise: list[Finding]
    unmeasured: list[Finding]

    @property
    def top(self) -> list[Finding]:
        """The default view."""
        return self.ranked[:TOP_N]


def rank_findings(findings: list[Finding]) -> Ranking:
    """Rank by absolute delta, largest first. Ties are broken by id."""
    groups: dict[str, list[Finding]] = {"measured": [], "negligible": [], "noise": []}
    unmeasured = []
    for f in findings:
        status = f.measurement["status"] if f.measurement else None
        groups.get(status, unmeasured).append(f)

    def cost(f: Finding) -> tuple[float, str]:
        return -abs(f.measurement["delta"]), f.id

    measured, negligible, noise = (sorted(group, key=cost) for group in groups.values())
    return Ranking(measured, negligible, noise, unmeasured)

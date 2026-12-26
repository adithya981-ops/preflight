import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from helpers import clean, context
from injectors import inject_constant, inject_id_column, inject_leak

from preflight import registry
from preflight.checks.base import Check


def test_all_checks_are_discovered():
    assert [c.name for c in registry.all_checks()] == [
        "class_imbalance",
        "constant_column",
        "dominant_feature",
        "duplicate_rows",
        "identifier_column",
        "train_test_contamination",
    ]


def test_no_check_is_named_outside_its_own_module():
    package = Path(registry.__file__).parent
    names = [c.name for c in registry.all_checks()]
    for path in package.glob("*.py"):
        assert not [n for n in names if n in path.read_text(encoding="utf-8")], path


def test_new_checks_run_and_failures_become_skips(monkeypatch):
    monkeypatch.setattr(registry, "_REGISTRY", dict(registry._REGISTRY))

    @registry.register
    class Broken(Check):
        name = "broken"

        def run(self, ctx):
            raise RuntimeError("boom")

    with pytest.raises(ValueError, match="already registered"):
        registry.register(Broken)
    (skip,) = registry.run_checks(context(clean())).skipped
    assert (skip.check, skip.reason, skip.detail) == ("broken", "check_error", "RuntimeError: boom")


def corrupted():
    rng = np.random.default_rng(7)
    df = inject_leak(clean(), rng)[0]
    df = inject_id_column(df, rng, "uuid")[0]
    df = inject_constant(df, rng)[0]
    # Few enough copies that the identifier stays above its 99% distinct threshold.
    return pd.concat([df, df.head(5)], ignore_index=True)


def test_findings_are_deterministic_json_with_provenance():
    def dump():
        return json.dumps([f.to_dict() for f in registry.run_checks(context(corrupted())).findings], allow_nan=False)

    first = dump()
    assert first == dump()
    findings = json.loads(first)
    assert {f["check"] for f in findings} == {
        "constant_column",
        "dominant_feature",
        "duplicate_rows",
        "identifier_column",
        "train_test_contamination",
    }
    for f in findings:
        assert f["provenance"]["function"].startswith("checks.")
        assert f["measurement"] is None


def test_column_names_do_not_affect_findings():
    df = corrupted()
    names = {c: f"target_leak_id_{i}" for i, c in enumerate(df.columns) if c != "y"}
    before = registry.run_checks(context(df)).findings
    after = registry.run_checks(context(df.rename(columns=names))).findings
    assert [(f.check, names.get(f.column), f.statistic) for f in before] == [
        (f.check, f.column, f.statistic) for f in after
    ]

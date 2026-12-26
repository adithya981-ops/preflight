"""The scoring rules of the acceptance evaluation."""

from dataclasses import replace

import numpy as np
import pytest

import run_acceptance as acc
from preflight.checks.base import Finding, Fix
from preflight.context import build_context
from preflight.io_load import load_csv_bytes
from preflight.ranking import Ranking


def finding(id_):
    return Finding(id_, "c", "low", None, "t", {}, {}, Fix("k", "column", {}), {"function": "f"}, measurement={"delta": 0.1})


def ranking(ranked=(), negligible=(), noise=()):
    return Ranking(*([finding(i) for i in ids] for ids in (ranked, negligible, noise)), [])


@pytest.mark.parametrize(
    "result, status, rank, first, top3, false",
    [
        (ranking(["x"]), "ranked", 1, True, True, 0),
        (ranking(["a", "b", "x"]), "ranked", 3, False, True, 2),
        (ranking(["a", "b", "c", "x"]), "ranked", 4, False, False, 3),
        (ranking(["a"], negligible=["x"]), "negligible", None, False, False, 1),
        (ranking(noise=["x"]), "noise", None, False, False, 0),
        (ranking(["x::other"]), "not_detected", None, False, False, 1),
    ],
)
def test_scoring(result, status, rank, first, top3, false):
    s = acc.score(result, "x")
    assert (s["status"], s["rank"], s["ranked_first"], s["in_top_three"], s["false_findings"]) == (status, rank, first, top3, false)


def test_errors_count_as_misses(monkeypatch):
    monkeypatch.setitem(acc.FAULTS, "leak", lambda df, rng: 1 / 0)
    clean, trials = acc.make_jobs(1, 1)
    bad = acc.run_trial(next(t for t in trials if t["injector"] == "leak" and t["base"] == "iris"))
    assert "ZeroDivisionError" in bad["error"]
    good = {**bad, "status": "ranked", "ranked_first": True, "in_top_three": True, "false_findings": 0}
    overall = acc.summarise([{"false_findings": 1}, {"false_findings": 0}], [bad, good])
    assert overall["overall"]["top1_rate"] == overall["overall"]["top3_rate"] == 0.5
    assert overall["overall"]["errors"] == 1 and overall["clean"]["mean_false_findings"] == 0.5


def test_oracle_needs_no_detection_and_sets_cost_by_size_alone(monkeypatch):
    df = acc.BASES["synthetic_mixed"][1]()
    leaky, _, _, fix = acc.FAULTS["leak"](df, np.random.default_rng(0))
    monkeypatch.setattr("preflight.registry.all_checks", lambda: 1 / 0)
    big = acc.oracle(acc._csv(leaky), fix)
    assert big["costly"] == {"loose": True, "tight": True} and big["delta"] == pytest.approx(np.mean(big["fold_deltas"])) and big["delta"] < 0
    flat, _, _, fix = acc.FAULTS["constant"](df, np.random.default_rng(0))
    small = acc.oracle(acc._csv(flat), fix)
    assert small["costly"] == {"loose": False, "tight": False} and abs(small["delta"]) < acc.ORACLE_MIN_DELTA


def test_tight_cost_also_needs_consistent_folds():
    assert acc._p_value([0.05, -0.03, 0.06, -0.04, 0.03]) > 0.05
    assert acc._p_value([0.05, 0.04, 0.06, 0.05, 0.05]) < 0.05
    assert acc._p_value([0.0] * 5) is None and acc._p_value([0.1]) is None


def test_a_merged_finding_is_a_hit_for_each_cause():
    merged = replace(finding("dup+contam"), causes=("dup", "contam"))
    result = Ranking([merged], [], [], [])
    for cause in ("dup", "contam"):
        s = acc.score(result, cause)
        assert s["ranked_first"] and s["false_findings"] == 0
    assert acc.score(result, "other")["false_findings"] == 1


def test_rates_by_oracle_cost():
    def trial(costly, status, false=0):
        first = status == "ranked"
        return {"injector": "leak", "task": "binary", "status": status, "ranked_first": first, "in_top_three": first,
                "false_findings": false, "oracle": {"costly": {"loose": costly, "tight": costly and first}}}

    trials = [trial(True, "ranked"), trial(True, "noise"), trial(False, "noise"), trial(False, "negligible", 1), trial(None, "noise")]
    r = acc.summarise([{"false_findings": 0}], trials)["oracle"]
    r, tight = r["loose"]["overall"], r["tight"]["overall"]
    assert (tight["costly"], tight["costly_ranked_rate"], tight["harmless"]) == (1, 1.0, 3)
    assert (r["costly"], r["costly_ranked_rate"], r["costly_top1_rate"]) == (2, 0.5, 0.5)
    assert (r["harmless"], r["harmless_fault_silent_rate"], r["harmless_report_silent_rate"]) == (2, 1.0, 0.5)
    assert r["cost_unknown"] == 1


def test_plan_covers_every_injector_dataset_and_task():
    clean, trials = acc.make_jobs(1, 1)
    assert len(trials) >= 50 and len(clean) == len(acc.BASES) >= 5
    assert {t["injector"] for t in trials} == set(acc.FAULTS)
    assert {task for task, _ in acc.BASES.values()} == {"binary", "multiclass", "regression"}
    assert len({t["trial"] for t in trials}) == len(trials)


@pytest.mark.parametrize("base", acc.BASES)
def test_base_datasets_have_the_declared_task(base):
    task, make = acc.BASES[base]
    assert build_context(load_csv_bytes(acc._csv(make())), "y").task == task


@pytest.mark.parametrize("fault", acc.FAULTS)
def test_faults_vary_with_the_seed_and_repeat_with_it(fault):
    df = acc.BASES["synthetic_mixed"][1]()
    outputs = [acc.FAULTS[fault](df, np.random.default_rng([seed, 0])) for seed in (1, 1, 2)]
    assert outputs[0][0].equals(outputs[1][0]) and outputs[0][1:] == outputs[1][1:]
    assert not outputs[0][0].equals(outputs[2][0])

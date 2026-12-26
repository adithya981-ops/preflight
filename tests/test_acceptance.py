"""The scoring rules of the acceptance evaluation."""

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

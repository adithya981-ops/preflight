"""Acceptance evaluation (SPEC 13.2): inject known faults and score the ranking.

Usage: python run_acceptance.py [--seed N] [--repeats N] [--workers N]

Every base dataset is audited clean once, then once per injector and repeat
with randomly drawn fault parameters. The master seed is drawn at run time
unless given, and saved, so parameters differ between runs but any run can be
repeated. Results go to results/ as JSON, with the same table as Markdown.

Scoring is strict. A fault counts as ranked only if the finding for exactly
that fault (its check, and its column if it has one) is in the ranked list. A
merged finding is a hit for each of the causes it names. A
trial that errors is a miss. Every other ranked finding counts as false, even
one that is a side effect of the injected fault.

Before each audit an oracle applies the injected fault's known fix directly and
records the paired 5-fold delta. Two definitions of "costly" are reported:

  loose  the size of the delta is at least ORACLE_MIN_DELTA
  tight  loose, and a paired t-test on the oracle's fold deltas gives p below
         ORACLE_MAX_P

Every other fault is "harmless" under that definition. The oracle works from
the injector's ground truth, so it does not depend on detection.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np
import pandas as pd
from sklearn import datasets as sk

from scipy.stats import ttest_1samp

import injectors as inj
from preflight.audit import run_audit
from preflight.checks.base import Finding, Fix, library_versions
from preflight.context import build_context
from preflight.impact import MAX_P_VALUE, MIN_ABS_DELTA, apply_within_scope
from preflight.io_load import load_csv_bytes
from preflight.modeling import evaluate
from preflight.ranking import Ranking
from preflight.splitting import KFOLD_MAX_ROWS

# Set here rather than imported, so changing the engine's gates cannot move them.
ORACLE_MIN_DELTA = 0.005
ORACLE_MAX_P = 0.05
DEFINITIONS = ("loose", "tight")

CAVEAT = """\
The oracle measures on the same folds as the engine, so the two agree by
construction unless a finding was merged. The tight definition also applies the
same test as the engine's gates. Its ranked rate therefore shows only that costly
faults are detected and reported, NOT that the gates judge cost correctly.
In the same way, "fault silent" is close to 100% by construction under both
definitions. The informative rates are the loose ranked rate and "report
silent", which means that nothing at all was ranked.
"""

BASE_SEED = 0  # base datasets are fixed; only the faults are random


def _builtin(loader: Callable[..., Any], rows: int | None = None) -> pd.DataFrame:
    df = loader(as_frame=True).frame.rename(columns={"target": "y"})
    return df if rows is None else df.sample(rows, random_state=BASE_SEED).reset_index(drop=True)


def _synthetic(X: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(X).add_prefix("v").assign(y=y)


def _synthetic_binary() -> pd.DataFrame:
    return _synthetic(*sk.make_classification(2000, 12, n_informative=6, flip_y=0.1, random_state=BASE_SEED))


def _synthetic_multiclass() -> pd.DataFrame:
    return _synthetic(*sk.make_classification(1500, 10, n_informative=6, n_classes=4, flip_y=0.1, random_state=BASE_SEED))


def _synthetic_regression() -> pd.DataFrame:
    return _synthetic(*sk.make_friedman1(1500, 10, noise=2.0, random_state=BASE_SEED))


def _synthetic_mixed() -> pd.DataFrame:
    """Binary target with categories, whole numbers and missing values."""
    rng = np.random.default_rng(BASE_SEED)
    n = 1500
    df = pd.DataFrame(
        {
            "v0": rng.normal(50, 12, n).round(1),
            "v1": rng.integers(18, 90, n),
            "v2": rng.choice(["north", "south", "east", "west"], n),
            "v3": rng.choice(["low", "mid", "high"], n, p=[0.5, 0.3, 0.2]),
            "v4": rng.exponential(30, n).round(2),
        }
    )
    signal = (df["v0"] - 50) / 12 + (df["v1"] - 54) / 30 + (df["v3"] == "high") * 1.5 + rng.normal(0, 1, n)
    df["y"] = (signal > signal.median()).astype(int)
    df["v4"] = df["v4"].mask(rng.random(n) < 0.15)
    return df


BASES: dict[str, tuple[str, Callable[[], pd.DataFrame]]] = {
    "breast_cancer": ("binary", lambda: _builtin(sk.load_breast_cancer)),
    "synthetic_binary": ("binary", _synthetic_binary),
    "synthetic_mixed": ("binary", _synthetic_mixed),
    "iris": ("multiclass", lambda: _builtin(sk.load_iris)),
    "wine": ("multiclass", lambda: _builtin(sk.load_wine)),
    "digits_600": ("multiclass", lambda: _builtin(sk.load_digits, 600)),
    "synthetic_multiclass": ("multiclass", _synthetic_multiclass),
    "diabetes": ("regression", lambda: _builtin(sk.load_diabetes)),
    "synthetic_regression": ("regression", _synthetic_regression),
}


# Each fault returns the corrupted data, its true parameters, the id of the
# finding that identifies it, and the fix known to repair it.
Fault = tuple[pd.DataFrame, dict[str, Any], str, Fix]


def _drop(column: str) -> Fix:
    return Fix("drop_column", "column", {"column": column})


def _leak(df: pd.DataFrame, rng: np.random.Generator) -> Fault:
    categorical = df["y"].dtype.kind != "f" and bool(rng.integers(2))
    out, truth = inj.inject_leak(df, rng, categorical)
    return out, {**truth, "categorical": categorical}, f"dominant_feature::{truth['column']}", _drop(truth["column"])


def _duplicates(df: pd.DataFrame, rng: np.random.Generator) -> Fault:
    fix = Fix("dedupe", "row_removal", {"key": "all_columns", "keep": "first"})
    return *inj.inject_duplicates(df, rng), "duplicate_rows", fix


def _contamination(df: pd.DataFrame, rng: np.random.Generator) -> Fault:
    folds = build_context(load_csv_bytes(_csv(df)), "y").split.folds
    out, truth = inj.inject_contamination(df, rng, folds)
    fix = Fix("drop_contaminated_training_rows", "row_removal", {"key": "features"})
    return out, {"per_fold": truth["per_fold"], "test_rows": len(truth["test_rows"])}, "train_test_contamination", fix


def _imbalance(df: pd.DataFrame, rng: np.random.Generator) -> Fault:
    fix = Fix("class_weight", "model_param", {"class_weight": "balanced"}, metric="macro_f1")
    return *inj.inject_imbalance(df, rng), "class_imbalance", fix


def _identifier(df: pd.DataFrame, rng: np.random.Generator) -> Fault:
    kind = str(rng.choice(["sequential", "uuid"]))
    out, truth = inj.inject_id_column(df, rng, kind)
    return out, {**truth, "kind": kind}, f"identifier_column::{truth['column']}", _drop(truth["column"])


def _constant(df: pd.DataFrame, rng: np.random.Generator) -> Fault:
    out, truth = inj.inject_constant(df, rng, int(rng.integers(0, len(df) // 200 + 1)))
    return out, truth, f"constant_column::{truth['column']}", _drop(truth["column"])


FAULTS: dict[str, Callable[[pd.DataFrame, np.random.Generator], Fault]] = {
    "leak": _leak,
    "duplicates": _duplicates,
    "contamination": _contamination,
    "imbalance": _imbalance,
    "id_column": _identifier,
    "constant": _constant,
}


def _csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()


def oracle(raw: bytes, fix: Fix) -> dict[str, Any]:
    """Measure what the injected fault costs, using its known fix directly."""
    ctx = build_context(load_csv_bytes(raw), "y")
    reference = ctx.reference
    metric = fix.metric or reference.metric
    repaired = evaluate(ctx.X, ctx.y, ctx.task, ctx.split, partial(apply_within_scope, fix=fix))
    deltas = [b - a for a, b in zip(reference.values(metric), repaired.values(metric)) if None not in (a, b)]
    if not deltas:
        return {"metric": metric, "delta": None, "p_value": None, "fold_deltas": [], "costly": {d: None for d in DEFINITIONS}}
    delta = float(np.mean(deltas))
    p_value = _p_value(deltas)
    loose = abs(delta) >= ORACLE_MIN_DELTA
    tight = loose and p_value is not None and p_value < ORACLE_MAX_P
    return {"metric": metric, "delta": delta, "p_value": p_value, "fold_deltas": deltas, "costly": {"loose": loose, "tight": tight}}


def _p_value(deltas: list[float]) -> float | None:
    """The oracle's own paired t-test. None if it cannot be computed."""
    if len(deltas) < 2 or not any(deltas):
        return None
    if len(set(deltas)) == 1:
        return 0.0
    return float(ttest_1samp(deltas, 0.0).pvalue)


def score(ranking: Ranking, injected: str) -> dict[str, Any]:
    """Score one ranking against the id of the injected fault's finding."""

    def hit(f: Finding) -> bool:
        return injected == f.id or injected in f.causes

    rank = next((i for i, f in enumerate(ranking.ranked, start=1) if hit(f)), None)
    groups = {"negligible": ranking.negligible, "noise": ranking.noise, "unmeasured": ranking.unmeasured}
    status = "ranked" if rank else next((g for g, fs in groups.items() if any(map(hit, fs))), "not_detected")
    everything = [f for fs in (ranking.ranked, *groups.values()) for f in fs]
    measurement = next((f.measurement for f in everything if hit(f)), None) or {}
    false = [f.id for f in ranking.ranked if not hit(f)]
    return {
        "status": status,
        "rank": rank,
        "ranked_first": rank == 1,
        "in_top_three": rank is not None and rank <= 3,
        "false_findings": len(false),
        "false_finding_ids": false,
        **{k: measurement.get(k) for k in ("metric", "delta", "delta_sd", "p_value")},
    }


def run_trial(job: dict[str, Any]) -> dict[str, Any]:
    """Run one audit, clean or corrupted. Errors are recorded, never dropped."""
    start = time.perf_counter()
    task, make = BASES[job["base"]]
    record: dict[str, Any] = {**job, "task": task}
    missed = {"status": "error", "rank": None, "ranked_first": False, "in_top_three": False, "false_findings": None}
    try:
        df = make()
        if job["injector"] is None:
            ranking = run_audit(_csv(df), "y").ranking
            record |= {
                "false_findings": len(ranking.ranked),
                "false_finding_ids": [f.id for f in ranking.ranked],
                "negligible": len(ranking.negligible),
                "noise": len(ranking.noise),
            }
        else:
            rng = np.random.default_rng([job["master_seed"], job["trial"]])
            corrupted, truth, injected, fix = FAULTS[job["injector"]](df, rng)
            record |= {"truth": truth, "injected_finding": injected}
            raw = _csv(corrupted)
            record["oracle"] = oracle(raw, fix)  # decided before the audit runs
            record |= score(run_audit(raw, "y").ranking, injected)
    except Exception as exc:
        record |= {**missed, "error": f"{type(exc).__name__}: {exc}"}
    record["seconds"] = time.perf_counter() - start
    return record


def make_jobs(master_seed: int, repeats: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Plan the clean runs and the fault trials."""
    clean = [{"base": b, "injector": None} for b in BASES]
    trials = [
        {"base": b, "injector": f}
        for _ in range(repeats)
        for b, (task, _) in BASES.items()
        for f in FAULTS
        if not (f == "imbalance" and task == "regression")  # no classes to unbalance
    ]
    return clean, [{"trial": i, "master_seed": master_seed, **t} for i, t in enumerate(trials)]


def summarise(clean: list[dict[str, Any]], trials: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute the headline rates, overall and by injector and task."""

    def rates(rows: list[dict[str, Any]]) -> dict[str, Any]:
        false = [r["false_findings"] for r in rows if r["false_findings"] is not None]
        n = len(rows)
        return {
            "trials": n,
            "top1_rate": sum(r["ranked_first"] for r in rows) / n,
            "top3_rate": sum(r["in_top_three"] for r in rows) / n,
            "detected_rate": sum(r["status"] not in ("not_detected", "error") for r in rows) / n,
            "errors": sum(r["status"] == "error" for r in rows),
            "statuses": {s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})},
            "mean_false_findings": float(np.mean(false)) if false else None,
        }

    def grouped(key: str) -> dict[str, Any]:
        return {k: rates([t for t in trials if t[key] == k]) for k in dict.fromkeys(t[key] for t in trials)}

    def cost(row: dict[str, Any], definition: str) -> bool | None:
        return row.get("oracle", {}).get("costly", {}).get(definition)

    def share(rows: list[dict[str, Any]], hit: Callable[[dict[str, Any]], bool]) -> float | None:
        return sum(hit(r) for r in rows) / len(rows) if rows else None

    def by_cost(rows: list[dict[str, Any]], definition: str) -> dict[str, Any]:
        costly = [r for r in rows if cost(r, definition) is True]
        harmless = [r for r in rows if cost(r, definition) is False]
        return {
            "costly": len(costly),
            "costly_ranked_rate": share(costly, lambda r: r["status"] == "ranked"),
            "costly_top1_rate": share(costly, lambda r: r["ranked_first"]),
            "costly_top3_rate": share(costly, lambda r: r["in_top_three"]),
            "harmless": len(harmless),
            "harmless_fault_silent_rate": share(harmless, lambda r: r["status"] not in ("ranked", "error")),
            "harmless_report_silent_rate": share(harmless, lambda r: r["status"] not in ("ranked", "error") and r["false_findings"] == 0),
            "cost_unknown": len(rows) - len(costly) - len(harmless),
        }

    clean_false = [r["false_findings"] for r in clean if r["false_findings"] is not None]
    return {
        "overall": rates(trials),
        "by_injector": grouped("injector"),
        "by_task": grouped("task"),
        "oracle": {
            d: {
                "overall": by_cost(trials, d),
                "by_injector": {k: by_cost([t for t in trials if t["injector"] == k], d) for k in dict.fromkeys(t["injector"] for t in trials)},
            }
            for d in DEFINITIONS
        },
        "clean": {
            "datasets": len(clean),
            "errors": len(clean) - len(clean_false),
            "mean_false_findings": float(np.mean(clean_false)) if clean_false else None,
        },
    }


def markdown(report: dict[str, Any]) -> str:
    """Render the report. Every number here is read from the JSON report."""

    def num(v: float | None, spec: str) -> str:
        return "-" if v is None else format(v, spec)

    def table(head: list[str], rows: list[list[Any]]) -> list[str]:
        return ["| " + " | ".join(map(str, r)) + " |" for r in (head, ["---"] * len(head), *rows)] + [""]

    s, o = report["summary"], report["summary"]["overall"]
    lines = [f"# Acceptance evaluation, master seed {report['master_seed']}", ""]
    lines += [f"- Top-1 rate: {o['top1_rate']:.1%} of {o['trials']} trials", f"- Top-3 rate: {o['top3_rate']:.1%}"]
    lines += [f"- Detected in any section: {o['detected_rate']:.1%}"]
    lines += [f"- Mean false findings per clean dataset: {num(s['clean']['mean_false_findings'], '.2f')}", ""]
    head = ["group", "trials", "top-1", "top-3", "detected", "mean false", "statuses"]
    groups = [*s["by_injector"].items(), *s["by_task"].items()]
    lines += table(head, [
        [k, r["trials"], f"{r['top1_rate']:.0%}", f"{r['top3_rate']:.0%}", f"{r['detected_rate']:.0%}",
         num(r["mean_false_findings"], ".2f"), ", ".join(f"{a} {b}" for a, b in r["statuses"].items())]
        for k, r in groups
    ])
    def pct(v: float | None) -> str:
        return num(v, ".1%")

    settings = report["settings"]
    lines += ["## By oracle cost", "", f"- loose: size of delta at least {settings['oracle_min_delta']}"]
    lines += [f"- tight: loose, and paired t-test p below {settings['oracle_max_p']}", "", report["caveat"]]
    lines += table(
        ["fault", "definition", "costly", "ranked", "top-1", "top-3", "harmless", "fault silent", "report silent", "unknown"],
        [[k, d, r["costly"], pct(r["costly_ranked_rate"]), pct(r["costly_top1_rate"]), pct(r["costly_top3_rate"]), r["harmless"],
          pct(r["harmless_fault_silent_rate"]), pct(r["harmless_report_silent_rate"]), r["cost_unknown"]]
         for k in ("all", *s["by_injector"])
         for d in DEFINITIONS
         for r in [s["oracle"][d]["overall"] if k == "all" else s["oracle"][d]["by_injector"][k]]],
    )
    lines += ["## Clean datasets", ""] + table(
        ["dataset", "task", "false findings", "which"],
        [[c["base"], c["task"], num(c["false_findings"], "d"), c.get("error") or ", ".join(c["false_finding_ids"])] for c in report["clean"]],
    )
    lines += ["## Trials", ""] + table(
        ["#", "dataset", "fault", "oracle delta", "oracle p", "loose", "tight", "status", "rank", "top-1", "top-3", "false", "delta", "p"],
        [[t["trial"], t["base"], t["injector"], num(t.get("oracle", {}).get("delta"), "+.4f"),
          num(t.get("oracle", {}).get("p_value"), ".2g"),
          *({True: "yes", False: "no", None: "-"}[t.get("oracle", {}).get("costly", {}).get(d)] for d in DEFINITIONS), t["status"], num(t["rank"], "d"), "yes" if t["ranked_first"] else "no",
          "yes" if t["in_top_three"] else "no", num(t["false_findings"], "d"), num(t.get("delta"), "+.4f"),
          num(t.get("p_value"), ".2g")] for t in report["trials"]],
    )
    return "\n".join(lines)


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description="Inject known faults and score the ranking.")
    parser.add_argument("--seed", type=int, help="repeat an earlier run by its master seed")
    parser.add_argument("--repeats", type=int, default=3, help="trials per dataset and injector")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) // 3))
    args = parser.parse_args()
    master_seed = secrets.randbits(32) if args.seed is None else args.seed

    # Audits run side by side, so cap the fold threads inside each. The scores
    # do not depend on the thread count.
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "3")
    clean_jobs, trial_jobs = make_jobs(master_seed, args.repeats)
    commit, changes = _git("rev-parse", "HEAD"), _git("status", "--short").splitlines()
    started = datetime.now(timezone.utc)
    clock = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(run_trial, [*clean_jobs, *trial_jobs]))
    clean, trials = results[: len(clean_jobs)], results[len(clean_jobs) :]

    report = {
        "master_seed": master_seed,
        "started_utc": started.isoformat(timespec="seconds"),
        "seconds": time.perf_counter() - clock,
        "git_commit": commit,
        "uncommitted_changes": changes,
        "settings": {
            "repeats": args.repeats,
            "max_p_value": MAX_P_VALUE,
            "min_abs_delta": MIN_ABS_DELTA,
            "oracle_min_delta": ORACLE_MIN_DELTA,
            "oracle_max_p": ORACLE_MAX_P,
            "kfold_max_rows": KFOLD_MAX_ROWS,
        },
        "library_versions": library_versions(),
        "caveat": CAVEAT,
        "summary": summarise(clean, trials),
        "clean": clean,
        "trials": trials,
    }
    out = ROOT / "results" / f"acceptance_{started:%Y%m%d_%H%M%S}_{master_seed}.json"
    out.parent.mkdir(exist_ok=True)

    def number(value: Any) -> Any:
        return value.item()  # numpy scalars; anything else should fail loudly

    out.write_text(json.dumps(report, indent=2, allow_nan=False, default=number), encoding="utf-8")
    text = markdown(json.loads(out.read_text(encoding="utf-8")))
    out.with_suffix(".md").write_text(text, encoding="utf-8")
    print(text)
    print(f"{report['seconds']:.0f}s. Saved {out.relative_to(ROOT)} and {out.with_suffix('.md').name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

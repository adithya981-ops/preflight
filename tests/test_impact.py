"""The measurement loop: pairing, the two gates, fit counts and held-out safety."""

import numpy as np
import pytest
from scipy.stats import ttest_rel
from helpers import clean, context
from injectors import inject_contamination, inject_duplicates, inject_imbalance, inject_leak

from preflight import modeling, splitting
from preflight.checks.base import Fix
from preflight.impact import ScopeViolation, compare, measure_findings, measure_fix
from preflight.modeling import Evaluation, FoldScore
from preflight.registry import run_checks

DROP = Fix("drop_column", "column", {"column": "a"})
WEIGHT = Fix("class_weight", "model_param", {"class_weight": "balanced"})


def evaluation(scores, mode="kfold_5"):
    folds = tuple(FoldScore({"roc_auc": s, "accuracy": 0.5}, None, 80, 20) for s in scores)
    return Evaluation("binary", mode, "roc_auc", folds, 0.0)


def test_delta_is_the_mean_of_paired_differences():
    before, after = [0.9, 0.8, 0.7, 0.85, 0.75], [0.8, 0.72, 0.58, 0.76, 0.64]
    m = compare(evaluation(before), evaluation(after), DROP)
    diffs = [b - a for a, b in zip(before, after)]
    assert m["fold_deltas"] == diffs
    assert m["delta"] == pytest.approx(np.mean(diffs))
    assert m["delta_sd"] == pytest.approx(np.std(diffs, ddof=1))
    assert m["delta_range"] == [min(diffs), max(diffs)]
    # Folds differ far more than the effect does; only pairing can reveal it.
    assert m["delta_sd"] < abs(m["delta"]) and m["status"] == "measured"
    assert m["passes_statistical_gate"] and m["passes_practical_gate"]
    assert m["p_value"] == pytest.approx(ttest_rel(after, before).pvalue)


def shifted(deltas):
    return compare(evaluation([0.8] * 5), evaluation([0.8 + d for d in deltas]), DROP)


def test_each_gate_sets_its_own_status():
    # large but inconsistent: fails the statistical gate
    noise = shifted([0.09, -0.05, 0.06, -0.03, 0.02])
    assert (noise["status"], noise["passes_statistical_gate"], noise["passes_practical_gate"]) == ("noise", False, True)
    # consistent but tiny: fails only the practical gate
    small = shifted([0.0010, 0.0012, 0.0011, 0.0009, 0.0010])
    assert (small["status"], small["passes_statistical_gate"], small["passes_practical_gate"]) == ("negligible", True, False)
    assert "too small to matter" in small["reading"] and "consistent across folds" in small["reading"]
    # tiny and inconsistent is noise: the statistical gate comes first
    assert shifted([0.001, -0.001, 0.002, -0.002, 0.0005])["status"] == "noise"
    # consistent and large enough
    assert shifted([0.006, 0.007, 0.006, 0.0065, 0.0062])["status"] == "measured"
    # mean above its spread, which the old rule ranked, but p is above 0.05
    weak = shifted([0.02, 0.001, 0.015, 0.0, 0.012])
    assert abs(weak["delta"]) > weak["delta_sd"] and weak["p_value"] > 0.05 and weak["status"] == "noise"


def test_single_split_has_only_the_practical_gate():
    def one(delta):
        return compare(evaluation([0.8], "single_split"), evaluation([0.8 + delta], "single_split"), DROP)

    assert [one(d)["status"] for d in (0.02, 0.004, 0.0)] == ["measured", "negligible", "negligible"]
    assert "p_value" not in one(0.02) and "consistent" not in one(0.004)["reading"]


def test_noise_wording_and_zero_change():
    noisy = compare(evaluation([0.8] * 5), evaluation([0.85, 0.75, 0.82, 0.79, 0.8]), DROP)
    assert noisy["status"] == "noise"
    assert "cannot call it real" in noisy["reading"]
    same = compare(evaluation([0.8] * 5), evaluation([0.8] * 5), DROP)
    assert same["p_value"] is None
    assert same["status"] == "noise" and "no measurable cost" in same["reading"]


def test_folds_with_an_undefined_metric_are_left_out_of_both_means():
    m = compare(evaluation([0.9, None, 0.8, 0.7, 0.6]), evaluation([0.8, 0.1, 0.7, 0.6, None]), DROP)
    assert m["fold_deltas"][1] is None and m["fold_deltas"][4] is None
    assert m["reference_score"] == pytest.approx(0.8) and m["variant_score"] == pytest.approx(0.7)
    skipped = compare(evaluation([None] * 4 + [0.5]), evaluation([0.5] * 5), DROP)
    assert (skipped["status"], skipped["reason"]) == ("skipped", "metric_undefined")
    assert "delta" not in skipped


def test_reference_is_fit_once_per_fold_and_reused(monkeypatch):
    fits = []
    original = modeling.LGBMClassifier.fit
    monkeypatch.setattr(modeling.LGBMClassifier, "fit", lambda self, *a, **k: fits.append(1) or original(self, *a, **k))
    df, _ = inject_leak(clean(), np.random.default_rng(0))
    df, _ = inject_duplicates(df, np.random.default_rng(0))
    ctx = context(df)
    findings = measure_findings(ctx, run_checks(ctx).findings)
    assert len(findings) >= 2
    assert ctx.reference_fits == 5
    assert ctx.variant_fits == 5 * len(findings)
    assert len(fits) == 5 * (1 + len(findings))  # counted at LightGBM itself


def test_repeated_reference_fits_are_caught():
    ctx = context(inject_leak(clean(), np.random.default_rng(0))[0])
    findings = run_checks(ctx).findings
    ctx.reference_fits += 5
    with pytest.raises(RuntimeError, match="reference was fit"):
        measure_findings(ctx, findings)


def test_every_fix_is_scored_on_the_untouched_held_out_rows(monkeypatch):
    scored = []
    original = modeling.accuracy_score
    monkeypatch.setattr(modeling, "accuracy_score", lambda y, p: scored.append(y.tobytes()) or original(y, p))
    df = clean()
    df, _ = inject_contamination(df, np.random.default_rng(1), context(df).split.folds)
    df = df.assign(k=1)
    df.loc[1] = df.loc[0]
    ctx = context(df)
    findings = measure_findings(ctx, run_checks(ctx).findings)
    assert {f.proposed_fix.scope for f in findings} == {"row_removal", "column"}
    measure_fix(ctx, WEIGHT)
    expected = {modeling.encode_target(ctx.y, ctx.task)[0][f.test].tobytes() for f in ctx.split.folds}
    assert set(scored) == expected
    assert len(scored) == 5 * (2 + len(findings))


def test_a_scope_violation_stops_the_audit(monkeypatch):
    from preflight import impact

    def rogue(data, fix):
        return modeling.FoldData(data.X_train, data.y_train, data.X_test.iloc[1:])

    monkeypatch.setattr(impact, "apply_fix", rogue)
    with pytest.raises(ScopeViolation):
        measure_fix(context(clean()), DROP)


def test_parallel_and_serial_scores_are_identical(monkeypatch):
    ctx = context(clean())
    parallel = measure_fix(ctx, DROP)["fold_deltas"]
    monkeypatch.setattr(modeling, "N_JOBS", 1)
    assert measure_fix(context(clean()), DROP)["fold_deltas"] == parallel


def test_imbalance_fix_is_judged_on_macro_f1():
    df, _ = inject_imbalance(clean(n=1200), np.random.default_rng(0))
    ctx = context(df)
    (finding,) = measure_findings(ctx, run_checks(ctx).findings)
    m = finding.measurement
    assert m["metric"] == "macro_f1" and "macro-F1" in m["reading"]
    assert m["reference_score"] == ctx.reference.mean("macro_f1")
    assert set(m["also_reported"]) == {"accuracy", "roc_auc"}
    assert measure_fix(ctx, DROP)["metric"] == "roc_auc"


def test_unknown_metric_is_an_error_not_a_skip():
    with pytest.raises(KeyError):
        measure_fix(context(clean()), Fix("drop_column", "column", {"column": "a"}, metric="nope"))


def test_single_split_reports_no_spread(monkeypatch):
    monkeypatch.setattr(splitting, "KFOLD_MAX_ROWS", 1000)
    m = measure_fix(context(clean(n=1004)), DROP)
    assert m["mode"] == "single_split" and m["status"] == "measured"
    assert not {"delta_sd", "delta_range", "fold_deltas", "p_value", "passes_statistical_gate"} & set(m)
    assert "single split, no spread" in m["reading"]

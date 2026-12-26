"""The interface: rendering, fix code, fault injection and the page flow."""

import io
import re
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from helpers import clean
from streamlit.testing.v1 import AppTest

from app import style
from app.components import delta_chart, fix_code, headline, measured_findings, receipt_line, signed, tone
from app.faults import FAULTS, available_faults, describe, inject_fault
from preflight.audit import run_audit
from preflight.checks.base import Fix
from preflight.context import build_context
from preflight.fixes import apply_fix
from preflight.io_load import load_csv_bytes
from preflight.modeling import FoldData
from preflight.registry import run_checks

ROOT = Path(__file__).parent.parent
APP = str(ROOT / "app" / "streamlit_app.py")
DEDUPE = Fix("dedupe", "row_removal", {})
CONTAMINATED = Fix("drop_contaminated_training_rows", "row_removal", {})


def csv(df):
    return df.to_csv(index=False).encode()


@pytest.fixture(scope="module")
def report():
    df = clean()
    return run_audit(csv(df.assign(z=df["y"] * 2.5, k=1)), "y")


def page(**state):
    app = AppTest.from_file(APP, default_timeout=60)
    for key, value in state.items():
        app.session_state[key] = value
    return app.run()


def html(app):
    return " ".join(e.proto.body for e in app.get("html"))


@pytest.mark.parametrize("fix", [DEDUPE, CONTAMINATED, Fix("combined", "row_removal", {"fixes": [DEDUPE, CONTAMINATED]})])
def test_row_fix_code_does_what_the_engine_does(fix):
    train = pd.DataFrame({"a": [1, 1, 2, 3, 1], "b": [5.0, 5.0, None, 7.0, 5.0], "y": [0, 0, 1, 1, 1]})
    test = pd.DataFrame({"a": [2, 9], "b": [None, 1.0], "y": [0, 1]})
    features = ["a", "b"]
    scope = {"pd": pd, "train": train, "test": test, "features": features}
    exec(fix_code(fix), scope)
    engine = apply_fix(FoldData(train[features], train["y"].to_numpy(), test[features]), fix)
    assert list(scope["train"].index) == list(engine.X_train.index)


def test_column_fix_code_handles_awkward_names():
    name = "it's a \"column\""
    scope = {"df": pd.DataFrame({name: [1], "b": [2]})}
    exec(fix_code(Fix("drop_column", "column", {"column": name})), scope)
    assert list(scope["df"].columns) == ["b"]


def test_tone_and_headline(report):
    top = report.ranking.ranked[0]
    assert tone(top) == "negative" and tone(report.ranking.noise[0]) == "noise"
    assert tone(replace(top, measurement={**top.measurement, "delta": 0.2})) == "positive"
    assert headline(report) == f"1 finding above the noise floor. The largest changes the score by {abs(top.measurement['delta']):.4f} ROC-AUC."
    assert signed(-0.12345) == "\u22120.1235"
    assert headline(run_audit(csv(clean()), "y")) == "0 findings above the noise floor."


def test_chart_holds_every_measured_finding(report):
    spec = delta_chart(measured_findings(report)).to_dict()
    assert spec["config"]["axis"]["grid"] is False
    rows = next(v for v in [spec["layer"][0]["data"]["values"]])
    assert [r["delta"] for r in rows] == [f.measurement["delta"] for f in measured_findings(report)]


def test_report_page_shows_the_engine_numbers(report):
    app = page(screen="report", report=report, drawn=None, log=[], original=b"", raw=b"", target="y", task=None)
    assert not app.exception
    body, top = html(app), report.ranking.ranked[0]
    assert signed(top.measurement["delta"]) in body and f"\u00b1{top.measurement['delta_sd']:.4f}" in body
    assert "mean of 5 paired folds" in body and "available before prediction time" in body
    assert receipt_line(report.receipt) in body
    assert [b.label for b in app.button] == ["Inject", "Re-run", "New dataset"]
    assert app.selectbox(key="fault_choice").options == list(FAULTS) and app.selectbox(key="fault_choice").value == "Leak"
    assert "Detected, not distinguishable from noise (1)" in [e.label for e in app.expander]


def test_column_names_are_escaped():
    df = clean()
    app = page(
        screen="report", report=run_audit(csv(df.assign(**{"<img src=x>": df["y"]})), "y"),
        drawn=None, log=[], original=b"", raw=b"", target="y", task=None,
    )
    assert "&lt;img src=x&gt;" in html(app) and "<img" not in html(app)


def test_run_then_inject_then_rerun():
    raw = csv(clean())
    app = page(screen="running", fault=None, original=raw, raw=raw, target="y", task=None, drawn=None)
    assert not app.exception and app.session_state.screen == "report"
    assert [n for n, _ in app.session_state.log][:4] == ["PROFILING", "SPLITTING", "REFERENCE MODEL", "CHECKS"]
    app.selectbox(key="fault_choice").select("Contamination")
    app.button(key="inject").click().run()
    assert app.session_state.drawn["fault"] == "Contamination"
    assert app.selectbox(key="fault_choice").value == "Contamination"  # the choice survives the run
    assert not app.exception and app.session_state.raw != raw and app.session_state.original == raw
    assert f"seed={app.session_state.drawn['seed']}" in html(app)

    def comparable(r):
        return [[f.id, f.measurement.get("fold_deltas")] for f in measured_findings(r)]

    before = app.session_state.report
    app.button(key="rerun").click().run()
    assert app.session_state.report is not before
    assert comparable(app.session_state.report) == comparable(before)


def test_new_dataset_clears_everything(report):
    app = page(screen="report", report=report, drawn=None, log=[], original=b"x", raw=b"x", target="y", task=None)
    app.button(key="new").click().run()
    assert not app.exception and "pf-title" in html(app) and "pf-receipt" not in html(app)
    for key in ("report", "raw", "original", "target", "log"):
        assert key not in app.session_state


def test_rejected_data_returns_to_upload_with_the_reason():
    raw = csv(clean().head(20))
    app = page(screen="running", fault=None, original=raw, raw=raw, target="y", task=None, drawn=None)
    assert app.session_state.screen == "upload" and "at least 50" in html(app)


@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_faults_are_random_and_keep_the_upload_usable(task, fault):
    df = clean(task).rename(columns={"y": "Outcome", "a": "y"})  # another column is called y
    df = df.assign(flag=df["y"] > 0, whole=range(len(df)), text=df["c"].where(df["b"] > -1))  # mixed types and nulls
    if task != "regression":
        df["Outcome"] = df["Outcome"].map({0: "low", 1: "mid", 2: "top"})
    raw = csv(df)
    if fault not in available_faults(task):
        assert (task, fault) == ("regression", "Imbalance")
        with pytest.raises(ValueError):
            inject_fault(raw, "Outcome", fault)
        return
    seen = []
    for seed in (1, 2):
        out, d = inject_fault(raw, "Outcome", fault, seed=seed)
        assert out == inject_fault(raw, "Outcome", fault, seed=seed)[0] and out != raw
        after = pd.read_csv(io.BytesIO(out))
        assert set(df.columns) <= set(after.columns) and after.shape[1] - df.shape[1] == (fault == "Leak")
        assert set(after["Outcome"]) <= set(df["Outcome"])
        assert d["fault"] == fault and str(seed) in describe(d) and len(describe(d)) < 200
        seen.append({k: v for k, v in d.items() if k != "seed"})
    assert seen[0] != seen[1]
    assert inject_fault(raw, "Outcome", fault)[1]["seed"] != inject_fault(raw, "Outcome", fault)[1]["seed"]
    check = {"Leak": "dominant_feature", "Duplicates": "duplicate_rows", "Contamination": "train_test_contamination", "Imbalance": "class_imbalance"}
    assert check[fault] in {f.check for f in run_checks(build_context(load_csv_bytes(out), "Outcome")).findings}


def test_only_palette_colours_and_no_emoji():
    palette = {v for k, v in vars(style).items() if k.isupper() and k != "CSS"}
    sources = [*(ROOT / "app").glob("*.py"), ROOT / ".streamlit" / "config.toml"]
    text = "".join(p.read_text(encoding="utf-8") for p in sources)
    assert set(re.findall(r"#[0-9A-Fa-f]{6}\b", text)) == palette and len(palette) == 9
    assert "gradient" not in text and not re.search("[\u2600-\u27bf\U0001f000-\U0001faff]", text)

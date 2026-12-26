"""Pieces of the report. Each renders engine objects and never sees the data."""

from __future__ import annotations

import hashlib
import json
from html import escape
from typing import Any

import altair as alt
import streamlit as st

from app import style
from preflight.audit import AuditReport
from preflight.checks.base import Finding, Fix
from preflight.modeling import METRIC_LABELS

TONE_COLORS = {"negative": style.NEGATIVE, "positive": style.POSITIVE, "noise": style.NOISE}
_HASH = "pd.util.hash_pandas_object({}[features], index=False)"
_DROP_CONTAMINATED = f"train = train[~{_HASH.format('train')}.isin({_HASH.format('test')})]"


def fix_code(fix: Fix) -> str:
    """The one line of pandas or LightGBM that applies a fix."""
    if fix.kind == "drop_column":
        return f"df = df.drop(columns=[{fix.args['column']!r}])"
    if fix.kind == "dedupe":
        return "train = train.drop_duplicates()"
    if fix.kind == "drop_contaminated_training_rows":
        return _DROP_CONTAMINATED
    if fix.kind == "class_weight":
        return f"model = LGBMClassifier(class_weight={fix.args['class_weight']!r})"
    if fix.kind == "combined":
        return "; ".join(fix_code(f) for f in fix.args["fixes"])
    raise ValueError(f"no code for fix kind {fix.kind!r}")


def signed(value: float) -> str:
    """Four decimals with an explicit sign and a true minus."""
    return f"{value:+.4f}".replace("-", "\u2212")


def tone(finding: Finding) -> str:
    """Direction of a ranked finding; anything unranked is noise-coloured."""
    m = finding.measurement or {}
    if m.get("status") != "measured":
        return "noise"
    return "negative" if m["delta"] < 0 else "positive"


def check_label(finding: Finding) -> str:
    return finding.check.replace("_", " ").replace("+", " + ")


def _metric_line(m: dict[str, Any]) -> str:
    if "fold_deltas" not in m:
        return f"{METRIC_LABELS[m['metric']]} \u00b7 single split, no spread"
    folds = sum(d is not None for d in m["fold_deltas"])
    return f"{METRIC_LABELS[m['metric']]} \u00b7 mean of {folds} paired folds"


def render_finding(finding: Finding) -> None:
    """Render one card. The bar scale is the report's, kept in session state."""
    m = finding.measurement or {}
    color = tone(finding)
    parts = [
        f'<div class="pf-row"><span class="pf-label">{escape(check_label(finding))}</span>'
        f'<span class="pf-column">{escape(finding.column or "")}</span></div>'
    ]
    if "delta" in m:
        sd = f' <span class="sd">\u00b1{m["delta_sd"]:.4f}</span>' if "delta_sd" in m else ""
        largest = st.session_state.get("largest_delta") or 0
        width = 100 * abs(m["delta"]) / largest if largest else 0
        parts += [
            f'<div class="pf-delta pf-{color}">{signed(m["delta"])}{sd}</div>',
            f'<div class="pf-muted">{escape(_metric_line(m))}</div>',
            f'<div class="pf-track"><div class="pf-fill pf-{color}" style="width:{width:.2f}%"></div></div>',
        ]
    readings = [m.get("reading") or m.get("detail"), finding.reading]
    parts += [f"<div>{escape(text)}</div>" for text in readings if text]

    key = hashlib.sha1(finding.id.encode()).hexdigest()[:10]
    with st.container(key=f"card-{color}-{key}"):
        st.html(f'<div class="pf-card">{"".join(parts)}</div>')
        # No language: syntax colours would fall outside the palette.
        st.code(fix_code(finding.proposed_fix), language=None, wrap_lines=True)
        with st.expander("Evidence and provenance"):
            d = finding.to_dict()
            details = {k: d[k] for k in ("title", "statistic", "evidence", "measurement", "provenance")}
            st.code(json.dumps(details, indent=2, ensure_ascii=False), language=None, height=360)


def headline(report: AuditReport) -> str:
    """The sentence at the top of the report."""
    ranked = report.ranking.ranked
    text = f"{len(ranked)} finding{'' if len(ranked) == 1 else 's'} above the noise floor."
    if ranked:
        m = ranked[0].measurement
        text += f" The largest changes the score by {abs(m['delta']):.4f} {METRIC_LABELS[m['metric']]}."
    return text


def measured_findings(report: AuditReport) -> list[Finding]:
    """Every finding that has a delta, in report order."""
    r = report.ranking
    return [f for f in (*r.ranked, *r.negligible, *r.noise) if "delta" in (f.measurement or {})]


def delta_chart(findings: list[Finding]) -> alt.LayerChart:
    """All findings on one scale, with the range across folds as whiskers."""
    rows = []
    for f in findings:
        m = f.measurement
        low, high = m.get("delta_range", (None, None))
        rows.append(
            {
                "id": f.id,
                "label": check_label(f) + (f" \u00b7 {f.column}" if f.column else ""),
                "delta": m["delta"],
                "low": low,
                "high": high,
                "metric": METRIC_LABELS[m["metric"]],
                "status": m["status"],
                "color": TONE_COLORS[tone(f)],
            }
        )
    labels = {r["id"]: r["label"] for r in rows}
    # Vega takes the lookup as an expression, so ids stay unique and labels readable.
    axis_y = alt.Axis(title=None, labelExpr=f"({json.dumps(labels)})[datum.value]", labelLimit=300, ticks=False, domain=False)
    axis_x = alt.Axis(title="Change in score with the fix applied. Whiskers: range across folds.", format="+.3~r", tickCount=6, domain=False)
    y = alt.Y("id:N", sort=None, axis=axis_y)
    tooltip = [
        alt.Tooltip("label:N", title="Finding"),
        alt.Tooltip("delta:Q", title="Change", format="+.4f"),
        alt.Tooltip("low:Q", title="Lowest fold", format="+.4f"),
        alt.Tooltip("high:Q", title="Highest fold", format="+.4f"),
        alt.Tooltip("metric:N", title="Metric"),
        alt.Tooltip("status:N", title="Status"),
    ]
    base = alt.Chart(alt.Data(values=rows))
    bars = base.mark_bar(size=12, cornerRadiusEnd=4).encode(
        x=alt.X("delta:Q", axis=axis_x), y=y, color=alt.Color("color:N", scale=None), tooltip=tooltip
    )
    zero = alt.Chart(alt.Data(values=[{"zero": 0}])).mark_rule(color=style.MUTED, strokeWidth=1).encode(x="zero:Q")
    whiskers = (
        base.transform_filter("isValid(datum.low)")
        .mark_rule(color=style.TEXT, strokeWidth=1.5)
        .encode(x="low:Q", x2="high:Q", y=y, tooltip=tooltip)
    )
    return (
        alt.layer(bars, whiskers, zero)
        .properties(height=alt.Step(28), width="container")
        .configure(background=style.CANVAS)
        .configure_view(stroke=None)
        .configure_axis(
            grid=False, labelColor=style.MUTED, titleColor=style.MUTED, tickColor=style.BORDER,
            labelFontSize=11, titleFontSize=11, titleFontWeight=400,
        )
    )


def receipt_line(receipt: dict[str, Any]) -> str:
    """The whole receipt on one line."""
    versions = " ".join(f"{k} {v}" for k, v in receipt["library_versions"].items())
    parts = [
        f"sha256 {receipt['sha256'][:12]}",
        f"{receipt['rows_used']} \u00d7 {receipt['columns']}",
        f"seed {receipt['seed']}",
        receipt["split_mode"],
        f"{receipt['model_fits']['total']} fits",
        f"{receipt['seconds']:.1f}s",
        versions,
    ]
    return " \u00b7 ".join(parts)

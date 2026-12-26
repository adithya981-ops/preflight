"""PreFlight's interface. Run with: python -m streamlit run app/streamlit_app.py"""

from __future__ import annotations

import json
import sys
import time
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for folder in (ROOT, ROOT / "tests"):  # tests/ holds the fault injectors
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import streamlit as st

from app.components import delta_chart, headline, measured_findings, receipt_line, render_finding
from app.faults import available_faults, describe, inject_fault
from app.style import CSS
from preflight.audit import AuditReport, run_audit
from preflight.errors import DatasetRejected
from preflight.io_load import load_csv_bytes
from preflight.profile import TASKS, infer_task

TASK_NAMES = {"binary": "Binary classification", "multiclass": "Multiclass classification", "regression": "Regression"}
state = st.session_state


class StageLog:
    """A log with one line per stage. A line gains its time when it completes."""

    def __init__(self) -> None:
        self.done: list[tuple[str, float]] = []
        self.active: str | None = None
        self.started = 0.0
        self.slot = st.empty()

    def stage(self, name: str) -> None:
        self.finish()
        self.active, self.started = name, time.perf_counter()
        self._draw()

    def finish(self) -> None:
        if self.active is not None:
            self.done.append((self.active, time.perf_counter() - self.started))
            self.active = None
            self._draw()

    def _draw(self) -> None:
        self.slot.html(log_html(self.done, self.active))


def log_html(done: list[tuple[str, float]], active: str | None = None, drawn: str | None = None) -> str:
    lines = [f"{escape(name):<28}{seconds:>8.2f}s" for name, seconds in done]
    if active:
        lines.append(f'<span class="active">{escape(active)}</span>')
    if drawn:
        lines.append(f'<span class="drawn">{escape(drawn)}</span>')
    return f'<div class="pf-log">{chr(10).join(lines)}</div>'


def start_run(inject: bool = False) -> None:
    # The dropdown's own state is dropped while it is off screen, so keep a copy.
    state.fault = state.fault_choice if inject else None
    state.last_fault = state.fault or state.get("last_fault")
    state.screen = "running"


def new_dataset() -> None:
    """Forget everything. A new uploader key makes the browser drop the old file."""
    upload = state.get("upload_number", 0) + 1
    state.clear()
    state.upload_number = upload


def show_upload() -> None:
    with st.container(key="upload"):
        st.html('<div class="pf-title">PreFlight</div>')
        st.html('<div class="pf-muted">Find what is wrong with a dataset, and measure what each problem costs.</div>')
        file = st.file_uploader("Dataset (CSV)", type="csv", key=f"file-{state.get('upload_number', 0)}")
        if file is None:
            _show_error()
            return
        if state.get("file_id") != file.file_id:
            state.error = None
            try:
                loaded = load_csv_bytes(file.getvalue())
            except DatasetRejected as exc:
                st.html(f"<div>{escape(str(exc))}</div>")
                return
            state.file_id, state.loaded = file.file_id, loaded

        columns = [str(c) for c in state.loaded.df.columns]
        target = st.selectbox("Target column", columns, index=None, placeholder="Choose the column to predict")
        if target is None:
            _show_error()
            return
        try:
            inferred = infer_task(state.loaded.df[target])
        except DatasetRejected as exc:
            st.html(f"<div>{escape(str(exc))}</div>")
            return
        e = inferred.evidence
        st.html(
            f'<div class="pf-label">Inferred task</div><div>{TASK_NAMES[inferred.task]}</div>'
            f'<div class="pf-evidence">{e["distinct"]} distinct values \u00b7 dtype {escape(e["dtype"])}</div>'
        )
        choice = st.selectbox(
            "Override task", [None, *TASKS], format_func=lambda t: "Use the inferred task" if t is None else TASK_NAMES[t]
        )
        _show_error()
        if st.button("Run", type="primary", width="stretch"):
            state.original = state.raw = state.loaded.raw
            state.target, state.task, state.drawn, state.error = target, choice, None, None
            start_run()
            st.rerun()


def _show_error() -> None:
    if state.get("error"):
        st.html(f"<div>{escape(state.error)}</div>")


def show_running() -> None:
    log = StageLog()
    try:
        if state.fault:
            # Always corrupt the original upload, so faults do not pile up.
            state.raw, state.drawn = inject_fault(state.original, state.target, state.fault, state.task)
        state.report = run_audit(state.raw, state.target, state.task, log.stage)
    except DatasetRejected as exc:
        state.error, state.screen, state.file_id = str(exc), "upload", None
        st.rerun()
    log.finish()
    state.log = log.done
    state.screen = "report"
    st.rerun()


def show_report(report: AuditReport) -> None:
    with st.container(key="controls", horizontal=True, horizontal_alignment="right"):
        faults = available_faults(report.receipt["task"])
        last = state.get("last_fault")
        st.selectbox(
            "Fault type", faults, index=faults.index(last) if last in faults else 0,
            key="fault_choice", label_visibility="collapsed", width=160,
        )
        st.button("Inject", key="inject", on_click=start_run, args=(True,))
        st.button("Re-run", key="rerun", on_click=start_run)
        payload = json.dumps(report.to_dict(), indent=2, allow_nan=False)
        st.download_button("Download JSON", payload, "preflight_report.json", "application/json", on_click="ignore")
        st.button("New dataset", key="new", on_click=new_dataset)
    if state.drawn:
        st.html(log_html(state.log, drawn=describe(state.drawn)))

    findings = measured_findings(report)
    state.largest_delta = max((abs(f.measurement["delta"]) for f in findings), default=0)
    st.html(f'<div class="pf-headline">{escape(headline(report))}</div>')
    if findings:
        st.altair_chart(delta_chart(findings), theme=None, width="stretch")
    for finding in report.ranking.ranked:
        render_finding(finding)
    for heading, group in (
        ("Detected, not distinguishable from noise", report.ranking.noise),
        ("Detected, below practical significance", report.ranking.negligible),
        ("Detected, not measured", report.ranking.unmeasured),
    ):
        if group:
            with st.expander(f"{heading} ({len(group)})"):
                for finding in group:
                    render_finding(finding)

    remarks = [*report.receipt["notes"], *(f"Check skipped: {s.check}. {s.detail}" for s in report.skipped)]
    if remarks:
        st.html("".join(f'<div class="pf-evidence">{escape(r)}</div>' for r in remarks))
    st.html(f'<div class="pf-receipt">{escape(receipt_line(report.receipt))}</div>')


st.set_page_config(page_title="PreFlight", layout="centered")
st.markdown(CSS, unsafe_allow_html=True)
screen = state.get("screen", "upload")
root = st.empty()
if screen == "running":
    # Clear the old report now, not when the audit ends. Streamlit drops an empty
    # that is overwritten before it is sent, so give it time to go out.
    root.empty()
    time.sleep(0.2)
with root.container(key=f"screen-{screen}"):
    if screen == "running":
        show_running()
    elif screen == "report":
        show_report(state.report)
    else:
        show_upload()

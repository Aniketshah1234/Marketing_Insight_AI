"""Executive report generation and PDF export."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.llm import is_configured, polish_report
from utils.loader import persist_to_duckdb
from utils.report_generator import build_executive_report, report_to_pdf
from utils.ui import empty_state, page_header


def render(data: pd.DataFrame, full_data: pd.DataFrame) -> None:
    page_header("Executive Business Report", "Board-ready narrative, generated from current filters and exportable as PDF")
    if empty_state(data):
        return
    c1, c2 = st.columns([1, 2])
    use_ai = c1.toggle("Polish narrative with Groq", value=False, disabled=not is_configured())
    if not is_configured():
        c2.caption("Groq is not configured; the deterministic report remains fully available.")
    if st.button("Generate executive report", type="primary"):
        with st.spinner("Computing report evidence…"):
            base = build_executive_report(data)
            result = polish_report(data, base) if use_ai else None
            st.session_state.executive_report = result.text if result else base
            st.session_state.report_pdf = report_to_pdf(
                st.session_state.executive_report,
                st.session_state.get("data_source", "Active dataset"),
            )
    if "executive_report" not in st.session_state:
        st.caption("Generate a report to preview its analysis and enable downloads.")
        return
    st.markdown(st.session_state.executive_report)
    left, middle, right = st.columns(3)
    left.download_button("Download PDF", st.session_state.report_pdf, "marketing_insight_report.pdf", "application/pdf", use_container_width=True)
    middle.download_button("Download Markdown", st.session_state.executive_report, "marketing_insight_report.md", "text/markdown", use_container_width=True)
    if right.button("Save active data to DuckDB", use_container_width=True):
        try:
            path = persist_to_duckdb(data)
            st.success(f"Saved to {path.name}")
        except Exception as exc:
            st.error(f"Could not save database: {exc}")


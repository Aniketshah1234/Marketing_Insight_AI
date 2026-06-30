"""Shared Streamlit UI components."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.loader import demo_data, load_csv


def apply_theme() -> None:
    st.markdown("""
    <style>
    .stApp { background: radial-gradient(circle at 90% 0%, rgba(124,92,252,.11), transparent 30%); }
    [data-testid="stMetric"] { background: rgba(124,92,252,.08); border: 1px solid rgba(124,92,252,.2); padding: 18px; border-radius: 16px; }
    [data-testid="stMetricValue"] { font-weight: 750; }
    .block-container { max-width: 1500px; padding-top: 2rem; }
    .insight-card { padding: 1rem 1.15rem; border-radius: 14px; border-left: 4px solid #7C5CFC; background: rgba(124,92,252,.08); margin-bottom: .7rem; }
    </style>
    """, unsafe_allow_html=True)


def page_header(title: str, subtitle: str) -> None:
    st.title(title)
    st.caption(subtitle)


def render_data_source() -> pd.DataFrame:
    from utils.loader import get_active_data
    data = get_active_data()
    st.markdown("#### Data source")
    upload = st.file_uploader("Upload customer CSV", type=["csv"], label_visibility="collapsed")
    if upload is not None:
        signature = (upload.name, upload.size)
        if st.session_state.get("upload_signature") != signature:
            try:
                st.session_state.active_data = load_csv(upload)
                st.session_state.data_source = upload.name
                st.session_state.upload_signature = signature
                st.rerun()
            except Exception as exc:
                st.error(f"Could not load CSV: {exc}")
    c1, c2 = st.columns(2)
    if c1.button("Use demo", use_container_width=True):
        st.session_state.active_data = demo_data()
        st.session_state.data_source = "Built-in demo data"
        st.session_state.pop("upload_signature", None)
        st.rerun()
    c2.download_button(
        "Download",
        data.to_csv(index=False).encode("utf-8"),
        "active_customer_data.csv",
        "text/csv",
        use_container_width=True,
    )
    st.caption(f"Active: {st.session_state.get('data_source', 'Dataset')}")
    return data


def render_filters(data: pd.DataFrame) -> pd.DataFrame:
    st.markdown("#### Filters")
    result = data.copy()
    dimensions = [
        ("gender", "Gender"), ("category", "Category"), ("season", "Season"),
        ("location", "Location"), ("subscription", "Subscription"),
        ("payment_method", "Payment"), ("shipping_type", "Shipping"),
        ("purchase_frequency", "Frequency"),
    ]
    with st.expander("Audience filters", expanded=False):
        for column, label in dimensions:
            options = sorted(data[column].dropna().astype(str).unique())
            chosen = st.multiselect(label, options, key=f"filter_{column}")
            if chosen:
                result = result[result[column].isin(chosen)]
        rating = st.slider("Minimum rating", 0.0, 5.0, 0.0, .1)
        result = result[result["rating"] >= rating]
    return result


def empty_state(data: pd.DataFrame) -> bool:
    if data.empty:
        st.warning("No customers match the current filter combination. Adjust the sidebar filters.")
        return True
    return False


"""Marketing Insight AI application entry point."""
from __future__ import annotations

import streamlit as st

from pages import campaign_generator, chatbot, dashboard, reports, segmentation
from utils.loader import get_active_data
from utils.ui import apply_theme, render_data_source, render_filters


st.set_page_config(
    page_title="Marketing Insight AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_theme()


PAGES = {
    "Dashboard": ("📊", dashboard.render),
    "Customer Segmentation": ("🧩", segmentation.render),
    "AI Marketing Assistant": ("✨", chatbot.render),
    "Campaign & Personas": ("🎯", campaign_generator.render),
    "Executive Reports": ("📄", reports.render),
}


def main() -> None:
    with st.sidebar:
        st.markdown("## Marketing Insight AI")
        st.caption("Customer intelligence, grounded in your data")
        page = st.radio(
            "Navigate",
            list(PAGES),
            format_func=lambda item: f"{PAGES[item][0]}  {item}",
            label_visibility="collapsed",
        )
        st.divider()
        data = render_data_source()
        st.divider()
        filtered = render_filters(data)
        st.caption(f"Showing {len(filtered):,} of {len(data):,} customers")

    _, renderer = PAGES[page]
    renderer(filtered, data)


if __name__ == "__main__":
    main()


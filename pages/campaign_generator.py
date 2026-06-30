"""Campaign and evidence-based persona generators."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.llm import generate_campaign, generate_persona, is_configured
from utils.segmentation import segment_customers
from utils.ui import empty_state, page_header


def render(data: pd.DataFrame, full_data: pd.DataFrame) -> None:
    page_header("Campaign & Persona Studio", "Turn observed customer patterns into testable creative briefs")
    if empty_state(data):
        return
    if not is_configured():
        st.info("Using evidence-based offline generation. Configure Groq to produce richer copy.")
    campaign_tab, persona_tab = st.tabs(["Campaign generator", "Persona generator"])
    with campaign_tab:
        left, right = st.columns([1, 1.5])
        with left:
            segment = st.selectbox("Customer segment", ["Premium Customers", "Loyal Customers", "Frequent Buyers", "Seasonal Buyers", "Discount Seekers"])
            category = st.selectbox("Category", sorted(data["category"].unique()))
            season = st.selectbox("Season", sorted(data["season"].unique()))
            discount = st.slider("Discount (%)", 0, 50, 10, 5)
            goal = st.selectbox("Campaign goal", ["Increase Revenue", "Improve Retention", "Increase Average Order Value", "Reactivate Customers", "Grow Category Adoption"])
            create = st.button("Generate campaign", type="primary", use_container_width=True)
        with right:
            if create:
                inputs = {"segment": segment, "category": category, "season": season, "discount": discount, "goal": goal}
                with st.spinner("Building a data-grounded campaign…"):
                    result = generate_campaign(data, inputs)
                st.session_state.generated_campaign = result.text
            if "generated_campaign" in st.session_state:
                st.markdown(st.session_state.generated_campaign)
                st.download_button("Download campaign brief", st.session_state.generated_campaign, "campaign_brief.md", "text/markdown")
            else:
                st.caption("Choose the audience and objective, then generate a complete cross-channel campaign brief.")
    with persona_tab:
        if len(data) < 2:
            st.warning("At least two customers are needed to generate segment personas.")
        else:
            with st.spinner("Profiling customer segments…"):
                segmented = segment_customers(data, min(5, len(data))).customers
            segment_name = st.selectbox("Segment to profile", sorted(segmented["segment"].unique()), key="persona_segment")
            subset = segmented[segmented["segment"] == segment_name]
            a, b, c = st.columns(3)
            a.metric("Customers", f"{len(subset):,}")
            b.metric("Average age", f"{subset['age'].mean():.1f}")
            c.metric("Average purchase", f"${subset['purchase_amount'].mean():.2f}")
            if st.button("Generate persona", type="primary"):
                with st.spinner("Turning aggregate evidence into a persona…"):
                    st.session_state.generated_persona = generate_persona(data, segment_name, subset).text
            if "generated_persona" in st.session_state:
                st.markdown(st.session_state.generated_persona)
                st.download_button("Download persona", st.session_state.generated_persona, "customer_persona.md", "text/markdown")


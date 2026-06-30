"""ML segmentation and promotion recommendation interface."""
from __future__ import annotations

import io

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from utils.analytics import promotion_summary
from utils.charts import COLORS, style
from utils.segmentation import FEATURES, segment_customers
from utils.ui import empty_state, page_header


@st.cache_resource(show_spinner=False)
def _segment(serialized_csv: str, clusters: int):
    frame = pd.read_json(io.StringIO(serialized_csv), orient="split")
    return segment_customers(frame, clusters)


def render(data: pd.DataFrame, full_data: pd.DataFrame) -> None:
    page_header("Customer Segmentation", "Behavioral clustering, interpretable profiles, and offer governance")
    if empty_state(data):
        return
    if len(data) < 2:
        st.warning("At least two customers are needed for clustering.")
        return
    max_clusters = min(7, len(data))
    clusters = st.slider("Number of clusters", 2, max_clusters, min(5, max_clusters), help="Five maps naturally to the named marketing segments; adjust to explore stability.")
    with st.spinner("Training segmentation model…"):
        result = _segment(data.to_json(orient="split"), clusters)

    tab1, tab2, tab3 = st.tabs(["Segment map", "Profiles", "Promotion engine"])
    with tab1:
        fig = px.scatter(
            result.customers, x="component_1", y="component_2", color="segment",
            hover_data=["customer_id", "age", "purchase_amount", "previous_purchases"],
            color_discrete_sequence=COLORS, title="Customer clusters (2D PCA projection)",
        )
        fig.update_xaxes(title="Behavior component 1")
        fig.update_yaxes(title="Behavior component 2")
        st.plotly_chart(style(fig, 520), use_container_width=True)
        st.caption("The projection is for visualization; K-means uses all standardized behavioral features.")
        summary = result.customers.groupby("segment", observed=True).agg(
            customers=("customer_id", "nunique"), revenue=("purchase_amount", "sum"),
            average_order=("purchase_amount", "mean"), average_history=("previous_purchases", "mean"),
        ).reset_index()
        st.dataframe(summary.style.format({"revenue": "${:,.2f}", "average_order": "${:,.2f}", "average_history": "{:.1f}"}), use_container_width=True, hide_index=True)
    with tab2:
        for _, row in result.profile.sort_values("revenue", ascending=False).iterrows():
            with st.container(border=True):
                st.subheader(str(row["segment"]))
                a, b, c = st.columns(3)
                a.metric("Customers", f"{int(row['customers']):,}")
                b.metric("Revenue", f"${row['revenue']:,.0f}")
                c.metric("Avg. purchase", f"${row['purchase_amount']:,.2f}")
                st.write(row["recommendation"])
        export = io.BytesIO()
        joblib.dump({"model": result.model, "features": FEATURES}, export)
        st.download_button("Download trained model", export.getvalue(), "customer_segmentation.joblib", "application/octet-stream")
    with tab3:
        promo = promotion_summary(data)
        for item in promo["recommendations"]:
            st.markdown(f'<div class="insight-card">{item}</div>', unsafe_allow_html=True)
        left, right = st.columns(2)
        with left:
            st.subheader("Promotion candidates")
            st.caption("Loyal/price-responsive customers selected by transparent percentile rules.")
            eligible = promo["eligible"][["customer_id", "category", "purchase_amount", "previous_purchases", "discount_applied"]]
            st.dataframe(eligible.head(100), use_container_width=True, hide_index=True)
            st.download_button("Download candidates", eligible.to_csv(index=False), "promotion_candidates.csv", "text/csv")
        with right:
            st.subheader("Protect margin")
            st.caption("Top-spend customers who bought without discounts; prefer access, service, or loyalty benefits.")
            protect = promo["protect_margin"][["customer_id", "category", "purchase_amount", "previous_purchases", "discount_applied"]]
            st.dataframe(protect.head(100), use_container_width=True, hide_index=True)
            st.download_button("Download margin list", protect.to_csv(index=False), "protect_margin.csv", "text/csv")

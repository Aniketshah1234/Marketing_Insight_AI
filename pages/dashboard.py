"""Executive analytics dashboard."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.analytics import deterministic_insights, kpis
from utils.charts import distribution_donut, revenue_bar
from utils.ui import empty_state, page_header


def render(data: pd.DataFrame, full_data: pd.DataFrame) -> None:
    page_header("Customer Intelligence Dashboard", "Live descriptive analytics for the active audience and filters")
    if empty_state(data):
        return
    stats = kpis(data)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Revenue", f"${stats['total_revenue']:,.0f}")
    c2.metric("Average Order Value", f"${stats['average_order_value']:,.2f}")
    c3.metric("Average Rating", f"{stats['average_rating']:.2f} / 5")
    c4.metric("Customers", f"{stats['total_customers']:,}")

    st.markdown("### Revenue performance")
    left, right = st.columns(2)
    left.plotly_chart(revenue_bar(data, "category", "Revenue by Category"), use_container_width=True)
    right.plotly_chart(revenue_bar(data, "season", "Revenue by Season"), use_container_width=True)
    left, right = st.columns(2)
    left.plotly_chart(revenue_bar(data, "gender", "Revenue by Gender"), use_container_width=True)
    right.plotly_chart(revenue_bar(data, "location", "Revenue by Location", top=12), use_container_width=True)

    st.markdown("### Customer behavior")
    for dimensions in [
        (("shipping_type", "Shipping Type"), ("payment_method", "Payment Method")),
        (("subscription", "Subscription Status"), ("discount_applied", "Discount Usage")),
    ]:
        left, right = st.columns(2)
        left.plotly_chart(distribution_donut(data, dimensions[0][0], dimensions[0][1]), use_container_width=True)
        right.plotly_chart(distribution_donut(data, dimensions[1][0], dimensions[1][1]), use_container_width=True)
    st.plotly_chart(revenue_bar(data, "purchase_frequency", "Revenue by Purchase Frequency"), use_container_width=True)

    st.markdown("### Decision signals")
    for insight in deterministic_insights(data):
        st.markdown(f'<div class="insight-card">{insight}</div>', unsafe_allow_html=True)

    with st.expander("View filtered customer data"):
        st.dataframe(data, use_container_width=True, hide_index=True)
        st.download_button("Download filtered CSV", data.to_csv(index=False), "filtered_customers.csv", "text/csv")


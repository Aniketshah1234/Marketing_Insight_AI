"""Reusable, deterministic marketing analytics."""
from __future__ import annotations

import json

import pandas as pd


def kpis(data: pd.DataFrame) -> dict[str, float | int]:
    return {
        "total_revenue": float(data["purchase_amount"].sum()),
        "average_order_value": float(data["purchase_amount"].mean()) if len(data) else 0.0,
        "average_rating": float(data["rating"].mean()) if len(data) else 0.0,
        "total_customers": int(data["customer_id"].nunique()),
    }


def grouped_metrics(data: pd.DataFrame, dimension: str) -> pd.DataFrame:
    return (
        data.groupby(dimension, observed=True)
        .agg(revenue=("purchase_amount", "sum"), customers=("customer_id", "nunique"), aov=("purchase_amount", "mean"))
        .reset_index()
        .sort_values("revenue", ascending=False)
    )


def dataset_context(data: pd.DataFrame) -> str:
    """Create compact computed evidence for grounded LLM prompts."""
    summary: dict[str, object] = {"kpis": kpis(data), "rows": len(data)}
    for dimension in ["category", "season", "gender", "location", "age_group", "payment_method", "shipping_type", "purchase_frequency"]:
        records = grouped_metrics(data, dimension).head(10).round(2).to_dict("records")
        summary[f"by_{dimension}"] = records
    summary["discount_comparison"] = grouped_metrics(data, "discount_applied").round(2).to_dict("records")
    summary["subscription_comparison"] = grouped_metrics(data, "subscription").round(2).to_dict("records")
    return json.dumps(summary, default=str, ensure_ascii=False)


def deterministic_insights(data: pd.DataFrame) -> list[str]:
    if data.empty:
        return ["No customers match the current filters."]
    category = grouped_metrics(data, "category")
    season = grouped_metrics(data, "season")
    age = grouped_metrics(data, "age_group")
    top_category = category.iloc[0]
    weak_category = category.iloc[-1]
    top_season = season.iloc[0]
    top_age = age.iloc[0]
    return [
        f"{top_category['category']} leads category revenue at ${top_category['revenue']:,.0f}.",
        f"{weak_category['category']} is the lowest-revenue category at ${weak_category['revenue']:,.0f}; validate demand before increasing spend.",
        f"{top_season['season']} is the strongest season, producing ${top_season['revenue']:,.0f}.",
        f"The {top_age['age_group']} age group contributes the most revenue (${top_age['revenue']:,.0f}).",
    ]


def promotion_summary(data: pd.DataFrame) -> dict[str, object]:
    if data.empty:
        return {"eligible": data.copy(), "protect_margin": data.copy(), "recommendations": []}
    spend_q = data["purchase_amount"].quantile(.6)
    loyalty_q = data["previous_purchases"].quantile(.6)
    eligible = data[
        (data["previous_purchases"] >= loyalty_q)
        & ((data["discount_applied"].str.lower() == "yes") | (data["purchase_amount"] < spend_q))
    ].sort_values(["previous_purchases", "purchase_amount"], ascending=False)
    protect = data[
        (data["purchase_amount"] >= data["purchase_amount"].quantile(.8))
        & (data["discount_applied"].str.lower() != "yes")
    ].sort_values("purchase_amount", ascending=False)
    category = grouped_metrics(data, "category")
    season = grouped_metrics(data, "season")
    payment = grouped_metrics(data, "payment_method")
    shipping = grouped_metrics(data, "shipping_type")
    recommendations = [
        f"Promote {category.iloc[-1]['category']} selectively: it is the weakest category by revenue (${category.iloc[-1]['revenue']:,.0f}).",
        f"Prioritize {season.iloc[0]['season']} campaigns, the highest-revenue season (${season.iloc[0]['revenue']:,.0f}).",
        f"Test a {payment.iloc[0]['payment_method']} incentive; this method currently leads revenue.",
        f"Use {shipping.iloc[0]['shipping_type']} as the benchmark offer because it is associated with the most revenue.",
        f"Offer retention incentives to {len(eligible):,} loyal or price-responsive customers; protect margin on {len(protect):,} high-spend, non-discount customers.",
    ]
    return {"eligible": eligible, "protect_margin": protect, "recommendations": recommendations}


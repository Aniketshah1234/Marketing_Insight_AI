"""Customer clustering and human-readable segment interpretation."""
from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURES = ["age", "purchase_amount", "rating", "previous_purchases", "discount_flag", "subscription_flag", "frequency_score"]
FREQUENCY_SCORE = {"weekly": 52, "fortnightly": 26, "bi-weekly": 26, "monthly": 12, "quarterly": 4, "every 3 months": 4, "annually": 1, "yearly": 1}


@dataclass
class SegmentationResult:
    customers: pd.DataFrame
    profile: pd.DataFrame
    model: Pipeline


def feature_matrix(data: pd.DataFrame) -> pd.DataFrame:
    matrix = data[["age", "purchase_amount", "rating", "previous_purchases"]].copy()
    matrix["discount_flag"] = data["discount_applied"].str.lower().eq("yes").astype(int)
    matrix["subscription_flag"] = data["subscription"].str.lower().eq("yes").astype(int)
    matrix["frequency_score"] = data["purchase_frequency"].str.lower().map(FREQUENCY_SCORE).fillna(2)
    return matrix.fillna(matrix.median())


def _segment_names(profile: pd.DataFrame) -> dict[int, str]:
    remaining = set(profile["cluster"].astype(int))
    names: dict[int, str] = {}
    rules = [
        ("Premium Customers", "purchase_amount"),
        ("Loyal Customers", "previous_purchases"),
        ("Frequent Buyers", "frequency_score"),
        ("Discount Seekers", "discount_flag"),
    ]
    for label, metric in rules:
        if not remaining:
            break
        candidates = profile[profile["cluster"].isin(remaining)]
        cluster = int(candidates.sort_values(metric, ascending=False).iloc[0]["cluster"])
        names[cluster] = label
        remaining.remove(cluster)
    for cluster in remaining:
        names[int(cluster)] = "Seasonal Buyers"
    return names


def recommendation(segment: str) -> str:
    return {
        "Premium Customers": "Protect margin with early access, exclusivity, and premium bundles instead of broad discounts.",
        "Loyal Customers": "Use tiered rewards, referrals, and recognition benefits to deepen retention.",
        "Frequent Buyers": "Recommend replenishment, cross-sells, and a subscription or free-shipping threshold.",
        "Discount Seekers": "Use time-boxed category offers and minimum-spend rules to control discount cost.",
        "Seasonal Buyers": "Trigger campaigns 2–4 weeks before their strongest seasonal shopping window.",
    }.get(segment, "Test personalized offers and measure incremental conversion against a holdout group.")


def segment_customers(data: pd.DataFrame, clusters: int = 5, random_state: int = 42) -> SegmentationResult:
    if len(data) < 2:
        raise ValueError("At least two customers are required for segmentation.")
    k = max(2, min(clusters, len(data)))
    features = feature_matrix(data)
    model = Pipeline([("scale", StandardScaler()), ("cluster", KMeans(n_clusters=k, random_state=random_state, n_init=10))])
    labels = model.fit_predict(features)
    scaled = model.named_steps["scale"].transform(features)
    coords = PCA(n_components=2, random_state=random_state).fit_transform(scaled)

    customers = data.copy()
    customers["cluster"] = labels
    customers["component_1"] = coords[:, 0]
    customers["component_2"] = coords[:, 1]
    working = features.assign(cluster=labels)
    profile = working.groupby("cluster").mean().reset_index()
    profile["customers"] = working.groupby("cluster").size().values
    profile["revenue"] = customers.groupby("cluster")["purchase_amount"].sum().values
    names = _segment_names(profile)
    customers["segment"] = customers["cluster"].map(names)
    profile["segment"] = profile["cluster"].map(names)
    profile["recommendation"] = profile["segment"].map(recommendation)
    return SegmentationResult(customers, profile, model)


def save_model(result: SegmentationResult, path: str) -> None:
    joblib.dump({"model": result.model, "features": FEATURES}, path)


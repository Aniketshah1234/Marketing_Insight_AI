"""Dataset ingestion, validation, normalization, and demo data."""
from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO

import duckdb
import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "marketing.duckdb"

ALIASES = {
    "customer_id": ["customer id", "customer_id", "id"],
    "age": ["age", "customer age"],
    "gender": ["gender", "sex"],
    "item": ["item purchased", "item", "product"],
    "category": ["category", "product category"],
    "purchase_amount": ["purchase amount (usd)", "purchase amount", "amount", "revenue", "sales"],
    "location": ["location", "state", "city", "region"],
    "size": ["size"],
    "color": ["color", "colour"],
    "season": ["season"],
    "rating": ["review rating", "rating", "customer rating"],
    "subscription": ["subscription status", "subscription", "subscriber"],
    "shipping_type": ["shipping type", "shipping", "delivery type"],
    "discount_applied": ["discount applied", "discount", "used discount"],
    "promo_code_used": ["promo code used", "promo code"],
    "previous_purchases": ["previous purchases", "purchase count", "orders", "frequency count"],
    "payment_method": ["payment method", "preferred payment method", "payment"],
    "purchase_frequency": ["frequency of purchases", "purchase frequency", "frequency"],
}

REQUIRED = {"customer_id", "age", "gender", "category", "purchase_amount"}


def _key(value: object) -> str:
    return " ".join(str(value).strip().lower().replace("_", " ").split())


def _rename_columns(frame: pd.DataFrame) -> pd.DataFrame:
    lookup = {_key(col): col for col in frame.columns}
    rename: dict[str, str] = {}
    for canonical, aliases in ALIASES.items():
        for alias in aliases:
            if alias in lookup:
                rename[lookup[alias]] = canonical
                break
    return frame.rename(columns=rename)


def normalize_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize common shopping-behavior schemas to one canonical contract."""
    if frame.empty:
        raise ValueError("The CSV contains no rows.")
    frame = _rename_columns(frame.copy())
    missing = REQUIRED.difference(frame.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))

    defaults: dict[str, object] = {
        "item": "Unknown",
        "location": "Unknown",
        "size": "Unknown",
        "color": "Unknown",
        "season": "Unknown",
        "rating": np.nan,
        "subscription": "Unknown",
        "shipping_type": "Unknown",
        "discount_applied": "No",
        "promo_code_used": "No",
        "previous_purchases": 0,
        "payment_method": "Unknown",
        "purchase_frequency": "Unknown",
    }
    for column, default in defaults.items():
        if column not in frame:
            frame[column] = default

    for column in ("age", "purchase_amount", "rating", "previous_purchases"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["customer_id", "age", "purchase_amount"])
    frame = frame[(frame["purchase_amount"] >= 0) & frame["age"].between(1, 120)]
    frame["customer_id"] = frame["customer_id"].astype(str)
    categorical = [c for c in defaults if c not in {"rating", "previous_purchases"}]
    categorical += ["gender", "category"]
    for column in categorical:
        frame[column] = frame[column].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")
    rating_median = frame["rating"].dropna().median() if frame["rating"].notna().any() else 0.0
    frame["rating"] = frame["rating"].fillna(rating_median).clip(0, 5)
    frame["previous_purchases"] = frame["previous_purchases"].fillna(0).clip(lower=0)
    frame["age_group"] = pd.cut(
        frame["age"], [0, 24, 34, 44, 54, 64, np.inf],
        labels=["Under 25", "25–34", "35–44", "45–54", "55–64", "65+"],
    ).astype(str)
    return frame.reset_index(drop=True)


def demo_data(rows: int = 800, seed: int = 42) -> pd.DataFrame:
    """Generate a deterministic, realistic demo dataset for first launch."""
    rng = np.random.default_rng(seed)
    categories = np.array(["Clothing", "Accessories", "Footwear", "Outerwear"])
    seasons = np.array(["Spring", "Summer", "Fall", "Winter"])
    frequencies = np.array(["Weekly", "Fortnightly", "Monthly", "Quarterly", "Annually"])
    frame = pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(1, rows + 1)],
        "age": rng.integers(18, 71, rows),
        "gender": rng.choice(["Male", "Female", "Non-binary"], rows, p=[.48, .48, .04]),
        "item": rng.choice(["Shirt", "Jeans", "Sneakers", "Jacket", "Handbag", "Watch", "Boots", "Scarf"], rows),
        "category": rng.choice(categories, rows, p=[.42, .24, .21, .13]),
        "location": rng.choice(["California", "New York", "Texas", "Florida", "Illinois", "Washington", "Colorado", "Arizona"], rows),
        "size": rng.choice(["S", "M", "L", "XL"], rows),
        "color": rng.choice(["Black", "Blue", "Red", "Green", "White", "Brown"], rows),
        "season": rng.choice(seasons, rows),
        "rating": np.round(rng.normal(3.8, .65, rows).clip(1, 5), 1),
        "subscription": rng.choice(["Yes", "No"], rows, p=[.31, .69]),
        "shipping_type": rng.choice(["Standard", "Express", "Free Shipping", "Next Day", "Store Pickup"], rows),
        "discount_applied": rng.choice(["Yes", "No"], rows, p=[.43, .57]),
        "promo_code_used": rng.choice(["Yes", "No"], rows, p=[.39, .61]),
        "previous_purchases": rng.integers(0, 51, rows),
        "payment_method": rng.choice(["Credit Card", "Debit Card", "PayPal", "Venmo", "Bank Transfer", "Cash"], rows),
        "purchase_frequency": rng.choice(frequencies, rows, p=[.08, .16, .34, .29, .13]),
    })
    base = rng.normal(58, 19, rows) + np.where(frame["category"].eq("Outerwear"), 18, 0)
    base += np.where(frame["subscription"].eq("Yes"), 7, 0)
    frame["purchase_amount"] = np.round(base.clip(8, 180), 2)
    return normalize_data(frame)


def load_csv(source: str | Path | BinaryIO | io.BytesIO) -> pd.DataFrame:
    return normalize_data(pd.read_csv(source))


@st.cache_data(show_spinner=False)
def load_path(path: str) -> pd.DataFrame:
    return load_csv(path)


def discover_csv() -> Path | None:
    DATA_DIR.mkdir(exist_ok=True)
    files = sorted(DATA_DIR.glob("*.csv"))
    return files[0] if files else None


def get_active_data() -> pd.DataFrame:
    """Return session data, a discovered CSV, or the bundled deterministic demo."""
    if "active_data" in st.session_state:
        return st.session_state.active_data
    found = discover_csv()
    data = load_path(str(found)) if found else demo_data()
    st.session_state.active_data = data
    st.session_state.data_source = found.name if found else "Built-in demo data"
    return data


def persist_to_duckdb(frame: pd.DataFrame) -> Path:
    """Persist the active normalized dataset for reproducible SQL analysis."""
    DATA_DIR.mkdir(exist_ok=True)
    with duckdb.connect(str(DB_PATH)) as connection:
        connection.register("incoming", frame)
        connection.execute("CREATE OR REPLACE TABLE customer_behavior AS SELECT * FROM incoming")
    return DB_PATH

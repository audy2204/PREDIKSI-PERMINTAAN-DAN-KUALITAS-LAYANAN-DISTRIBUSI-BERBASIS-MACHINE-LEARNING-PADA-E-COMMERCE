"""Pure data preparation and analysis helpers for Market Segmentation."""

from __future__ import annotations

import re

import pandas as pd


RULE_REQUIRED_COLUMNS = frozenset({"antecedents", "consequents", "support", "confidence", "lift"})
RULE_NUMERIC_COLUMNS = ("support", "confidence", "lift")

CLUSTER_REQUIRED_COLUMNS = frozenset({
    "product_category_name_english", "n_orders", "total_qty", "avg_price",
    "avg_freight_value", "avg_total_item_value", "avg_delivery_delay_days",
    "late_rate", "avg_review_score", "n_states_served", "cluster",
})
CLUSTER_NUMERIC_COLUMNS = (
    "n_orders", "total_qty", "avg_price", "avg_freight_value",
    "avg_total_item_value", "avg_delivery_delay_days", "late_rate",
    "avg_review_score", "n_states_served", "cluster",
)


def missing_columns(data: pd.DataFrame, required: set[str] | frozenset[str]) -> set[str]:
    """Return required columns absent from an input frame."""
    return set(required) - set(data.columns)


def parse_itemset(value) -> list[str]:
    """Extract single-quoted item names from the CSV's frozenset string form."""
    return re.findall(r"'([^']*)'", str(value))


def category_label(value) -> str:
    """Format a category identifier as the page's existing display label."""
    return str(value).replace("_", " ").strip().title()


def format_itemset(value) -> str:
    """Format an association rule itemset with the existing category labels."""
    items = parse_itemset(value)
    return ", ".join(category_label(item) for item in items) if items else str(value)


def prepare_association_rules(rules: pd.DataFrame) -> pd.DataFrame:
    """Prepare rule rows for display without changing the stored rule values."""
    prepared = rules.copy()
    for column in RULE_NUMERIC_COLUMNS:
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
    prepared = prepared.dropna(subset=list(RULE_NUMERIC_COLUMNS))
    prepared["Jika membeli"] = prepared["antecedents"].apply(format_itemset)
    prepared["Maka juga membeli"] = prepared["consequents"].apply(format_itemset)
    prepared["Support (%)"] = prepared["support"] * 100
    prepared["Confidence (%)"] = prepared["confidence"] * 100
    return prepared


def filter_association_rules(
    rules: pd.DataFrame, min_support_pct: float, min_conf_pct: float, min_lift: float
) -> pd.DataFrame:
    """Apply the page's current thresholds and sort order to prepared rules."""
    filtered = rules[
        (rules["Support (%)"] >= min_support_pct)
        & (rules["Confidence (%)"] >= min_conf_pct)
        & (rules["lift"] >= min_lift)
    ]
    return filtered.sort_values(["lift", "confidence", "support"], ascending=False)


def prepare_category_clusters(clusters: pd.DataFrame) -> pd.DataFrame:
    """Convert existing cluster artifact columns while preserving assigned labels."""
    prepared = clusters.copy()
    for column in CLUSTER_NUMERIC_COLUMNS:
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
    prepared = prepared.dropna(subset=["cluster"])
    prepared["cluster"] = prepared["cluster"].astype(int)
    return prepared


def profile_clusters(clusters: pd.DataFrame) -> pd.DataFrame:
    """Return the page's existing mean profile, rounded to three decimals."""
    return clusters.groupby("cluster").agg(
        jumlah_kategori=("product_category_name_english", "nunique"),
        rata_rata_order=("n_orders", "mean"),
        rata_rata_qty=("total_qty", "mean"),
        rata_rata_harga=("avg_price", "mean"),
        rata_rata_ongkir=("avg_freight_value", "mean"),
        rata_rata_nilai_item=("avg_total_item_value", "mean"),
        rata_rata_selisih_pengiriman=("avg_delivery_delay_days", "mean"),
        tingkat_telat=("late_rate", "mean"),
        rata_rata_review=("avg_review_score", "mean"),
        rata_rata_jangkauan_state=("n_states_served", "mean"),
    ).round(3)

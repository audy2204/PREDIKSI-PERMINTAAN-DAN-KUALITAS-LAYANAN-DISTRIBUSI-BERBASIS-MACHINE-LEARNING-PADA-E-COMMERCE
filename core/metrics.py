"""Reusable business metrics with explicit item and order grain contracts.

Pass ``DataViews.items`` to item functions and ``DataViews.orders`` to order
functions. Order attributes are never reconstructed by summing item rows;
the order view intentionally retains the project's existing first-row rule.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd


class MetricInputError(ValueError):
    """Raised when a metric is requested from a frame at the wrong grain."""


ORDER_AGGREGATIONS = {
    "orders": ("order_id", "nunique"),
    "late_rate": ("is_late", "mean"),
    "late_orders": ("is_late", "sum"),
    "avg_review_score": ("avg_review_score", "mean"),
    "avg_delivery_days": ("delivery_time_days", "mean"),
    "avg_delivery_delay_days": ("delivery_delay_days", "mean"),
    "avg_estimated_delivery_days": ("estimated_delivery_days", "mean"),
}

ITEM_AGGREGATIONS = {
    "item_count": None,
    "revenue": ("total_item_value", "sum"),
}


def _require_columns(data: pd.DataFrame, columns: Sequence[str], *, grain: str) -> None:
    missing = [column for column in columns if column not in data.columns]
    if missing:
        raise MetricInputError(f"Metrik tingkat {grain} memerlukan kolom: {', '.join(missing)}.")


def count_orders(orders: pd.DataFrame) -> int:
    """Count distinct, non-null order IDs in an order-grain frame."""
    _require_columns(orders, ("order_id",), grain="order")
    return int(orders["order_id"].nunique())


def count_items(items: pd.DataFrame) -> int:
    """Count valid item rows, using the item ID when the caller selected it.

    Some existing page projections omit ``order_item_id`` while retaining the
    transactional item rows. Those frames use non-null ``order_id`` as the
    available validity key; full views validate both identifiers.
    """
    _require_columns(items, ("order_id",), grain="item")
    return int(_valid_item_rows(items).shape[0])


def _valid_item_rows(items: pd.DataFrame) -> pd.DataFrame:
    keys = ["order_id"]
    if "order_item_id" in items.columns:
        keys.append("order_item_id")
    return items.dropna(subset=keys)


def sum_item_revenue(items: pd.DataFrame) -> float:
    """Sum the app's existing item-level gross revenue column."""
    _require_columns(items, ("total_item_value",), grain="item")
    return items["total_item_value"].sum()


def mean_order_metric(orders: pd.DataFrame, column: str):
    """Return the arithmetic mean of an existing order-view metric column."""
    _require_columns(orders, (column,), grain="order")
    return orders[column].mean()


def order_late_rate(orders: pd.DataFrame):
    """Return the existing late-rate definition: mean of the order-level is_late flag (0–1)."""
    return mean_order_metric(orders, "is_late")


def aggregate_order_metrics(
    orders: pd.DataFrame,
    by: str | Sequence[str],
    *,
    metrics: Sequence[str] = ("orders", "late_rate"),
) -> pd.DataFrame:
    """Aggregate supported order-grain metrics by one or more dimensions.

    ``orders`` counts unique IDs. ``late_rate`` remains the arithmetic mean
    of ``is_late``; it is a ratio, so callers multiply by 100 only where the
    existing presentation expects a percentage.
    """
    group_columns = [by] if isinstance(by, str) else list(by)
    if not group_columns:
        raise MetricInputError("Agregasi metrik order memerlukan minimal satu kolom pengelompokan.")
    selected = tuple(dict.fromkeys(metrics))
    unknown = [name for name in selected if name not in ORDER_AGGREGATIONS]
    if unknown:
        raise MetricInputError(f"Metrik order tidak dikenal: {', '.join(unknown)}.")
    _require_columns(orders, (*group_columns, *(ORDER_AGGREGATIONS[name][0] for name in selected)), grain="order")
    specifications = {name: ORDER_AGGREGATIONS[name] for name in selected}
    return orders.groupby(group_columns).agg(**specifications).reset_index()


def aggregate_item_metrics(
    items: pd.DataFrame,
    by: str | Sequence[str],
    *,
    metrics: Sequence[str] = ("item_count", "revenue"),
) -> pd.DataFrame:
    """Aggregate valid item-row counts and/or current item revenue by dimensions."""
    group_columns = [by] if isinstance(by, str) else list(by)
    if not group_columns:
        raise MetricInputError("Agregasi metrik item memerlukan minimal satu kolom pengelompokan.")
    selected = tuple(dict.fromkeys(metrics))
    unknown = [name for name in selected if name not in ITEM_AGGREGATIONS]
    if unknown:
        raise MetricInputError(f"Metrik item tidak dikenal: {', '.join(unknown)}.")
    required = [*group_columns, "order_id"]
    required.extend(ITEM_AGGREGATIONS[name][0] for name in selected if ITEM_AGGREGATIONS[name] is not None)
    _require_columns(items, required, grain="item")
    valid_items = _valid_item_rows(items)
    grouped = valid_items.groupby(group_columns)
    specifications = {name: spec for name, spec in ITEM_AGGREGATIONS.items()
                      if name in selected and spec is not None}
    result = grouped.agg(**specifications) if specifications else pd.DataFrame(index=grouped.size().index)
    if "item_count" in selected:
        result["item_count"] = grouped.size()
    return result.reset_index()

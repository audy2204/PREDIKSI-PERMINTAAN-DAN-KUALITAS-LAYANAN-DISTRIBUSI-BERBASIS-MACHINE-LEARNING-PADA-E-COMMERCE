"""Explicit item/order views and source provenance for dashboard data."""

from dataclasses import dataclass
from typing import Literal

import pandas as pd

DataSource = Literal["real", "synthetic"]


@dataclass(frozen=True)
class DataViews:
    """Data frames at their actual grain, plus an explicit source label.

    ``items`` retains every input row when the input contains ``order_id``.
    ``orders`` reproduces the dashboard's established first-row-per-order
    representation. Aggregate-only demo data is exposed through ``aggregates``
    and is not mislabeled as either item or order data.
    """

    source: DataSource
    grain: Literal["item_order", "aggregate"]
    items: pd.DataFrame | None
    orders: pd.DataFrame | None
    aggregates: pd.DataFrame | None


def build_data_views(data: pd.DataFrame, *, source: DataSource) -> DataViews:
    """Build item and order representations without dropping item rows.

    For transactional data, ``orders`` intentionally uses the same
    ``drop_duplicates(subset="order_id")`` rule used by existing pages. This
    keeps current order-level results stable while ``items`` remains available
    for item-level price, freight, category, and quantity analysis.

    Synthetic demo data in this project is already aggregated by month,
    category, and state. It has no ``order_id`` and is therefore returned as
    ``aggregates`` only.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data harus berupa pandas.DataFrame")
    if source not in ("real", "synthetic"):
        raise ValueError("source harus bernilai 'real' atau 'synthetic'")

    if "order_id" not in data.columns:
        if source != "synthetic":
            raise ValueError("Data real harus memiliki kolom 'order_id'.")
        return DataViews(
            source=source,
            grain="aggregate",
            items=None,
            orders=None,
            aggregates=data.copy(deep=True),
        )

    items = data.copy(deep=True)
    orders = data.drop_duplicates(subset="order_id").copy()
    return DataViews(
        source=source,
        grain="item_order",
        items=items,
        orders=orders,
        aggregates=None,
    )


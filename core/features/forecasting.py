"""Demand forecasting calculations, separated from Streamlit rendering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.data_views import DataViews


def build_demand_forecast(
    data_views: DataViews,
    category: str,
    active_states,
    *,
    future_start: str = "2018-09",
    horizon: int = 6,
) -> tuple[pd.Series, pd.Series]:
    """Build historical totals and the existing linear-trend projection.

    This feature currently uses the synthetic monthly/category/state aggregate
    prepared in ``common.setup``. The original least-squares ``numpy.polyfit``
    method and forecast indexing are retained exactly.
    """
    if data_views.source != "synthetic" or data_views.aggregates is None:
        raise ValueError("Demand Forecasting memerlukan data agregat berlabel synthetic.")

    aggregates = data_views.aggregates
    hist = aggregates[
        (aggregates.kategori == category) & aggregates.state.isin(active_states)
    ].groupby("bulan")["n_orders"].sum()
    k = np.arange(len(hist))
    slope, intercept = np.polyfit(k, hist.values, 1)
    future_index = pd.period_range(future_start, periods=horizon, freq="M").astype(str)
    forecast = pd.Series(
        slope * (len(hist) + np.arange(horizon)) + intercept,
        index=future_index,
    )
    return hist, forecast

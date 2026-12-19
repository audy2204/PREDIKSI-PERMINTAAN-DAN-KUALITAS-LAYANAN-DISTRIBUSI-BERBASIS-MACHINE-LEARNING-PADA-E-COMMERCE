"""Pure shared filter logic and namespaced state helpers for Olist datasets.

No Streamlit widgets are created here. A period is inclusive by calendar day;
for monthly ``YYYY-MM`` columns, a month is selected when it overlaps the
requested period because the source column does not contain day-level dates.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from dataclasses import dataclass
from datetime import date, datetime
import re
from typing import Any

import pandas as pd


class FilterValidationError(ValueError):
    """Raised when a requested filter value is malformed or contradictory."""


@dataclass(frozen=True)
class PeriodRange:
    """Inclusive date range; ``None`` endpoints represent open bounds."""

    start: date | None
    end: date | None
    empty: bool = False


@dataclass(frozen=True)
class FilterState:
    """Serializable selection values stored under one namespaced state key."""

    period: tuple[str | None, str | None] | None = None
    regions: tuple[str, ...] = ()


@dataclass(frozen=True)
class FilterResult:
    """Filtered frame and explicit record of applied or unavailable filters."""

    data: pd.DataFrame
    applied: tuple[str, ...] = ()
    skipped: tuple[str, ...] = ()


DEFAULT_FILTER_STATE = FilterState()
_MONTH_PATTERN = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
_SCOPE_PATTERN = re.compile(r"^[a-zA-Z0-9_.-]+$")


def _parse_endpoint(value: Any, *, end: bool) -> date | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        if isinstance(value, pd.Period):
            stamp = value.start_time if not end else value.end_time
        elif isinstance(value, (date, datetime, pd.Timestamp)):
            stamp = pd.Timestamp(value)
        else:
            text = str(value).strip()
            if _MONTH_PATTERN.fullmatch(text):
                period = pd.Period(text, freq="M")
                stamp = period.end_time if end else period.start_time
            else:
                stamp = pd.Timestamp(text)
        if pd.isna(stamp):
            raise ValueError("tanggal kosong")
        return stamp.date()
    except (TypeError, ValueError, OverflowError) as exc:
        raise FilterValidationError(f"Nilai tanggal filter tidak valid: {value!r}.") from exc


def normalize_period(period: Any) -> PeriodRange | None:
    """Validate a two-endpoint period and return normalized inclusive dates.

    ``None`` or two blank endpoints means no period constraint. A single blank
    endpoint is accepted as an open range. Reversed endpoints raise a clear,
    testable ``FilterValidationError`` rather than silently returning no data.
    """
    if period is None:
        return None
    if isinstance(period, PeriodRange):
        if period.empty:
            return period
        if period.start is not None and period.end is not None and period.start > period.end:
            raise FilterValidationError("Tanggal awal filter tidak boleh melewati tanggal akhir.")
        return period
    if not isinstance(period, (tuple, list)) or len(period) != 2:
        raise FilterValidationError("Periode filter harus berisi tepat dua nilai: tanggal awal dan akhir.")
    start, end = (_parse_endpoint(period[0], end=False), _parse_endpoint(period[1], end=True))
    if start is None and end is None:
        return None
    if start is not None and end is not None and start > end:
        raise FilterValidationError("Tanggal awal filter tidak boleh melewati tanggal akhir.")
    return PeriodRange(start=start, end=end)


def intersect_periods(global_period: Any = None, local_period: Any = None) -> PeriodRange | None:
    """Return the intersection of global and local periods.

    A missing period imposes no bound. Disjoint ranges return an explicit empty
    range, so applying it yields zero rows instead of accidentally removing a
    filter.
    """
    global_range = normalize_period(global_period)
    local_range = normalize_period(local_period)
    ranges = [r for r in (global_range, local_range) if r is not None]
    if not ranges:
        return None
    if any(r.empty for r in ranges):
        return PeriodRange(None, None, empty=True)
    starts = [r.start for r in ranges if r.start is not None]
    ends = [r.end for r in ranges if r.end is not None]
    start = max(starts) if starts else None
    end = min(ends) if ends else None
    if start is not None and end is not None and start > end:
        return PeriodRange(start, end, empty=True)
    return PeriodRange(start, end)


def _period_mask(values: pd.Series, period: PeriodRange) -> pd.Series:
    if period.empty:
        return pd.Series(False, index=values.index, dtype=bool)
    non_null = values.dropna()
    text_values = non_null.astype(str)
    month_values = text_values.str.fullmatch(_MONTH_PATTERN)
    other_values = text_values[~month_values]
    other_dates = pd.to_datetime(other_values, errors="coerce", format="mixed")
    monthly = bool(month_values.any()) and not other_dates.notna().any()
    if monthly:
        parsed = pd.to_datetime(values.astype("string") + "-01", format="%Y-%m-%d", errors="coerce")
        starts = parsed.dt.date
        ends = (parsed + pd.offsets.MonthEnd(0)).dt.date
        mask = pd.Series(True, index=values.index, dtype=bool)
        if period.start is not None:
            mask &= ends >= period.start
        if period.end is not None:
            mask &= starts <= period.end
        return mask & parsed.notna()

    parsed = pd.to_datetime(values, errors="coerce", format="mixed")
    # Compare calendar dates so inclusive boundaries behave consistently for
    # date strings and timestamps with a time component.
    try:
        calendar_dates = parsed.dt.date
    except AttributeError:
        parsed = pd.to_datetime(values.astype("string"), errors="coerce", utc=True, format="mixed").dt.tz_localize(None)
        calendar_dates = parsed.dt.date
    mask = pd.Series(True, index=values.index, dtype=bool)
    if period.start is not None:
        mask &= calendar_dates >= period.start
    if period.end is not None:
        mask &= calendar_dates <= period.end
    return mask & parsed.notna()


def apply_period_filter(data: pd.DataFrame, column: str, period: Any) -> FilterResult:
    """Apply an inclusive period filter; missing columns are reported as skipped."""
    normalized = normalize_period(period)
    if normalized is None:
        return FilterResult(data)
    if column not in data.columns:
        return FilterResult(data, skipped=(f"period: kolom '{column}' tidak tersedia",))
    mask = _period_mask(data[column], normalized)
    return FilterResult(data.loc[mask], applied=(f"period:{column}",))


def apply_region_filter(data: pd.DataFrame, column: str, regions: Any) -> FilterResult:
    """Filter by one or more region values, reporting unavailable columns safely."""
    selected = _normalize_regions(regions)
    if not selected:
        return FilterResult(data)
    if column not in data.columns:
        return FilterResult(data, skipped=(f"region: kolom '{column}' tidak tersedia",))
    mask = data[column].astype("string").isin(selected)
    return FilterResult(data.loc[mask], applied=(f"region:{column}",))


def _normalize_regions(regions: Any) -> tuple[str, ...]:
    if regions is None:
        return ()
    if isinstance(regions, str):
        return (regions.strip(),) if regions.strip() else ()
    try:
        return tuple(dict.fromkeys(
            str(value).strip() for value in regions
            if value is not None and str(value).strip()
        ))
    except TypeError as exc:
        raise FilterValidationError("Wilayah filter harus berupa teks atau kumpulan nilai teks.") from exc


def apply_filters(
    data: pd.DataFrame,
    *,
    date_column: str | None = None,
    period: Any = None,
    region_column: str | None = None,
    regions: Any = None,
) -> FilterResult:
    """Apply period and region constraints in sequence without mutating input."""
    current = data
    applied: list[str] = []
    skipped: list[str] = []
    if period is not None:
        if date_column is None:
            skipped.append("period: kolom tanggal tidak ditentukan")
        else:
            result = apply_period_filter(current, date_column, period)
            current = result.data
            applied.extend(result.applied)
            skipped.extend(result.skipped)
    selected_regions = _normalize_regions(regions)
    has_regions = bool(selected_regions)
    if has_regions:
        if region_column is None:
            skipped.append("region: kolom wilayah tidak ditentukan")
        else:
            result = apply_region_filter(current, region_column, selected_regions)
            current = result.data
            applied.extend(result.applied)
            skipped.extend(result.skipped)
    return FilterResult(current, tuple(applied), tuple(skipped))


def apply_global_local_period_filter(
    data: pd.DataFrame, column: str, global_period: Any = None, local_period: Any = None
) -> FilterResult:
    """Apply the intersection of global and page-local period constraints."""
    return apply_period_filter(data, column, intersect_periods(global_period, local_period))


def filter_state_key(scope: str = "global") -> str:
    """Return a collision-resistant key; local scopes must be explicitly named."""
    if not isinstance(scope, str) or not _SCOPE_PATTERN.fullmatch(scope):
        raise FilterValidationError("Scope filter hanya boleh berisi huruf, angka, titik, garis bawah, atau tanda hubung.")
    if scope == "global":
        return "olist.filters.global"
    if scope.startswith("local.") and len(scope) > len("local."):
        return f"olist.filters.{scope}"
    raise FilterValidationError("Scope harus 'global' atau menggunakan format 'local.<nama>'.")


def _canonical_state(state: FilterState) -> FilterState:
    if not isinstance(state, FilterState):
        raise FilterValidationError("Nilai state filter harus berupa FilterState.")
    period = normalize_period(state.period)
    canonical_period = None if period is None else (
        period.start.isoformat() if period.start is not None else None,
        period.end.isoformat() if period.end is not None else None,
    )
    clean_regions = _normalize_regions(state.regions)
    return FilterState(canonical_period, clean_regions)


def get_filter_state(
    session_state: MutableMapping[str, Any], *, scope: str = "global", default: FilterState = DEFAULT_FILTER_STATE
) -> FilterState:
    """Get namespaced state, initializing invalid or missing values predictably."""
    key = filter_state_key(scope)
    canonical_default = _canonical_state(default)
    existing = session_state.get(key)
    if not isinstance(existing, FilterState):
        session_state[key] = canonical_default
        return canonical_default
    try:
        canonical_existing = _canonical_state(existing)
    except FilterValidationError:
        canonical_existing = canonical_default
    session_state[key] = canonical_existing
    return canonical_existing


def set_filter_state(
    session_state: MutableMapping[str, Any], state: FilterState, *, scope: str = "global"
) -> FilterState:
    """Validate and set only the requested global or local state key."""
    key = filter_state_key(scope)
    canonical = _canonical_state(state)
    session_state[key] = canonical
    return canonical

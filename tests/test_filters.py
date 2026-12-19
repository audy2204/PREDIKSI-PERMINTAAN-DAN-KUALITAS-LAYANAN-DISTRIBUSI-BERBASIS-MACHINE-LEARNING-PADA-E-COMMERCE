"""Focused tests for shared filter logic; uses stdlib unittest and project pandas."""

import unittest

import pandas as pd

from core.filters import (
    FilterState,
    FilterValidationError,
    apply_filters,
    apply_global_local_period_filter,
    apply_period_filter,
    apply_region_filter,
    filter_state_key,
    get_filter_state,
    intersect_periods,
    normalize_period,
    set_filter_state,
)


class PeriodFilterTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "date": ["2017-01-01", "2017-01-31 23:59:59", "2017-02-01", "invalid", None],
            "month": ["2017-01", "2017-01", "2017-02", "bad", None],
            "state": ["SP", "RJ", "SP", "SP", "RJ"],
        })

    def test_date_filter_includes_both_calendar_boundaries(self):
        result = apply_period_filter(self.frame, "date", ("2017-01-01", "2017-01-31"))
        self.assertEqual(result.data.index.tolist(), [0, 1])
        self.assertEqual(result.applied, ("period:date",))

    def test_month_grain_includes_overlapping_months(self):
        result = apply_period_filter(self.frame, "month", ("2017-01", "2017-02"))
        self.assertEqual(result.data.index.tolist(), [0, 1, 2])

    def test_month_grain_with_bad_values_still_uses_month_overlap(self):
        result = apply_period_filter(self.frame, "month", ("2017-01-15", "2017-01-20"))
        self.assertEqual(result.data.index.tolist(), [0, 1])

    def test_empty_period_and_invalid_dates_are_handled(self):
        self.assertIs(apply_period_filter(self.frame, "date", (None, None)).data, self.frame)
        with self.assertRaises(FilterValidationError):
            normalize_period(("not-a-date", "2017-01-31"))
        with self.assertRaises(FilterValidationError):
            normalize_period(("2017-02-01", "2017-01-31"))
        result = apply_period_filter(self.frame, "date", ("2017-01-01", "2017-12-31"))
        self.assertEqual(result.data.index.tolist(), [0, 1, 2])

    def test_missing_date_column_is_explicitly_skipped(self):
        result = apply_period_filter(self.frame, "missing_date", ("2017-01", "2017-02"))
        self.assertIs(result.data, self.frame)
        self.assertTrue(result.skipped)


class RegionAndCombinedFilterTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "date": ["2017-01-10", "2017-01-20", "2017-02-10", "2017-02-20"],
            "state": ["SP", "RJ", "SP", "RJ"],
            "value": [1, 2, 3, 4],
        })

    def test_region_filter_and_missing_region_column(self):
        result = apply_region_filter(self.frame, "state", ["SP"])
        self.assertEqual(result.data["value"].tolist(), [1, 3])
        missing = apply_region_filter(self.frame, "region", ["SP"])
        self.assertIs(missing.data, self.frame)
        self.assertTrue(missing.skipped)

    def test_period_and_region_compose(self):
        result = apply_filters(
            self.frame, date_column="date", period=("2017-01-01", "2017-01-31"),
            region_column="state", regions=["SP"],
        )
        self.assertEqual(result.data["value"].tolist(), [1])
        self.assertEqual(len(result.applied), 2)

    def test_global_and_local_period_intersection(self):
        overlap = intersect_periods(("2017-01", "2017-02"), ("2017-02", "2017-03"))
        self.assertEqual((overlap.start.isoformat(), overlap.end.isoformat()), ("2017-02-01", "2017-02-28"))
        result = apply_global_local_period_filter(
            self.frame, "date", ("2017-01", "2017-02"), ("2017-02", "2017-03")
        )
        self.assertEqual(result.data["value"].tolist(), [3, 4])

    def test_local_range_cannot_extend_global_range(self):
        result = apply_global_local_period_filter(
            self.frame, "date", ("2017-01-10", "2017-01-20"), ("2017-01-01", "2017-02-28")
        )
        self.assertEqual(result.data["value"].tolist(), [1, 2])

    def test_disjoint_global_and_local_periods_produce_no_rows(self):
        result = apply_global_local_period_filter(
            self.frame, "date", ("2017-01", "2017-01"), ("2017-02", "2017-02")
        )
        self.assertTrue(result.data.empty)


class FilterStateTests(unittest.TestCase):
    def test_global_and_local_state_keys_do_not_collide(self):
        state = {}
        global_value = FilterState(("2017-01", "2017-12"), ("SP",))
        local_value = FilterState(("2017-03", "2017-05"), ("RJ",))
        set_filter_state(state, global_value, scope="global")
        set_filter_state(state, local_value, scope="local.dashboard.sales")
        self.assertNotEqual(filter_state_key("global"), filter_state_key("local.dashboard.sales"))
        self.assertEqual(get_filter_state(state, scope="global"), FilterState(("2017-01-01", "2017-12-31"), ("SP",)))
        self.assertEqual(get_filter_state(state, scope="local.dashboard.sales"), FilterState(("2017-03-01", "2017-05-31"), ("RJ",)))
        self.assertEqual(len(state), 2)

    def test_missing_state_is_initialized_and_bad_scope_is_rejected(self):
        state = {}
        self.assertEqual(get_filter_state(state), FilterState())
        with self.assertRaises(FilterValidationError):
            filter_state_key("dashboard")


if __name__ == "__main__":
    unittest.main()

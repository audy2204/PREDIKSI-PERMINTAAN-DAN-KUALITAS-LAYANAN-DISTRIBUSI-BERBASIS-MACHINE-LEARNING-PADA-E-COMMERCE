"""Unit and dataset parity checks for shared business metrics."""

import unittest

import pandas as pd

from core.data_loading import load_dataset
from core.data_views import build_data_views
from core.metrics import (
    MetricInputError,
    aggregate_item_metrics,
    aggregate_order_metrics,
    count_items,
    count_orders,
    mean_order_metric,
    order_late_rate,
    sum_item_revenue,
)


class MetricGrainTests(unittest.TestCase):
    def setUp(self):
        self.items = pd.DataFrame({
            "order_id": ["A", "A", "B", "B"],
            "order_item_id": [1, 2, 1, None],
            "month": ["2020-01", "2020-01", "2020-02", "2020-02"],
            "total_item_value": [10.0, 15.0, 20.0, 100.0],
            "is_late": [0, 1, 0, 1],
            "avg_review_score": [5.0, 1.0, 4.0, 1.0],
        })
        self.views = build_data_views(self.items, source="real")

    def test_items_and_orders_use_distinct_grains(self):
        self.assertEqual(count_items(self.views.items), 3)
        self.assertEqual(count_orders(self.views.orders), 2)
        self.assertEqual(sum_item_revenue(self.views.items), 145.0)
        # First-row-per-order behavior is deliberate; item attributes are not summed into order metrics.
        # Existing order_view keeps the first null-ID row as well; the late-rate helper
        # deliberately preserves the prior arithmetic mean on the supplied order view.
        self.assertEqual(order_late_rate(self.views.orders), self.views.orders["is_late"].mean())
        self.assertEqual(mean_order_metric(self.views.orders, "avg_review_score"), 4.5)

    def test_grouped_order_and_item_metrics(self):
        by_month = aggregate_order_metrics(
            self.views.orders, "month", metrics=("orders", "late_rate", "avg_review_score")
        ).set_index("month")
        self.assertEqual(by_month.loc["2020-01", "orders"], 1)
        self.assertEqual(by_month.loc["2020-01", "late_rate"], 0.0)
        by_item_month = aggregate_item_metrics(self.views.items, "month").set_index("month")
        self.assertEqual(by_item_month.loc["2020-01", "item_count"], 2)
        self.assertEqual(by_item_month.loc["2020-01", "revenue"], 25.0)

    def test_invalid_metric_columns_are_explicit(self):
        with self.assertRaises(MetricInputError):
            count_orders(pd.DataFrame({"id": [1]}))
        with self.assertRaises(MetricInputError):
            aggregate_order_metrics(self.views.orders, "month", metrics=("unknown",))


class ExistingFormulaParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = load_dataset("transactions")
        cls.views = build_data_views(cls.items, source="real")
        cls.orders = cls.views.orders

    def test_dashboard_kpis_match_existing_formulas(self):
        old_values = {
            "orders": len(self.orders),
            "revenue": self.items["total_item_value"].sum(),
            "late_rate": self.orders["is_late"].mean(),
            "review_score": self.orders["avg_review_score"].mean(),
            "delivery_days": self.orders["delivery_time_days"].mean(),
        }
        new_values = {
            "orders": count_orders(self.orders),
            "revenue": sum_item_revenue(self.items),
            "late_rate": order_late_rate(self.orders),
            "review_score": mean_order_metric(self.orders, "avg_review_score"),
            "delivery_days": mean_order_metric(self.orders, "delivery_time_days"),
        }
        self.assertEqual(old_values, new_values)

    def test_dashboard_shipping_and_insight_monthly_metrics_match(self):
        month = "order_purchase_yearmonth"
        old_orders = self.orders.groupby(month).size().rename("orders")
        old_late = self.orders.groupby(month)["is_late"].mean().rename("late_rate")
        old_score = self.orders.groupby(month)["avg_review_score"].mean().rename("avg_review_score")
        old_monthly = pd.concat([old_orders, old_late, old_score], axis=1)

        new_monthly = aggregate_order_metrics(
            self.orders, month, metrics=("orders", "late_rate", "avg_review_score")
        ).set_index(month)
        pd.testing.assert_frame_equal(old_monthly, new_monthly, check_dtype=False, check_exact=True)

        old_revenue = self.items.groupby(month)["total_item_value"].sum().rename("revenue")
        new_revenue = aggregate_item_metrics(self.items, month, metrics=("revenue",)).set_index(month)["revenue"]
        pd.testing.assert_series_equal(old_revenue, new_revenue, check_exact=True)

        old_shipping = self.orders.groupby(month).agg(
            Aktual=("delivery_time_days", "mean"),
            Estimasi=("estimated_delivery_days", "mean"),
            Terlambat=("is_late", "mean"),
        )
        new_shipping = aggregate_order_metrics(
            self.orders, month,
            metrics=("avg_delivery_days", "avg_estimated_delivery_days", "late_rate"),
        ).set_index(month).rename(columns={
            "avg_delivery_days": "Aktual",
            "avg_estimated_delivery_days": "Estimasi",
            "late_rate": "Terlambat",
        })
        pd.testing.assert_frame_equal(old_shipping, new_shipping, check_dtype=False, check_exact=True)

        category, = ("product_category_name_english",)
        old_item_counts = self.items.groupby([category, month]).size().rename("item_count")
        new_item_counts = aggregate_item_metrics(
            self.items, [category, month], metrics=("item_count",)
        ).set_index([category, month])["item_count"]
        pd.testing.assert_series_equal(old_item_counts, new_item_counts, check_exact=True)

    def test_state_late_metrics_match_existing_formulas(self):
        state = "customer_state"
        old = self.orders.groupby(state).agg(
            orders=("order_id", "count"), late=("is_late", "mean"), late_orders=("is_late", "sum")
        )
        new = aggregate_order_metrics(
            self.orders, state, metrics=("orders", "late_rate", "late_orders")
        ).set_index(state).rename(columns={"late_rate": "late"})
        pd.testing.assert_frame_equal(old, new, check_dtype=False, check_exact=True)

        old_insight = self.orders.groupby(state).agg(
            n=("order_id", "count"), late=("is_late", "sum"),
            score=("avg_review_score", "mean"), days=("delivery_time_days", "mean"),
        )
        new_insight = aggregate_order_metrics(
            self.orders, state,
            metrics=("orders", "late_orders", "avg_review_score", "avg_delivery_days"),
        ).set_index(state).rename(columns={
            "orders": "n", "late_orders": "late", "avg_review_score": "score", "avg_delivery_days": "days",
        })
        pd.testing.assert_frame_equal(old_insight, new_insight, check_dtype=False, check_exact=True)


if __name__ == "__main__":
    unittest.main()

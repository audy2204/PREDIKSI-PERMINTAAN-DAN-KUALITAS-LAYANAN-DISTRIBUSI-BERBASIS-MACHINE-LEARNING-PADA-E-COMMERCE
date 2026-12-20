"""Tests for the synthetic demand forecast and the notebook forecast results."""

import unittest

import numpy as np
import pandas as pd

from core.data_views import build_data_views
from core.features.forecasting import build_demand_forecast
from core.features import forecast_results as fr


class DemandForecastTests(unittest.TestCase):
    def setUp(self):
        self.aggregates = pd.DataFrame({
            "bulan": ["2018-01", "2018-01", "2018-02", "2018-02", "2018-03", "2018-03"],
            "kategori": ["cat-a", "cat-a", "cat-a", "cat-a", "cat-a", "cat-a"],
            "state": ["SP", "RJ", "SP", "RJ", "SP", "RJ"],
            "n_orders": [10, 2, 14, 3, 20, 4],
        })
        self.views = build_data_views(self.aggregates, source="synthetic")

    def test_projection_matches_previous_inline_formula_exactly(self):
        category, active_states = "cat-a", ["SP"]

        # Previous page implementation, retained here as the parity reference.
        hist_before = self.aggregates[
            (self.aggregates.kategori == category) & self.aggregates.state.isin(active_states)
        ].groupby("bulan")["n_orders"].sum()
        k = np.arange(len(hist_before))
        slope, intercept = np.polyfit(k, hist_before.values, 1)
        future_index = pd.period_range("2018-09", periods=6, freq="M").astype(str)
        forecast_before = pd.Series(
            slope * (len(hist_before) + np.arange(6)) + intercept,
            index=future_index,
        )

        hist_after, forecast_after = build_demand_forecast(self.views, category, active_states)
        pd.testing.assert_series_equal(hist_before, hist_after, check_exact=True)
        pd.testing.assert_series_equal(forecast_before, forecast_after, check_exact=True)

    def test_current_synthetic_dataset_matches_previous_inline_formula(self):
        from common import CATS, STATES, load_orders

        aggregates = load_orders()
        views = build_data_views(aggregates, source="synthetic")
        category, active_states = CATS[0], STATES
        hist_before = aggregates[
            (aggregates.kategori == category) & aggregates.state.isin(active_states)
        ].groupby("bulan")["n_orders"].sum()
        k = np.arange(len(hist_before))
        slope, intercept = np.polyfit(k, hist_before.values, 1)
        future_index = pd.period_range("2018-09", periods=6, freq="M").astype(str)
        forecast_before = pd.Series(
            slope * (len(hist_before) + np.arange(6)) + intercept,
            index=future_index,
        )

        hist_after, forecast_after = build_demand_forecast(views, category, active_states)
        pd.testing.assert_series_equal(hist_before, hist_after, check_exact=True)
        pd.testing.assert_series_equal(forecast_before, forecast_after, check_exact=True)

    def test_forecast_keeps_existing_horizon_and_start_month(self):
        _, forecast = build_demand_forecast(self.views, "cat-a", ["SP"])
        self.assertEqual(forecast.index.tolist(), [
            "2018-09", "2018-10", "2018-11", "2018-12", "2019-01", "2019-02",
        ])

    def test_real_transaction_views_are_not_accepted_as_synthetic_forecast_input(self):
        transactions = pd.DataFrame({"order_id": ["o1"], "order_item_id": [1]})
        real_views = build_data_views(transactions, source="real")
        with self.assertRaises(ValueError):
            build_demand_forecast(real_views, "cat-a", ["SP"])


class NotebookForecastResultTests(unittest.TestCase):
    """Konsistensi file CSV di data/forecasting dengan fungsi pembacanya."""

    @classmethod
    def setUpClass(cls):
        cls.results = fr.load_results()
        cls.categories = cls.results["rec"]["category"].tolist()

    def test_category_sets_are_consistent_across_files(self):
        rec_cats = set(self.categories)
        for key in ("state_test", "state_future", "future_4w"):
            if key in self.results:
                other_cats = set(self.results[key]["category"].unique())
                self.assertEqual(
                    rec_cats,
                    other_cats,
                    msg=(
                        f"Kategori di '{key}' ({len(other_cats)}) tidak cocok dengan "
                        f"'rec' ({len(rec_cats)}). "
                        f"Kurang={sorted(rec_cats - other_cats)[:5]}, "
                        f"Lebih={sorted(other_cats - rec_cats)[:5]}"
                    ),
                )

    def test_all_categories_have_four_weekly_forecasts(self):
        self.assertGreater(len(self.categories), 0)
        self.assertEqual(len(self.categories), len(set(self.categories)))
        for category in self.categories:
            self.assertEqual(len(fr.weekly_forecast(self.results, category)), 4)

    def test_weekly_sum_matches_recommendation(self):
        for category in self.categories:
            self.assertAlmostEqual(
                fr.weekly_forecast(self.results, category).sum(),
                fr.category_summary(self.results, category)["forecast_4w"],
                places=3,
            )

    def test_state_split_adds_up_to_category_forecast(self):
        for category in self.categories:
            self.assertAlmostEqual(
                fr.state_forecast(self.results, category).sum(),
                fr.category_summary(self.results, category)["forecast_4w"],
                places=3,
            )

    def test_state_filter(self):
        category = "health_beauty" if "health_beauty" in self.categories else self.categories[0]
        only_sp = fr.state_forecast(self.results, category, ["SP"])
        self.assertEqual(only_sp.index.tolist(), ["SP"])
        with_other = fr.state_forecast(self.results, category, ["SP", "BA"])
        self.assertEqual(set(with_other.index), {"SP", "OTHER"})
        self.assertTrue(fr.state_forecast(self.results, category, []).empty)

    def test_history_covers_ten_test_weeks(self):
        category = "health_beauty" if "health_beauty" in self.categories else self.categories[0]
        history = fr.test_history(self.results, category)
        self.assertEqual(len(history), 10)
        self.assertLess(history.index.max(), fr.weekly_forecast(self.results, category).index.min())

    def test_monthly_forecast_excludes_seasonal_naive(self):
        # Catatan: sesuaikan ekspektasi jika grafik berpindah dari file bulanan ke forecast_1year.csv
        category = "sports_leisure" if "sports_leisure" in self.categories else self.categories[0]
        monthly = fr.monthly_forecast(self.results, category)
        self.assertEqual(len(monthly), 5)
        self.assertTrue((monthly > 0).all())

    def test_evaluation_rmse_matches_exported_test_predictions(self):
        data = self.results["state_test"].drop_duplicates(["category", "week", "h"])
        actual = self.results["state_test"].groupby(["category", "week", "h"])["actual_state"].sum()
        predicted = data.set_index(["category", "week", "h"])["pred_xgb"]
        rmse = ((actual - predicted) ** 2).groupby(level="h").mean().pow(0.5).mean()
        xgb = fr.EVALUATION.set_index("Model").loc["XGBoost", "RMSE"]
        self.assertAlmostEqual(
            rmse,
            xgb,
            places=2,
            msg="Perbarui fr.EVALUATION setelah mengekspor ulang forecast_state_test.csv.",
        )

    def test_unknown_category_and_missing_files_raise(self):
        with self.assertRaises(KeyError):
            fr.category_summary(self.results, "tidak-ada")
        with self.assertRaises(FileNotFoundError):
            fr.load_results("folder-yang-tidak-ada")


if __name__ == "__main__":
    unittest.main()

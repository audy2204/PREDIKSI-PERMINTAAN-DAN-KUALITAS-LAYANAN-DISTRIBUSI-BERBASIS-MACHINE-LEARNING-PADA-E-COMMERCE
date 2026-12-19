"""Parity tests for Market Segmentation's extracted CSV preparation logic."""

import re
import unittest

import pandas as pd

from core.data_loading import load_dataset
from core.features.segmentation import (
    filter_association_rules,
    prepare_association_rules,
    prepare_category_clusters,
    profile_clusters,
)


def _old_parse_itemset(value):
    return re.findall(r"'([^']*)'", str(value))


def _old_category_label(value):
    return str(value).replace("_", " ").strip().title()


def _old_format_itemset(value):
    items = _old_parse_itemset(value)
    return ", ".join(_old_category_label(item) for item in items) if items else str(value)


class SegmentationOutputParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw_rules = load_dataset("association_rules")
        cls.raw_clusters = load_dataset("category_clusters")

    def test_association_rule_preparation_matches_page_formula(self):
        old_rules = self.raw_rules.copy()
        for column in ["support", "confidence", "lift"]:
            old_rules[column] = pd.to_numeric(old_rules[column], errors="coerce")
        old_rules = old_rules.dropna(subset=["support", "confidence", "lift"])
        old_rules["Jika membeli"] = old_rules["antecedents"].apply(_old_format_itemset)
        old_rules["Maka juga membeli"] = old_rules["consequents"].apply(_old_format_itemset)
        old_rules["Support (%)"] = old_rules["support"] * 100
        old_rules["Confidence (%)"] = old_rules["confidence"] * 100

        new_rules = prepare_association_rules(self.raw_rules)
        pd.testing.assert_frame_equal(old_rules, new_rules, check_exact=True)

    def test_association_rule_filter_and_sort_match_page_formula(self):
        prepared = prepare_association_rules(self.raw_rules)
        for support, confidence, lift in [(0.0, 0, 1.0), (0.1, 20, 1.5), (0.0, 50, 3.0)]:
            old_filtered = prepared[
                (prepared["Support (%)"] >= support)
                & (prepared["Confidence (%)"] >= confidence)
                & (prepared["lift"] >= lift)
            ].sort_values(["lift", "confidence", "support"], ascending=False)
            new_filtered = filter_association_rules(prepared, support, confidence, lift)
            pd.testing.assert_frame_equal(old_filtered, new_filtered, check_exact=True)

    def test_cluster_rows_and_membership_match_existing_conversion(self):
        old_clusters = self.raw_clusters.copy()
        numeric_cols = [
            "n_orders", "total_qty", "avg_price", "avg_freight_value",
            "avg_total_item_value", "avg_delivery_delay_days", "late_rate",
            "avg_review_score", "n_states_served", "cluster",
        ]
        for column in numeric_cols:
            old_clusters[column] = pd.to_numeric(old_clusters[column], errors="coerce")
        old_clusters = old_clusters.dropna(subset=["cluster"])
        old_clusters["cluster"] = old_clusters["cluster"].astype(int)

        new_clusters = prepare_category_clusters(self.raw_clusters)
        pd.testing.assert_frame_equal(old_clusters, new_clusters, check_exact=True)
        self.assertEqual(
            old_clusters.set_index("product_category_name_english")["cluster"].to_dict(),
            new_clusters.set_index("product_category_name_english")["cluster"].to_dict(),
        )

    def test_cluster_profile_matches_existing_groupby_and_rounding(self):
        clusters = prepare_category_clusters(self.raw_clusters)
        old_profile = clusters.groupby("cluster").agg(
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

        new_profile = profile_clusters(clusters)
        pd.testing.assert_frame_equal(old_profile, new_profile, check_exact=True)


if __name__ == "__main__":
    unittest.main()

"""CSV schemas and row-grain documentation for the dashboard datasets."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetContract:
    filename: str
    required_columns: frozenset[str]
    grain: str
    key_columns: tuple[str, ...] = ()
    numeric_columns: frozenset[str] = frozenset()
    notes: str = ""


@dataclass(frozen=True)
class ArtifactContract:
    patterns: tuple[str, ...]


DATASET_CONTRACTS = {
    "transactions": DatasetContract(
        filename="data_cleann.csv",
        required_columns=frozenset({"order_id", "order_item_id"}),
        grain="one row per order item; order-level metrics must deduplicate by order_id",
        key_columns=("order_id", "order_item_id"),
        numeric_columns=frozenset({"order_item_id", "price", "freight_value", "product_weight_g", "delivery_duration_days",
                                   "estimated_delivery_days", "delivery_time_days", "delivery_delay_days", "is_late",
                                   "order_purchase_year", "order_purchase_month", "product_qty", "total_payment_value",
                                   "payment_installments_max", "n_payment_methods", "customer_lat", "customer_lng",
                                   "seller_lat", "seller_lng", "avg_review_score", "total_item_value", "delivery_order_days"}),
    ),
    "sentiment_predictions": DatasetContract(
        filename="prediksi_sentiment.csv",
        required_columns=frozenset({"review_id", "Predicted_Label"}),
        grain="one row per review prediction",
        key_columns=("review_id",),
        numeric_columns=frozenset({"review_score", "Confidence"}),
    ),
    "review_metadata": DatasetContract(
        filename="reviews_for_nlp.csv",
        required_columns=frozenset({"review_id"}),
        grain="review-to-order/item metadata; review_id is not unique in the current export",
        notes="The current export repeats review_id across orders and may assign conflicting order metadata. Do not deduplicate or attribute by review_id without an explicit business rule.",
        numeric_columns=frozenset({"review_score", "is_late", "delivery_delay_days", "total_item_value"}),
    ),
    "association_rules": DatasetContract(
        filename="association_rules.csv",
        required_columns=frozenset({"antecedents", "consequents", "support", "confidence", "lift"}),
        grain="one row per association rule",
        numeric_columns=frozenset({"support", "confidence", "lift", "antecedent support", "consequent support", "representativity",
                                   "leverage", "conviction", "zhangs_metric", "jaccard", "certainty", "kulczynski"}),
    ),
    "category_clusters": DatasetContract(
        filename="category_clusters.csv",
        required_columns=frozenset({"product_category_name_english", "cluster"}),
        grain="one row per product category with cluster assignment",
        key_columns=("product_category_name_english",),
        numeric_columns=frozenset({"n_orders", "total_qty", "avg_price", "avg_freight_value", "avg_total_item_value",
                                   "avg_delivery_delay_days", "late_rate", "avg_review_score", "n_states_served", "cluster"}),
    ),
    "category_features": DatasetContract(
        filename="category_features.csv",
        required_columns=frozenset({"product_category_name_english"}),
        grain="one row per product category with engineered features",
        key_columns=("product_category_name_english",),
        numeric_columns=frozenset({"n_orders", "total_qty", "avg_price", "avg_freight_value", "avg_total_item_value",
                                   "avg_delivery_delay_days", "late_rate", "avg_review_score", "n_states_served"}),
    ),
}


ARTIFACT_CONTRACTS = {
    # Keep the historical filename and dated variants discoverable in one place.
    "sentiment_model": ArtifactContract(patterns=("model_sentiment.pkl", "model_sentiment*.pkl")),
}


class DataContractError(ValueError):
    """Raised when an input file is missing or does not match its CSV contract."""


# PREDIKSI PERMINTAAN DAN KUALITAS LAYANAN DISTRIBUSI BERBASIS MACHINE LEARNING PADA E-COMMERCE


[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/) [![Status](https://img.shields.io/badge/Status-Research%20Project-blue)]()

[**Run the app locally**](#run-locally) · [Explore the dashboard]([#application-pages](https://website-data-olist-e-commerce-zjlawjvydydnnn29dnwzxo.streamlit.app/)) · [View reports]([reports/](https://docs.google.com/document/u/1/d/1xNJG7uJdogx1v7ahycppfXTDHjImyU_Y/edit)) · [Run tests](#tests)

## About This Project

This repository contains the final project for the Data Science Project course, developed by the following team members:

1. [Zulma Nayla Ifaada ](https://www.linkedin.com/in/zulmanaylaifaada/)
2. [Friza Chintia Putri](https://www.linkedin.com/in/friza-chintia-putri/)
3. [Marshanda Claudia I.](https://www.linkedin.com/in/marshanda-claudia-96bb2325b/)
4. [Rizka Ayu Ramadhani](https://www.linkedin.com/in/rizka-ayu-ramadhani/)

Submitted in partial fulfillment of the requirements for the **Data Science Project** course of 2023A.
Olist Analytics is an interactive dashboard for exploring Brazilian e-commerce data. It brings together sales analysis, market segmentation, customer-review sentiment, demand forecasting, and shipping analytics in one Streamlit application.

The project uses the Brazilian E-Commerce dataset from Olist and translated order reviews. Its main analysis period covers 2017–2018. The dashboard is designed to turn historical transaction data and prepared analytical outputs into interpretable summaries, visualizations, and business recommendations.

This project was developed as part of the academic requirements for the Data Science Project course at:

Data Science Undergraduate Program
Faculty of Mathematics and Natural Sciences
Universitas Negeri Surabaya
2026

## Application pages

### Dashboard

An overview of e-commerce performance, including order and sales metrics, payment methods, product categories, customer locations, delivery performance, and review scores. Global filters allow users to explore the data by product category, Brazilian state, and period.

### Market Segmentation

Explores product-purchasing patterns and category profiles through:

- Association rules to identify product combinations in customer baskets.
- Support, confidence, and lift to help interpret the strength and relevance of associations.
- K-Means category clusters and their descriptive profiles.

### Customer Reviews

Examines customer feedback through sentiment summaries, review ratings, delivery performance, and recurring complaint themes. The page also provides a workflow for trying sentiment predictions when the required model artifact is available.

### Demand Forecasting

Presents prepared demand-forecasting outputs, including weekly and monthly projections, category and state breakdowns, model evaluation, and feature-contribution summaries. Forecast results are loaded from prepared files in the `data/forecasting/` directory.

### Shipping & Logistics

Explores delivery time and delays, freight costs, seller and customer locations, shipping-distance patterns, seller performance, and an inventory-needs proxy. Inventory-related values are estimates derived from historical demand, not live stock records.

### Chatbot

Provides an in-app assistant for asking questions about dashboard topics. A Gemini-powered response option can be used when a valid API key is configured; availability of that option depends on the environment and credentials.

### Insight Summary

Collects selected findings from the dashboard into a concise overview, connecting analytical evidence with possible business actions.

## Data and analysis

The application uses prepared CSV files rather than downloading the full source dataset automatically. Place the required files in the expected locations before running the dashboard.

### Main data files

| File | Purpose |
|---|---|
| `data/data_cleann.csv` | Cleaned transaction-level dataset used by the main dashboard and operational analyses. |
| `data/prediksi_sentiment.csv` | Prepared sentiment-prediction results. |
| `data/reviews_for_nlp.csv` | Review text and metadata used by the customer-review analysis. |
| `data/association_rules.csv` | Association-rule results for product-basket analysis. |
| `data/category_clusters.csv` | Category cluster assignments. |
| `data/category_features.csv` | Features used to describe product-category profiles. |

### Forecasting files

The forecasting page expects prepared outputs under `data/forecasting/`:

- `recommendations.csv`
- `forecast_future_4w.csv`
- `forecast_1year.csv`
- `forecast_state_future.csv`
- `forecast_state_test.csv`

The forecasting page relies on these prepared result files. It does not retrain the forecasting models when the dashboard starts.

### Optional model artifact

For predictions on newly entered review text, provide the sentiment model artifact in `data/` using the expected model filename (for example, `model_sentiment.pkl`). The prediction feature may be unavailable if the artifact is not included.

## Run locally

### 1. Clone the repository

```bash
git clone <REPOSITORY_URL>
cd <REPOSITORY_FOLDER>
```

Replace the placeholders with the repository URL and folder name.

### 2. Create and activate a virtual environment

**Windows**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Check the data directory

Make sure the required CSV files are available in `data/` and the forecasting outputs are in `data/forecasting/`. The application displays a data-related message when a required dataset is missing or does not meet its expected column contract.

### 5. Start the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser, usually at `http://localhost:8501`.

## Gemini configuration

The chatbot can use Gemini when an API key is available. Add the following to `.streamlit/secrets.toml`:

```toml
GEMINI_API_KEY = "your_api_key"
```

Alternatively, configure the `GEMINI_API_KEY` environment variable.

Do not commit API keys, credentials, or other secrets to the repository.

## Project structure

```text
.
├── app.py
├── common.py
├── requirements.txt
├── versions-tested.txt
├── DESIGN.md
├── PRODUCT.md
├── PENGUJIAN.md
├── assets/
│   └── app.css
├── components/
│   ├── __init__.py
│   └── ui.py
├── core/
│   ├── __init__.py
│   ├── config.py
│   ├── data_contracts.py
│   ├── data_loading.py
│   ├── data_views.py
│   ├── filters.py
│   ├── metrics.py
│   └── features/
│       ├── __init__.py
│       ├── forecast_results.py
│       ├── forecasting.py
│       └── segmentation.py
├── data/
│   ├── data_cleann.csv
│   ├── prediksi_sentiment.csv
│   ├── reviews_for_nlp.csv
│   ├── association_rules.csv
│   ├── category_clusters.csv
│   ├── category_features.csv
│   └── forecasting/
│       ├── recommendations.csv
│       ├── forecast_future_4w.csv
│       ├── forecast_1year.csv
│       ├── forecast_state_future.csv
│       └── forecast_state_test.csv
├── pages/
│   ├── 1_Market_Segmentation.py
│   ├── 2_Customer_Reviews.py
│   ├── 3_Demand_Forecasting.py
│   ├── 4_Shipping_and_Logistics.py
│   ├── 5_Chatbot.py
│   └── 6_Ringkasan_Insight.py
├── reports/
│   └── README.md
├── tests/
│   ├── test_filters.py
│   ├── test_forecasting.py
│   ├── test_metrics.py
│   └── test_segmentation.py
└── .streamlit/
    └── config.toml
```

`reports/` is intended for project reports and supporting written documentation. Add the final report files to this folder when they are ready.

## Tests

Run the automated test suite from the repository root:

```bash
pytest -q
```

The archived project test record reports 26 passing tests. Run the command above in your own environment to verify the current checkout.

## Notes and limitations

- The source data represents Brazilian e-commerce activity; it is not real-time store data.
- The main transaction dataset is at order-item grain in the cleaned export. Metrics that describe orders should therefore use order-aware aggregation to avoid counting an order multiple times.
- Some dashboard outputs are precomputed analytical results. Updating the underlying source data does not automatically regenerate association rules, clusters, sentiment predictions, or forecasting outputs.
- Demand forecasts shown in the dashboard are loaded from prepared output files. Some separate forecasting utilities in the project use simulated data and should not be interpreted as observed transactions.
- The inventory view is a historical-demand-based estimate, not a connection to a live warehouse-management system.
- Map visualizations require the relevant location fields and an internet connection for map tiles.
- Gemini functionality requires a valid API key. New-review sentiment prediction requires the optional model artifact.

## Documentation

- [`DESIGN.md`](DESIGN.md) — application and interface design notes.
- [`PRODUCT.md`](PRODUCT.md) — product scope and user-facing functionality.
- [`PENGUJIAN.md`](PENGUJIAN.md) — project testing notes and recorded checks.
- [`versions-tested.txt`](versions-tested.txt) — environment and dependency versions used for testing.
- [`reports/`](reports/) — project reports and supporting documents.

## Acknowledgements

This project uses data from the Brazilian E-Commerce Public Dataset by Olist. The dataset and any third-party materials remain subject to their respective licenses and terms of use.

"""Pembaca hasil forecasting dari notebook (XGBoost vs Random Forest)."""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "forecasting"
TOP_STATES = ["SP", "RJ", "MG", "RS", "PR"]
FILES = {
    "rec": "recommendations.csv",
    "weekly": "forecast_future_4w.csv",
    "year": "forecast_1year.csv",
    "state_future": "forecast_state_future.csv",
    "state_test": "forecast_state_test.csv",
}

# Disalin dari output notebook (rata-rata horizon 1-4 pada data uji).
# Perbarui jika notebook dijalankan ulang.
EVALUATION = pd.DataFrame({
    "Model": ["Random Forest (baseline)", "XGBoost"],
    "RMSE": [14.030, 13.424],
    "MAE": [6.493, 6.399],
    "WAPE (%)": [30.291, 29.851],
    "MAPE (%)": [57.210, 53.915],
})

# Kontribusi SHAP per kelompok fitur (%), XGBoost horizon 1.
SHAP_H1 = pd.Series({
    "Riwayat pesanan": 86.3, "Kategori & segmen": 8.7, "Harga & ongkir": 3.6,
    "Kalender & event": 0.8, "Pasar total": 0.5, "Sentimen": 0.1,
})


def load_results(data_dir=DATA_DIR):
    missing = [f for f in FILES.values() if not (Path(data_dir) / f).is_file()]
    if missing:
        raise FileNotFoundError(f"File belum ada di {data_dir}: {', '.join(missing)}")
    return {key: pd.read_csv(Path(data_dir) / f) for key, f in FILES.items()}


def test_history(results, category):
    """Aktual vs prediksi mingguan (h=1) pada periode uji."""
    d = results["state_test"]
    d = d[(d["category"] == category) & (d["h"] == 1)]
    out = d.groupby("week").agg(Aktual=("actual_state", "sum"), Prediksi=("pred_xgb", "first"))
    out.index = pd.to_datetime(out.index)
    return out


def weekly_forecast(results, category):
    d = results["weekly"]
    d = d[d["category"] == category].sort_values("horizon")
    return pd.Series(d["forecast"].to_numpy(), index=pd.to_datetime(d["week_target"]), name="Prakiraan")


def monthly_forecast(results, category):
    """Hanya model bulanan (bulan 2-6); seasonal naive bulan 7-12 tidak ditampilkan."""
    d = results["year"]
    d = d[(d["category"] == category) & (d["metode"] == "direct_monthly")].sort_values("step")
    return pd.Series(d["forecast"].to_numpy(), index=pd.to_datetime(d["period_end"]), name="Prakiraan")


def state_forecast(results, category, active_states=None):
    """Total 4 minggu per state. State di luar lima teratas masuk ke OTHER."""
    d = results["state_future"]
    total = d[d["category"] == category].groupby("state_g")["pred_state"].sum()
    if active_states is not None:
        chosen = set(active_states)
        keep = [s for s in total.index
                if s in chosen or (s == "OTHER" and chosen - set(TOP_STATES))]
        total = total[keep]
    return total.sort_values(ascending=False)


def category_summary(results, category):
    d = results["rec"]
    row = d[d["category"] == category]
    if row.empty:
        raise KeyError(category)
    return row.iloc[0]

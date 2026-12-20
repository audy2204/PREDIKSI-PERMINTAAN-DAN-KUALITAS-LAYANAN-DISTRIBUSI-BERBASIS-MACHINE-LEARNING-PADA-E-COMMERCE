"""Prakiraan permintaan dan rekomendasi stok dari hasil model di notebook."""

import altair as alt
import pandas as pd
import streamlit as st

from common import setup, idn, show_chart
from components.ui import chart_card, render_kpi_grid, render_page_heading
from core.features import forecast_results as fr

BLUE, TEAL, INK = "#2457A7", "#16796E", "#24282D"


def line_chart(frame, date_format):
    """Aktual bergaris penuh; prediksi dan prakiraan bergaris putus-putus."""
    series = frame.rename_axis("periode").reset_index().melt(
        "periode", var_name="seri", value_name="pesanan"
    ).dropna()
    names = ["Aktual", "Prediksi", "Prakiraan"]
    legend = alt.Legend(title=None, orient="top")
    return alt.Chart(series).mark_line(point=True, strokeWidth=2.2).encode(
        x=alt.X("periode:T", title=None, axis=alt.Axis(format=date_format, grid=False)),
        y=alt.Y("pesanan:Q", title=None),
        color=alt.Color("seri:N", scale=alt.Scale(domain=names, range=[BLUE, "#C2571A", TEAL]), legend=legend),
        strokeDash=alt.StrokeDash("seri:N", scale=alt.Scale(domain=names, range=[[1, 0], [2, 2], [5, 4]]), legend=legend),
        tooltip=[
            alt.Tooltip("periode:T", title="Tanggal", format="%d %b %Y"),
            alt.Tooltip("seri:N", title="Seri"),
            alt.Tooltip("pesanan:Q", title="Pesanan", format=",.1f"),
        ],
    )


def bar_chart(values, value_title):
    data = values.rename_axis("label").reset_index(name="nilai")
    base = alt.Chart(data).encode(
        y=alt.Y("label:N", sort=None, title=None, axis=alt.Axis(labelLimit=150)),
        x=alt.X("nilai:Q", title=None, axis=None,
                scale=alt.Scale(domain=[0, max(float(data["nilai"].max()), 1) * 1.18])),
        tooltip=[alt.Tooltip("label:N", title=""), alt.Tooltip("nilai:Q", title=value_title, format=",.1f")],
    )
    return base.mark_bar(color=BLUE, size=12) + base.mark_text(
        align="left", dx=6, color=INK
    ).encode(text=alt.Text("nilai:Q", format=",.1f"))


ctx = setup("Demand Forecasting")

try:
    results = fr.load_results()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

with st.container(key="demand-forecasting-page"):
    with st.container(key="forecast-overview"):
        title, category = st.columns([2.5, 1], vertical_alignment="center")
        with title:
            render_page_heading(
                "Prediksi permintaan",
                "Prakiraan 4 minggu (27 Agu – 23 Sep 2018) per kategori dengan XGBoost.",
            )
        with category:
            available = results["rec"]["category"].tolist()
            options = [c for c in (ctx.f_cat or []) if c in available] or available
            cat = st.selectbox("Kategori produk", options, format_func=lambda s: s.replace("_", " ").title())

    info = fr.category_summary(results, cat)
    growth = info["pertumbuhan_4w"]
    render_kpi_grid([
        ("Prakiraan 4 minggu", f"{idn(info['forecast_4w'])} pesanan"),
        ("vs. 4 minggu terakhir", "-" if pd.isna(growth) else
            f"{'+' if growth >= 0 else '-'}{idn(abs(growth) * 100, 1)}%"),
        ("Target stok 4 minggu", f"{idn(info['target_stok_4w'])} pesanan"),
        ("Status prioritas", info["prioritas"].replace("_", " ").title()),
    ])
    if not info["andal"]:
        st.warning("Kategori ini kurang andal (banyak minggu tanpa pesanan). "
                   "Jangan jadikan prakiraannya dasar keputusan stok.")

    with st.container(key="forecast-secondary-grid"):
        trend, model = st.columns([1.4, 1], gap="small")
        with trend:
            with chart_card("demand-forecast", "Pesanan per minggu",
                            "Aktual dan prediksi pada periode uji (h = 1), lalu prakiraan 4 minggu."):
                chart = fr.test_history(results, cat).join(fr.weekly_forecast(results, cat), how="outer")
                show_chart(line_chart(chart, "%d %b"), height=300)
                st.markdown(f"Risiko sentimen: **{info['risiko_sentimen']}** "
                            f"({idn(info['pct_neg_4w'] * 100, 1)}% ulasan negatif, 4 minggu terakhir).")
            with chart_card("forecast-monthly", "Prakiraan bulanan (indikatif)",
                            "Oktober 2018 – Februari 2019, dari model bulanan terpisah."):
                show_chart(line_chart(fr.monthly_forecast(results, cat).to_frame(), "%b %Y"), height=220)
            with chart_card("forecast-state", "Prakiraan 4 minggu per state",
                            "Pembagian berdasarkan pangsa historis. OTHER = gabungan state lainnya."):
                states = fr.state_forecast(results, cat, ctx.active_states)
                if states.empty:
                    st.info("Tidak ada data untuk state yang dipilih.")
                else:
                    show_chart(bar_chart(states, "Pesanan"), height=200)
        with model:
            with chart_card("forecast-evaluation", "Evaluasi model",
                            "Rata-rata 4 horizon pada data uji, semua kategori."):
                st.dataframe(fr.EVALUATION, hide_index=True, width="stretch", column_config={
                    name: st.column_config.NumberColumn(name, format="%.2f")
                    for name in fr.EVALUATION.columns[1:]
                })
                st.caption("Semakin kecil semakin baik. Selisih kedua model tipis.")
            with chart_card("forecast-feature-importance", "Kontribusi fitur (%)",
                            "SHAP XGBoost, horizon 1 minggu."):
                show_chart(bar_chart(fr.SHAP_H1, "Kontribusi (%)"), height=220)

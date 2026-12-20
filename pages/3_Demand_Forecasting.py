"""Prakiraan permintaan dan rekomendasi stok dari hasil model di notebook."""

import math

import altair as alt
import pandas as pd
import streamlit as st

from common import setup, idn, show_chart
from components.ui import chart_card, render_kpi_grid, render_page_heading
from core.features import forecast_results as fr

BLUE, ORANGE, TEAL, INK = "#2457A7", "#C2571A", "#16796E", "#24282D"
DEFAULT_CATEGORY = "bed_bath_table"
SERIES_STYLE = (
    ("Aktual", BLUE, [1, 0]),
    ("Prediksi", ORANGE, [2, 2]),
    ("Prakiraan", TEAL, [5, 4]),
)


def _sample_names(items, limit=5):
    sorted_items = sorted(items)
    shown = ", ".join(sorted_items[:limit])
    if len(sorted_items) > limit:
        return f"{shown}, (+{len(sorted_items) - limit} lainnya)"
    return shown


def detect_data_mismatch(results):
    """Deteksi ketidaksinkronan kategori/nilai antara tabel rekomendasi dan tabel state/uji."""
    rec = results.get("rec")
    if rec is None or rec.empty or "category" not in rec.columns:
        return ["Tabel rekomendasi kosong atau kolom 'category' tidak ditemukan."], set()

    rec_cats = set(rec["category"].dropna().astype(str))
    rec_totals = rec.set_index("category")["forecast_4w"] if "forecast_4w" in rec.columns else None
    issues = []
    mismatched_cats = set()

    for key, label in (
        ("state_test", "forecast_state_test.csv"),
        ("state_future", "forecast_state_future.csv"),
    ):
        df = results.get(key)
        if df is None or df.empty or "category" not in df.columns:
            continue
        df_cats = set(df["category"].dropna().astype(str))
        missing = rec_cats - df_cats
        extra = df_cats - rec_cats
        if missing or extra:
            issues.append(
                f"**{label}** tidak sinkron dengan `recommendations.csv` "
                f"({len(df_cats)} vs {len(rec_cats)} kategori; "
                f"kurang {len(missing)}: {_sample_names(missing) or '-'}; "
                f"lebih {len(extra)}: {_sample_names(extra) or '-'})."
            )
            mismatched_cats.update(missing)

        if key == "state_future" and rec_totals is not None and "pred_state" in df.columns:
            sf_totals = df.groupby("category")["pred_state"].sum()
            for cat in sorted(rec_cats & df_cats):
                if abs(float(sf_totals[cat]) - float(rec_totals[cat])) > 1e-2:
                    mismatched_cats.add(cat)
            value_diffs = mismatched_cats & (rec_cats & df_cats)
            if value_diffs:
                issues.append(
                    f"Nilai total 4 minggu di **forecast_state_future.csv** berbeda dari "
                    f"`recommendations.csv` pada {len(value_diffs)} kategori "
                    f"({_sample_names(value_diffs)})."
                )

    return issues, mismatched_cats


def format_growth(growth):
    if pd.isna(growth):
        return "-"
    rounded = round(float(growth) * 100, 1)
    if rounded == 0:
        return f"{idn(0.0, 1)}%"
    sign = "+" if rounded > 0 else "-"
    return f"{sign}{idn(abs(rounded), 1)}%"


def build_evaluation_table(eval_df):
    """Tambahkan kolom Akurasi (%) = 100 - WAPE (%) tepat setelah kolom Model."""
    if eval_df is None or eval_df.empty:
        return eval_df

    df = eval_df.copy()
    wape_col = next((c for c in df.columns if "wape" in str(c).lower()), None)
    has_acc = any("akurasi" in str(c).lower() for c in df.columns)
    if wape_col is not None and not has_acc:
        wape = pd.to_numeric(df[wape_col], errors="coerce")
        is_ratio = wape.dropna().between(0, 1).all() and "%" not in str(wape_col)
        acc = (1.0 - wape) * 100.0 if is_ratio else (100.0 - wape)
        df.insert(1, "Akurasi (%)", acc.clip(lower=0.0))
    return df


def line_chart(frame, date_format, tick_count=6):
    """Aktual bergaris penuh; prediksi dan prakiraan bergaris putus-putus."""
    if frame is None or frame.empty:
        return None

    series = (
        frame.rename_axis("periode")
        .reset_index()
        .melt("periode", var_name="seri", value_name="pesanan")
    )
    series["periode"] = pd.to_datetime(series["periode"], errors="coerce")
    series["pesanan"] = pd.to_numeric(series["pesanan"], errors="coerce")
    series = series.dropna(subset=["periode", "pesanan"])
    if series.empty:
        return None

    present = set(series["seri"].astype(str).unique())
    active_style = [(n, c, d) for n, c, d in SERIES_STYLE if n in present]
    legend = alt.Legend(title=None, orient="top")

    if active_style:
        names = [n for n, _, _ in active_style]
        colors = [c for _, c, _ in active_style]
        dashes = [d for _, _, d in active_style]
        color_enc = alt.Color("seri:N", scale=alt.Scale(domain=names, range=colors), legend=legend)
        dash_enc = alt.StrokeDash("seri:N", scale=alt.Scale(domain=names, range=dashes), legend=legend)
    else:
        color_enc = alt.Color("seri:N", legend=legend)
        dash_enc = alt.StrokeDash("seri:N", legend=legend)

    chart = alt.Chart(series).mark_line(point=True, strokeWidth=2.2).encode(
        x=alt.X(
            "periode:T",
            title=None,
            axis=alt.Axis(
                format=date_format,
                grid=False,
                tickCount=tick_count,
                labelOverlap="parity",
                labelPadding=6,
            ),
        ),
        y=alt.Y("pesanan:Q", title=None, scale=alt.Scale(zero=True)),
        color=color_enc,
        strokeDash=dash_enc,
        tooltip=[
            alt.Tooltip("periode:T", title="Tanggal", format="%d %b %Y"),
            alt.Tooltip("seri:N", title="Seri"),
            alt.Tooltip("pesanan:Q", title="Pesanan", format=",.1f"),
        ],
    )

    if "Aktual" in present and "Prakiraan" in present:
        cutoff = series.loc[series["seri"] == "Aktual", "periode"].max()
        rule = alt.Chart(pd.DataFrame({"x": [cutoff + pd.Timedelta(days=3.5)]})).mark_rule(
            color="#9CA3AF", strokeDash=[3, 3], strokeWidth=1
        ).encode(x="x:T")
        return chart + rule

    return chart


def bar_chart(values, value_title):
    if values is None or values.empty:
        return None

    data = values.rename_axis("label").reset_index(name="nilai")
    data["nilai"] = pd.to_numeric(data["nilai"], errors="coerce")
    data = data.dropna(subset=["nilai"])
    if data.empty:
        return None

    max_val = float(data["nilai"].max())
    min_val = float(data["nilai"].min())
    lo = min_val * 1.18 if (math.isfinite(min_val) and min_val < 0) else 0.0
    hi = max_val * 1.18 if (math.isfinite(max_val) and max_val > 0) else 1.0
    if lo >= hi:
        lo, hi = 0.0, 1.0

    base = alt.Chart(data).encode(
        y=alt.Y("label:N", sort=None, title=None, axis=alt.Axis(labelLimit=150)),
        x=alt.X("nilai:Q", title=None, axis=None, scale=alt.Scale(domain=[lo, hi])),
        tooltip=[
            alt.Tooltip("label:N", title=""),
            alt.Tooltip("nilai:Q", title=value_title, format=",.1f"),
        ],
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

sync_issues, mismatched_cats = detect_data_mismatch(results)
available = results["rec"]["category"].dropna().astype(str).tolist() if not results["rec"].empty else []
if not available:
    st.error("Data rekomendasi kosong; tidak ada kategori produk untuk ditampilkan.")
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
            options = [c for c in (ctx.f_cat or []) if c in available] or available
            default_idx = options.index(DEFAULT_CATEGORY) if DEFAULT_CATEGORY in options else 0
            cat = st.selectbox(
                "Kategori produk",
                options,
                index=default_idx,
                format_func=lambda s: s.replace("_", " ").title(),
            )

    if sync_issues:
        st.error(
            "File hasil model berasal dari versi *notebook* yang berbeda:\n- "
            + "\n- ".join(sync_issues)
            + "\n\nEkspor ulang seluruh CSV dari satu *run notebook* yang sama agar grafik tren dan *state* akurat."
        )

    info = fr.category_summary(results, cat)
    prioritas = "-" if pd.isna(info["prioritas"]) else str(info["prioritas"]).replace("_", " ").title()
    render_kpi_grid([
        ("Prakiraan 4 minggu", f"{idn(info['forecast_4w'])} pesanan"),
        ("vs. 4 minggu terakhir", format_growth(info["pertumbuhan_4w"])),
        ("Target stok 4 minggu", f"{idn(info['target_stok_4w'])} pesanan"),
        ("Status prioritas", prioritas),
    ])
    if not bool(info["andal"]):
        st.warning(
            "Kategori ini kurang andal (banyak minggu tanpa pesanan). "
            "Jangan jadikan prakiraannya dasar keputusan stok."
        )

    state_test_df = results.get("state_test")
    state_future_df = results.get("state_future")
    cat_in_test = state_test_df is None or cat in set(state_test_df["category"].astype(str))
    cat_in_state = state_future_df is None or cat in set(state_future_df["category"].astype(str))
    cat_value_mismatch = cat in mismatched_cats

    with st.container(key="forecast-secondary-grid"):
        trend, model = st.columns([1.25, 1.15], gap="small")
        with trend:
            with chart_card(
                "demand-forecast",
                "Pesanan per minggu",
                "Aktual dan prediksi pada periode uji (h = 1), lalu prakiraan 4 minggu.",
            ):
                weekly = fr.weekly_forecast(results, cat)
                if cat_in_test and not cat_value_mismatch:
                    history = fr.test_history(results, cat)
                    chart_data = history.join(weekly, how="outer")
                else:
                    history = pd.DataFrame()
                    chart_data = weekly.to_frame()
                    st.warning(
                        f"Riwayat uji untuk kategori **{cat}** disembunyikan karena data "
                        "`forecast_state_test.csv` tidak sinkron dengan `recommendations.csv`."
                    )

                fig = line_chart(chart_data, "%d %b")
                if fig is None:
                    st.info("Tidak ada data prakiraan mingguan untuk kategori ini.")
                else:
                    show_chart(fig, height=300)

                pct_neg = "-" if pd.isna(info["pct_neg_4w"]) else f"{idn(info['pct_neg_4w'] * 100, 1)}%"
                st.markdown(
                    f"Risiko sentimen: **{info['risiko_sentimen']}** "
                    f"({pct_neg} ulasan negatif, 4 minggu terakhir)."
                )

            with chart_card(
                "forecast-monthly",
                "Prakiraan bulanan (indikatif)",
                "Oktober 2018 – Februari 2019, dari model bulanan terpisah.",
            ):
                monthly = fr.monthly_forecast(results, cat)
                monthly_fig = None if monthly is None or monthly.empty else line_chart(monthly.to_frame(), "%b %Y")
                if monthly_fig is None:
                    st.info("Tidak ada data prakiraan bulanan untuk kategori ini.")
                else:
                    show_chart(monthly_fig, height=220)

            with chart_card(
                "forecast-state",
                "Prakiraan 4 minggu per state",
                "Pembagian berdasarkan pangsa historis. OTHER = gabungan state lainnya.",
            ):
                if not cat_in_state or cat_value_mismatch:
                    st.warning(
                        f"Pembagian per *state* untuk **{cat}** disembunyikan karena "
                        "`forecast_state_future.csv` tidak sinkron dengan `recommendations.csv`."
                    )
                else:
                    states = fr.state_forecast(results, cat, ctx.active_states)
                    state_fig = bar_chart(states, "Pesanan")
                    if state_fig is None:
                        st.info("Tidak ada data untuk state yang dipilih.")
                    else:
                        show_chart(state_fig, height=200)

        with model:
            with chart_card(
                "forecast-evaluation",
                "Evaluasi model",
                "Rata-rata 4 horizon pada data uji, semua kategori.",
            ):
                eval_df = build_evaluation_table(fr.EVALUATION)
                if eval_df is None or eval_df.empty:
                    st.info("Metrik evaluasi model tidak tersedia.")
                else:
                    col_config = {
                        name: st.column_config.NumberColumn(
                            name, format="%.2f%%" if "%" in str(name) else "%.2f"
                        )
                        for name in eval_df.columns[1:]
                    }
                    st.dataframe(
                        eval_df,
                        hide_index=True,
                        width="stretch",
                        column_config=col_config,
                    )
                    st.caption(
                        "Akurasi (%) = 100% − WAPE (semakin besar semakin baik); "
                        "RMSE, MAE, dan WAPE semakin kecil semakin baik."
                    )

            with chart_card(
                "forecast-feature-importance",
                "Kontribusi fitur (%)",
                "SHAP XGBoost, horizon 1 minggu.",
            ):
                shap_fig = bar_chart(fr.SHAP_H1, "Kontribusi (%)")
                if shap_fig is None:
                    st.info("Data kontribusi fitur tidak tersedia.")
                else:
                    show_chart(shap_fig, height=220)

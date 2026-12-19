"""Halaman Shipping & Logistics: pengiriman, ongkir/logistik, seller, dan proksi kebutuhan stok."""

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

from common import setup, BUCKETS, between_months, bold, card_header, esc, idn, insight, note, show_chart, ym_name
from core.data_contracts import DataContractError
from core.data_loading import dataset_revision, load_dataset
from core.data_views import build_data_views
from core.metrics import aggregate_item_metrics, aggregate_order_metrics, count_items, count_orders, mean_order_metric, order_late_rate
from components.ui import render_kpi_grid, render_page_heading

ctx = setup("Shipping & Logistics")
f_per, active_states = ctx.f_per, ctx.active_states

YM = "order_purchase_yearmonth"
C_BLUE, C_GREEN, C_RED = "#2457A7", "#16796E", "#B34131"
C_ESTIMATE, C_RESERVE, INK = "#686F77", "#9AAABE", "#24282D"
MAP_STOPS = [(22, 121, 110), (194, 164, 111), (179, 65, 49)]
DIST = ["<100 km", "100–300 km", "300–700 km", "700–1.500 km", ">1.500 km"]
WEIGHT = ["<0,5 kg", "0,5–1 kg", "1–3 kg", "3–10 kg", ">10 kg"]
MIN_SELLER_ORDERS = 20     # seller dengan order lebih sedikit tidak diikutkan di ranking late rate
MIN_STATE_ORDERS = 30      # state dengan order lebih sedikit tidak diikutkan di ranking late rate
MIN_CAT_ITEMS = 100        # kategori dengan item lebih sedikit tidak diikutkan di ranking rasio ongkir
SERVICE_Z = 1.65           # faktor tingkat layanan ±95% untuk stok pengaman

LOG_COLS = {"order_id", YM, "delivery_time_days", "delivery_delay_days", "estimated_delivery_days", "is_late",
            "customer_state", "seller_state", "customer_lat", "customer_lng", "seller_lat", "seller_lng",
            "product_category_name_english", "price", "freight_value", "seller_id", "product_weight_g"}


def load_logistics():
    """Baca kolom logistik melalui kontrak transaksi terpusat."""
    return load_dataset("transactions", columns=LOG_COLS)


def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


render_page_heading(
    "Pengiriman dan logistik",
    f"{ym_name(f_per[0])} – {ym_name(f_per[1])} · {len(active_states)} negara bagian tujuan. "
    "Filter bulan hanya berlaku pada grafik atau peta yang dipilih.",
)

try:
    raw = load_logistics()
except DataContractError as exc:
    st.error(str(exc))
    st.stop()
miss = sorted(LOG_COLS - set(raw.columns))
if miss:
    st.error("Kolom berikut tidak ada di data_cleann.csv: " + ", ".join(miss))
    st.stop()

# Filter sidebar yang sama dengan Dashboard: wilayah (state) dan periode
start_month, end_month = f_per
dm = raw[raw["customer_state"].isin(active_states) & raw[YM].between(start_month, end_month)]       # 1 baris = 1 item
if dm.empty:
    st.warning("Tidak ada pengiriman untuk wilayah dan periode ini.")
    st.stop()

data_views = build_data_views(dm, source="real")
dm, do = data_views.items, data_views.orders                                                       # item-level dan order-level
do["delay_bucket"] = pd.cut(do["delivery_delay_days"], bins=[-np.inf, -7, 0, 3, 7, np.inf], labels=BUCKETS)
do["distance_km"] = haversine(do["seller_lat"], do["seller_lng"], do["customer_lat"], do["customer_lng"])
do["distance_bucket"] = pd.cut(do["distance_km"], bins=[0, 100, 300, 700, 1500, np.inf], labels=DIST).astype(str)

MONTH_LIST = sorted(do[YM].dropna().unique())
fragment = getattr(st, "fragment", lambda f: f)     # tiap kartu dirender ulang sendiri saat filternya diubah


def pretty(s):
    return s.astype(str).str.replace("_", " ").str.title()


def no_data(msg="Tidak ada pengiriman bulan ini. Pilih bulan lain atau semua bulan."):
    st.info(msg)


def month_axis():
    return alt.Axis(
        grid=False, labelAngle=0, labelOverlap="greedy", labelSeparation=12,
        labelExpr="['Jan','Feb','Mar','Apr','Mei','Jun','Jul','Agu','Sep','Okt','Nov','Des']"
                  "[toNumber(slice(datum.label,5,7))-1] + ' ' + slice(datum.label,0,4)",
    )


def hbar(df, y, x, color, xtitle, fmt=",.0f", tips=None, sort="-x"):
    """Ranked rows share a numeric column so adjacent values are easy to compare."""
    if sort == "-x":
        sort = alt.EncodingSortField(field=x, op="max", order="descending")
    category = {"state": "Negara bagian", "customer_state": "Tujuan", "seller": "Penjual"}.get(y, "Kategori")
    axis = alt.Axis(labelLimit=132, grid=False, labelOverlap=False)
    if y == "seller":
        axis = alt.Axis(labelExpr="replace(datum.label, 'Seller ', '')", grid=False)
    percent = x in ("late_rate", "rasio")
    precision = ".1f" if percent else fmt
    suffix = "%" if percent else ""
    # Format labels for Indonesian readers while keeping numeric tooltip fields intact.
    value = (f"replace(replace(replace(format(datum['{x}'], '{precision}'), /,/g, '_'), '.', ','), "
             f"/_/g, '.') + '{suffix}'")
    base = alt.Chart(df).encode(
        y=alt.Y(f"{y}:N", sort=sort, title=None, axis=axis),
        tooltip=tips or [alt.Tooltip(f"{y}:N", title=category), alt.Tooltip(f"{x}:Q", title=xtitle, format=fmt)],
    )
    bars = base.mark_bar(size=10).encode(
        x=alt.X(f"{x}:Q", title=None, axis=None,
                scale=alt.Scale(range=[0, alt.ExprRef(expr="max(1, width - 55)")])),
        color=color if isinstance(color, alt.Color) else alt.value(color),
    )
    labels = base.transform_calculate(display_value=value).mark_text(
        align="right", color=INK, fontSize=12,
    ).encode(x=alt.value(alt.ExprRef(expr="width")), text="display_value:N")
    return bars + labels


# =============================== PENGIRIMAN ===============================
@fragment
def chart_actual_vs_estimate():
    with st.container(key="card_ship_est"):
        sel = card_header("Waktu kirim aktual dan estimasi", "s_est", MONTH_LIST, sub="Rata-rata lama pengiriman dalam hari")
        s = between_months(do, YM, sel).groupby(YM).agg(
            Aktual=("delivery_time_days", "mean"), Estimasi=("estimated_delivery_days", "mean")).reset_index()
        if s.empty:
            return no_data()
        a_, e_ = s["Aktual"].mean(), s["Estimasi"].mean()
        n_over = int((s["Aktual"] > s["Estimasi"]).sum())
        note(f"Rata-rata bulanan waktu kirim aktual {bold(idn(a_, 1) + ' hari')}, dengan estimasi {idn(e_, 1)} hari. "
             + (f"Pengiriman {idn(e_ - a_, 1)} hari lebih cepat dari estimasi. " if e_ >= a_ else f"Pengiriman {idn(a_ - e_, 1)} hari lebih lambat dari estimasi. ")
             + (f"Waktu aktual melampaui estimasi pada {n_over} dari {len(s)} bulan." if n_over else "Tidak ada bulan dengan rata-rata melebihi estimasi."))
        s = s.melt(YM, var_name="seri", value_name="hari")
        show_chart(alt.Chart(s).mark_line(point=alt.OverlayMarkDef(size=22, filled=True), strokeWidth=2).encode(
            x=alt.X(f"{YM}:O", title=None, axis=month_axis()), y=alt.Y("hari:Q", title=None, scale=alt.Scale(zero=True), axis=alt.Axis(tickCount=5)),
            color=alt.Color("seri:N", legend=alt.Legend(title=None, orient="top"),
                            scale=alt.Scale(domain=["Aktual", "Estimasi"], range=[C_BLUE, C_ESTIMATE])),
            strokeDash=alt.StrokeDash("seri:N", legend=alt.Legend(title=None, orient="top"),
                                      scale=alt.Scale(domain=["Aktual", "Estimasi"], range=[[1, 0], [5, 4]])),
            tooltip=[alt.Tooltip(f"{YM}:O", title="Bulan"), alt.Tooltip("seri:N", title="Jenis"),
                     alt.Tooltip("hari:Q", title="Hari", format=".1f")]), height=218)


@fragment
def chart_ontime_vs_late():
    with st.container(key="card_ship_ontime"):
        sel = card_header("Ketepatan waktu", "s_ontime", MONTH_LIST, sub="Persentase pesanan per bulan")
        t = aggregate_order_metrics(between_months(do, YM, sel), YM, metrics=("late_rate",))
        t["Terlambat"] = t.pop("late_rate") * 100
        if t.empty:
            return no_data()
        t["Tepat waktu"] = 100 - t["Terlambat"]
        wr, bs = t.loc[t["Terlambat"].idxmax()], t.loc[t["Terlambat"].idxmin()]
        note(f"Rata-rata {bold(idn(t['Tepat waktu'].mean(), 1) + '%')} pesanan tiba tepat waktu. Bulan terburuk {bold(ym_name(wr[YM]))} "
             f"({idn(wr['Terlambat'], 1)}% telat), terbaik {ym_name(bs[YM])} ({idn(bs['Terlambat'], 1)}%).")
        s = t.melt(YM, var_name="status", value_name="persen")
        show_chart(alt.Chart(s).mark_bar().encode(
            x=alt.X(f"{YM}:O", title=None, axis=month_axis()),
            y=alt.Y("persen:Q", stack="zero", title=None, scale=alt.Scale(domain=[0, 100]),
                    axis=alt.Axis(tickCount=5, labelExpr="datum.value + '%'")),
            color=alt.Color("status:N", legend=alt.Legend(title=None, orient="top", direction="horizontal"),
                            scale=alt.Scale(domain=["Tepat waktu", "Terlambat"], range=[C_GREEN, C_RED])),
            tooltip=[alt.Tooltip(f"{YM}:O", title="Bulan"), alt.Tooltip("status:N", title="Status"),
                     alt.Tooltip("persen:Q", title="Persentase (%)", format=".1f")]), height=218)


@fragment
def chart_time_by_state():
    with st.container(key="card_ship_state_time"):
        sel = card_header("Waktu kirim per tujuan", "s_state_time", MONTH_LIST, sub="10 tujuan terlama, rata-rata dalam hari")
        s = (between_months(do, YM, sel).groupby("customer_state")["delivery_time_days"].mean()
             .nlargest(10).rename_axis("state").reset_index(name="hari"))
        if s.empty:
            return no_data()
        nat = between_months(do, YM, sel)["delivery_time_days"].mean()
        note(f"Pengiriman ke {bold(s.iloc[0]['state'])} paling lama, rata-rata {idn(s.iloc[0]['hari'], 1)} hari. "
             f"Durasi ini {idn(s.iloc[0]['hari'] / nat, 1)} kali rata-rata semua tujuan ({idn(nat, 1)} hari). "
             f"Di antara tujuan yang ditampilkan, waktu tersingkat adalah {idn(s['hari'].min(), 1)} hari.")
        show_chart(hbar(s, "state", "hari", C_BLUE, "Rata-rata hari", fmt=".1f"))


@fragment
def chart_late_by_state():
    with st.container(key="card_ship_state_late"):
        sel = card_header("Keterlambatan per tujuan", "s_state_late", MONTH_LIST,
                          sub=f"10 tujuan dengan persentase tertinggi, minimal {MIN_STATE_ORDERS} pesanan")
        s = aggregate_order_metrics(between_months(do, YM, sel), "customer_state",
                                    metrics=("orders", "late_rate"))
        s = s.rename(columns={"orders": "order", "late_rate": "late"})
        s = s[s["order"] >= MIN_STATE_ORDERS]
        if s.empty:
            return no_data(f"Tidak ada tujuan dengan minimal {MIN_STATE_ORDERS} pesanan. Pilih bulan lain atau semua bulan.")
        s["late_rate"] = s["late"] * 100
        s = s.nlargest(10, "late_rate")
        nat = order_late_rate(between_months(do, YM, sel)) * 100
        t0 = s.iloc[0]
        note(f"Persentase keterlambatan tertinggi ada di {bold(t0['customer_state'])} ({idn(t0['late_rate'], 1)}%), "
             + (f"{idn(t0['late_rate'] / nat, 1)} kali " if nat > 0 else "") + f"rata-rata semua tujuan ({idn(nat, 1)}%). "
             f"Di wilayah yang ditampilkan, angkanya berkisar {idn(s['late_rate'].min(), 1)}–{idn(s['late_rate'].max(), 1)}%. "
             "Periksa rute dan estimasi untuk tujuan yang paling sering terlambat.")
        show_chart(hbar(s, "customer_state", "late_rate", C_RED, "Keterlambatan (%)", tips=[
            alt.Tooltip("customer_state:N", title="Negara bagian"), alt.Tooltip("late_rate:Q", title="Keterlambatan (%)", format=".2f"),
            alt.Tooltip("order:Q", title="Pesanan", format=",.0f")]))


@fragment
def chart_delay_buckets():
    with st.container(key="card_ship_bucket"):
        sel = card_header("Selisih dari estimasi", "s_bucket", MONTH_LIST, sub="Jumlah pesanan menurut selisih hari kedatangan")
        c = between_months(do, YM, sel)["delay_bucket"].value_counts().reindex(BUCKETS).fillna(0)
        if c.sum() == 0:
            return no_data()
        s = pd.DataFrame({"kelompok": BUCKETS, "order": c.values})
        tot = c.sum()
        note(f"{bold(idn(c.iloc[:2].sum() / tot * 100, 1) + '%')} pesanan tiba sebelum atau tepat pada estimasi, {idn(c.iloc[2:].sum() / tot * 100, 1)}% terlambat, "
             f"dan {idn(c.iloc[4] / tot * 100, 1)}% telat lebih dari 7 hari (kasus paling parah).")
        status = alt.Color("kelompok:N", legend=None, scale=alt.Scale(
            domain=BUCKETS, range=[C_GREEN, C_GREEN, C_RED, C_RED, C_RED]))
        show_chart(hbar(s, "kelompok", "order", status, "Pesanan", sort=BUCKETS, tips=[
            alt.Tooltip("kelompok:N", title="Waktu tiba"), alt.Tooltip("order:Q", title="Pesanan", format=",.0f"),
        ]), height=157)


@fragment
def chart_late_by_distance():
    with st.container(key="card_ship_dist"):
        sel = card_header("Keterlambatan menurut jarak", "s_dist", MONTH_LIST, sub="Persentase pesanan terlambat menurut jarak kirim")
        s = aggregate_order_metrics(between_months(do, YM, sel), "distance_bucket",
                                    metrics=("orders", "late_rate"))
        s = s.rename(columns={"orders": "order", "late_rate": "late"})
        s = s.set_index("distance_bucket").reindex(DIST).dropna().reset_index()
        if s.empty:
            return no_data()
        s["late_rate"] = s["late"] * 100
        a0, z0 = s.iloc[0], s.iloc[-1]
        if len(s) < 2:
            note(f"Hanya ada satu kelompok jarak ({esc(a0['distance_bucket'])}) dengan keterlambatan {idn(a0['late_rate'], 1)}%.")
        else:
            note(f"Persentase keterlambatan {idn(a0['late_rate'], 1)}% pada jarak {esc(a0['distance_bucket'])} dan {bold(idn(z0['late_rate'], 1) + '%')} pada {esc(z0['distance_bucket'])}"
                 + (f" ({idn(z0['late_rate'] / a0['late_rate'], 1)}×). " if a0["late_rate"] > 0 else ". ")
                 + ("Makin jauh jarak penjual ke pembeli, makin tinggi risiko telat." if s["late_rate"].is_monotonic_increasing
                    else "Polanya tidak naik konsisten, jadi jarak bukan satu-satunya penyebab keterlambatan."))
        show_chart(hbar(s, "distance_bucket", "late_rate", C_RED, "Keterlambatan (%)", sort=DIST, tips=[
            alt.Tooltip("distance_bucket:N", title="Jarak"), alt.Tooltip("late_rate:Q", title="Keterlambatan (%)", format=".2f"),
            alt.Tooltip("order:Q", title="Pesanan", format=",.0f")]), height=157)


# ========================== LOGISTIK & ONGKOS KIRIM ==========================
@fragment
def chart_freight_by_state():
    with st.container(key="card_log_freight_state"):
        sel = card_header("Ongkir per tujuan", "s_freight_state", MONTH_LIST, sub="Rata-rata per barang (R$), 10 tujuan termahal")
        s = (between_months(dm, YM, sel).groupby("customer_state")["freight_value"].mean()
             .nlargest(10).rename_axis("state").reset_index(name="ongkir"))
        if s.empty:
            return no_data()
        nat = between_months(dm, YM, sel)["freight_value"].mean()
        note(f"Ongkir ke {bold(s.iloc[0]['state'])} paling mahal, rata-rata R$ {idn(s.iloc[0]['ongkir'], 2)} per barang, "
             f"{idn(s.iloc[0]['ongkir'] / nat, 1)} kali rata-rata semua tujuan (R$ {idn(nat, 2)}).")
        show_chart(hbar(s, "state", "ongkir", C_BLUE, "Ongkir rata-rata (R$)", fmt=".2f"))


@fragment
def chart_freight_ratio():
    with st.container(key="card_log_freight_ratio"):
        sel = card_header("Rasio ongkir terhadap harga", "s_freight_ratio", MONTH_LIST,
                          sub=f"Persentase per kategori, minimal {MIN_CAT_ITEMS} barang")
        g = between_months(dm, YM, sel).groupby("product_category_name_english").agg(
            ongkir=("freight_value", "sum"), harga=("price", "sum"), item=("order_id", "count")).reset_index()
        g = g[(g["item"] >= MIN_CAT_ITEMS) & (g["harga"] > 0)]
        if g.empty:
            return no_data(f"Tidak ada kategori dengan minimal {MIN_CAT_ITEMS} barang. Pilih bulan lain atau semua bulan.")
        g["rasio"] = g["ongkir"] / g["harga"] * 100
        g = g.nlargest(10, "rasio")
        g["kategori"] = pretty(g["product_category_name_english"])
        dd = between_months(dm, YM, sel)
        ov = dd["freight_value"].sum() / dd["price"].sum() * 100
        g0 = g.iloc[0]
        note(f"Pada {bold(g0['kategori'])}, ongkir setara {idn(g0['rasio'], 1)}% dari harga barang (rata-rata semua kategori {idn(ov, 1)}%). "
             "Pertimbangkan paket produk atau subsidi ongkir untuk kategori ini.")
        show_chart(hbar(g, "kategori", "rasio", C_BLUE, "Ongkir / harga (%)", tips=[
            alt.Tooltip("kategori:N", title="Kategori"), alt.Tooltip("rasio:Q", title="Ongkir / harga (%)", format=".1f"),
            alt.Tooltip("item:Q", title="Barang", format=",.0f")]))


@fragment
def chart_freight_by_weight():
    with st.container(key="card_log_freight_weight"):
        sel = card_header("Ongkir menurut berat", "s_freight_weight", MONTH_LIST, sub="Rata-rata per barang (R$)")
        d_ = between_months(dm, YM, sel).copy()
        d_["berat"] = pd.cut(d_["product_weight_g"], bins=[0, 500, 1000, 3000, 10000, np.inf], labels=WEIGHT).astype(str)
        s = d_.groupby("berat").agg(ongkir=("freight_value", "mean"), item=("order_id", "count")).reindex(WEIGHT).dropna().reset_index()
        if s.empty:
            return no_data()
        a0, z0 = s.iloc[0], s.iloc[-1]
        if len(s) < 2:
            note(f"Hanya ada satu kelompok berat ({esc(a0['berat'])}) dengan ongkir rata-rata R$ {idn(a0['ongkir'], 2)}.")
        else:
            note(f"Ongkir rata-rata R$ {idn(a0['ongkir'], 2)} untuk {esc(a0['berat'])} dan {bold('R$ ' + idn(z0['ongkir'], 2))} untuk {esc(z0['berat'])}"
                 + (f" ({idn(z0['ongkir'] / a0['ongkir'], 1)}×). " if a0["ongkir"] > 0 else ". ")
                 + ("Ongkir meningkat seiring berat barang pada data ini." if s["ongkir"].is_monotonic_increasing else "Ongkir tidak selalu meningkat seiring berat barang. Periksa juga jarak dan volume paket."))
        show_chart(hbar(s, "berat", "ongkir", C_BLUE, "Ongkir rata-rata (R$)", sort=WEIGHT, fmt=".2f", tips=[
            alt.Tooltip("berat:N", title="Berat"), alt.Tooltip("ongkir:Q", title="Ongkir rata-rata (R$)", format=".2f"),
            alt.Tooltip("item:Q", title="Barang", format=",.0f")]))


@fragment
def chart_origin_state():
    with st.container(key="card_log_origin"):
        sel = card_header("Asal pengiriman", "s_origin", MONTH_LIST, sub="Jumlah pesanan menurut 10 wilayah asal terbesar")
        s = between_months(do, YM, sel)["seller_state"].value_counts().head(10).rename_axis("state").reset_index(name="order")
        if s.empty:
            return no_data()
        tot_o = len(between_months(do, YM, sel))
        sh3 = s.head(3)["order"].sum() / tot_o * 100
        note(f"{bold(s.iloc[0]['state'])} adalah asal {idn(s.iloc[0]['order'] / tot_o * 100, 1)}% pengiriman. Tiga wilayah asal terbesar "
             f"({', '.join(s.head(3)['state'])}) mencakup {idn(sh3, 1)}%."
             + (" Periksa waktu kirim ke tujuan yang jauh dari ketiga wilayah ini." if sh3 > 70 else ""))
        show_chart(hbar(s, "state", "order", C_BLUE, "Pesanan"))


# ================================== SELLER ==================================
def seller_table(d_):
    g = aggregate_order_metrics(d_, "seller_id", metrics=("orders", "late_rate"))
    g = g.rename(columns={"orders": "order", "late_rate": "late"})
    g["late_rate"] = g["late"] * 100
    g["seller"] = "Seller " + g["seller_id"].astype(str).str[:6]
    return g


@fragment
def chart_top_sellers():
    with st.container(key="card_sel_top"):
        sel = card_header("Penjual dengan pesanan terbanyak", "s_top_seller", MONTH_LIST, sub="10 penjual teratas menurut jumlah pesanan")
        g = seller_table(between_months(do, YM, sel))
        if g.empty:
            return no_data()
        full = g
        g = g.nlargest(10, "order")
        tot = full["order"].sum()
        ov = (full["order"] * full["late_rate"]).sum() / tot
        tl = (g["order"] * g["late_rate"]).sum() / g["order"].sum()
        seller = g.iloc[0]["seller"].replace("Seller ", "Penjual ")
        note(f"Sepuluh penjual teratas menangani {idn(g['order'].sum() / tot * 100, 1)}% dari pesanan di antara {idn(len(full))} penjual. "
             f"{bold(seller)} menangani paling banyak ({idn(g.iloc[0]['order'])} pesanan). "
             f"Persentase keterlambatan mereka {idn(tl, 1)}%, dibandingkan dengan {idn(ov, 1)}% untuk semua penjual. "
             + ("Kelompok ini lebih sering terlambat." if tl > ov * 1.1 else "Kelompok ini lebih tepat waktu." if tl < ov * 0.9 else "Keduanya sebanding."))
        show_chart(hbar(g, "seller", "order", C_BLUE, "Pesanan", tips=[
            alt.Tooltip("seller:N", title="Penjual"), alt.Tooltip("order:Q", title="Pesanan", format=",.0f"),
            alt.Tooltip("late_rate:Q", title="Keterlambatan (%)", format=".2f")]))


@fragment
def chart_late_sellers():
    with st.container(key="card_sel_late"):
        sel = card_header("Keterlambatan per penjual", "s_late_seller", MONTH_LIST,
                          sub=f"10 persentase tertinggi, minimal {MIN_SELLER_ORDERS} pesanan")
        g = seller_table(between_months(do, YM, sel))
        g = g[g["order"] >= MIN_SELLER_ORDERS]
        if g.empty:
            return no_data(f"Tidak ada penjual dengan minimal {MIN_SELLER_ORDERS} pesanan. Pilih bulan lain atau semua bulan.")
        n_q = len(g)
        ov = between_months(do, YM, sel)["is_late"].mean() * 100
        g = g.nlargest(10, "late_rate")
        g0 = g.iloc[0]
        seller = g0["seller"].replace("Seller ", "Penjual ")
        note(f"Dari {idn(n_q)} penjual dengan minimal {MIN_SELLER_ORDERS} pesanan, {bold(seller)} paling sering terlambat "
             f"({idn(g0['late_rate'], 1)}% dari {idn(g0['order'])} pesanan)"
             + (f", {idn(g0['late_rate'] / ov, 1)} kali rata-rata platform ({idn(ov, 1)}%)." if ov > 0 else ".")
             + f" Persentase keterlambatan berkisar {idn(g['late_rate'].min(), 1)}–{idn(g['late_rate'].max(), 1)}%. "
             "Prioritaskan kelompok ini untuk evaluasi pengiriman.")
        show_chart(hbar(g, "seller", "late_rate", C_RED, "Keterlambatan (%)", tips=[
            alt.Tooltip("seller:N", title="Penjual"), alt.Tooltip("late_rate:Q", title="Keterlambatan (%)", format=".2f"),
            alt.Tooltip("order:Q", title="Pesanan", format=",.0f")]))


# ============================ STOK (PROKSI PERMINTAAN) ============================
@fragment
def chart_units_by_category():
    with st.container(key="card_stock_units"):
        sel = card_header("Unit terjual per kategori", "s_units", MONTH_LIST, sub="10 kategori dengan penjualan terbanyak dalam unit")
        s = aggregate_item_metrics(between_months(dm, YM, sel), "product_category_name_english",
                                   metrics=("item_count",))
        s = s.set_index("product_category_name_english")["item_count"].nlargest(10).rename_axis("kategori").reset_index(name="unit")
        if s.empty:
            return no_data()
        s["kategori"] = pretty(s["kategori"])
        tot_u = count_items(between_months(dm, YM, sel))
        note(f"{bold(s.iloc[0]['kategori'])} terlaris ({idn(s.iloc[0]['unit'])} unit, {idn(s.iloc[0]['unit'] / tot_u * 100, 1)}% dari seluruh unit). "
             f"Tiga kategori teratas menyumbang {idn(s.head(3)['unit'].sum() / tot_u * 100, 1)}%. Prioritaskan ketersediaan stok di sini.")
        show_chart(hbar(s, "kategori", "unit", C_BLUE, "Unit terjual"))


@fragment
def chart_safety_stock():
    with st.container(key="card_stock_safety"):
        sel = card_header("Estimasi stok bulanan", "s_safety", MONTH_LIST,
                          sub="Penjualan rata-rata ditambah stok pengaman, dalam unit")
        d_ = between_months(dm, YM, sel)
        if d_[YM].nunique() < 2:
            return no_data("Pilih Semua bulan. Perhitungan stok pengaman memerlukan minimal dua bulan data.")
        u = aggregate_item_metrics(d_, ["product_category_name_english", YM], metrics=("item_count",))
        u = u.set_index(["product_category_name_english", YM])["item_count"].unstack(fill_value=0)
        u = u.loc[u.sum(axis=1).nlargest(10).index]
        s = pd.DataFrame({"kategori": pretty(pd.Series(u.index)).values,
                          "Rata-rata unit/bulan": u.mean(axis=1).values,
                          "Stok pengaman": (SERVICE_Z * u.std(axis=1, ddof=0)).values}).melt(
            "kategori", var_name="komponen", value_name="unit")
        avg_u, safe_u = u.mean(axis=1), SERVICE_Z * u.std(axis=1, ddof=0)
        k0, kv = (avg_u + safe_u).idxmax(), (safe_u / avg_u).idxmax()
        nm = lambda k: pretty(pd.Series([k])).iloc[0]
        note(f"{bold(nm(k0))} membutuhkan stok terbesar, sekitar {idn(avg_u[k0])} unit/bulan ditambah {idn(safe_u[k0])} unit stok pengaman. "
             f"Permintaan paling berfluktuasi ada di {nm(kv)} (stok pengaman {idn(safe_u[kv] / avg_u[kv] * 100, 0)}% dari rata-rata bulanan), sehingga cadangannya relatif paling besar.")
        show_chart(alt.Chart(s).mark_bar(size=12).encode(
            y=alt.Y("kategori:N", sort=alt.EncodingSortField(field="unit", op="sum", order="descending"), title=None,
                    axis=alt.Axis(labelLimit=170)),
            x=alt.X("unit:Q", title=None, stack="zero"),
            color=alt.Color("komponen:N", legend=alt.Legend(title=None, orient="top", columns=1),
                            scale=alt.Scale(domain=["Rata-rata unit/bulan", "Stok pengaman"], range=[C_BLUE, C_RESERVE])),
            tooltip=[alt.Tooltip("kategori:N", title="Kategori"), alt.Tooltip("komponen:N", title="Komponen"),
                     alt.Tooltip("unit:Q", title="Unit", format=",.0f")]))


# =============================== PETA PENGIRIMAN ===============================
BR_LAT, BR_LNG = (-34.0, 6.0), (-74.0, -34.0)    # kotak batas Brasil; titik di luar ini = koordinat salah di dataset
BR_VIEW = pdk.ViewState(latitude=-14.5, longitude=-52.0, zoom=2.4, pitch=0)
TIP_STYLE = {"backgroundColor": INK, "color": "#FFFFFF", "fontSize": "13px", "borderRadius": "4px",
             "padding": "8px 12px", "lineHeight": "1.5", "fontFamily": "IBM Plex Sans, sans-serif"}
GREY = [156, 163, 175]


@st.cache_data(show_spinner=False)
def state_centroids(transactions_revision):
    """Titik tengah tiap state (median koordinat customer + seller, setelah titik di luar Brasil dibuang)."""
    r = load_logistics()
    c = r[["customer_state", "customer_lat", "customer_lng"]].set_axis(["state", "lat", "lng"], axis=1)
    sl = r[["seller_state", "seller_lat", "seller_lng"]].set_axis(["state", "lat", "lng"], axis=1)
    p = pd.concat([c, sl]).dropna()
    p = p[p["lat"].between(*BR_LAT) & p["lng"].between(*BR_LNG)]
    return p.groupby("state")[["lat", "lng"]].median()


def rate_color(t):
    """Skala hijau kebiruan, pasir, dan merah untuk t di 0..1 (NaN -> abu-abu)."""
    if pd.isna(t):
        return GREY
    stops = MAP_STOPS
    t = float(np.clip(t, 0, 1)) * 2
    i = min(int(t), 1)
    f = t - i
    a, b = stops[i], stops[i + 1]
    return [int(a[k] + (b[k] - a[k]) * f) for k in range(3)]


def scale01(v, lo, hi):
    return (v - lo) / (hi - lo) if hi > lo else 0.5


def show_map(deck, height=355):
    for kw in ({"width": "stretch", "height": height}, {"use_container_width": True, "height": height},
               {"use_container_width": True}):
        try:
            return st.pydeck_chart(deck, **kw)
        except TypeError:          # Streamlit versi lama
            continue


def map_legend(lo, hi, label="Pesanan terlambat"):
    # A continuous ramp represents the range in this map only.
    ramp = ", ".join(f"rgb{stop}" for stop in MAP_STOPS)
    st.markdown(
        '<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;font-size:13px;'
        'font-variant-numeric:tabular-nums;color:var(--olist-text-secondary,#49515a)">'
        f'<span>{label}</span><strong>{idn(lo, 1)}%</strong>'
        f'<span aria-hidden="true" style="flex:1 1 56px;max-width:144px;height:7px;'
        f'background:linear-gradient(90deg,{ramp})"></span>'
        f'<strong>{idn(hi, 1)}%</strong></div>', unsafe_allow_html=True)


@fragment
def map_late_by_state():
    with st.container(key="card_map_state"):
        sel = card_header("Keterlambatan per wilayah", "s_map_state", MONTH_LIST,
                          sub="Luas lingkaran mewakili jumlah pesanan.")
        s = aggregate_order_metrics(between_months(do, YM, sel), "customer_state",
                                    metrics=("orders", "late_rate", "avg_delivery_delay_days"))
        s = s.rename(columns={"late_rate": "late", "avg_delivery_delay_days": "delay"})
        s = s.join(state_centroids(dataset_revision("transactions")), on="customer_state", how="inner")
        if s.empty:
            return no_data()
        s["late"] *= 100
        ok = s["orders"] >= MIN_STATE_ORDERS
        lo, hi = (s.loc[ok, "late"].min(), s.loc[ok, "late"].max()) if ok.any() else (0, 0)
        s["color"] = [rate_color(scale01(r, lo, hi)) if o else GREY for r, o in zip(s["late"], ok)]
        s["radius"] = np.sqrt(s["orders"]) * 1000
        s["tip"] = [f"<b>{r.customer_state}</b><br/>Pesanan &nbsp; {idn(r.orders)}<br/>Terlambat &nbsp; {idn(r.late, 1)}%"
                    f"<br/>Selisih rata-rata &nbsp; {idn(r.delay, 1)} hari"
                    + ("" if o else f"<br/><i>Kurang dari {MIN_STATE_ORDERS} pesanan</i>")
                    for r, o in zip(s.itertuples(), ok)]
        layer = pdk.Layer("ScatterplotLayer", s, get_position="[lng, lat]", get_radius="radius", get_fill_color="color",
                          get_line_color=[255, 255, 255], line_width_min_pixels=1, stroked=True, opacity=.8,
                          radius_min_pixels=7, radius_max_pixels=55, pickable=True)
        show_map(pdk.Deck(layers=[layer], initial_view_state=BR_VIEW, map_style="light",
                          tooltip={"html": "{tip}", "style": TIP_STYLE}))
        if ok.any():
            map_legend(lo, hi)
            top = s[ok].nlargest(1, "late").iloc[0]
            big = s.loc[s["orders"].idxmax()]
            insight(f"Persentase keterlambatan tertinggi ada di {bold(top.customer_state)} ({idn(top.late, 1)}%), sedangkan volume terbesar di "
                    f"{bold(big.customer_state)} ({idn(big.orders)} pesanan, dengan keterlambatan {idn(big.late, 1)}%). "
                    f"Lingkaran abu-abu menandai wilayah dengan kurang dari {MIN_STATE_ORDERS} pesanan.")


@fragment
def map_flows():
    with st.container(key="card_map_flow"):
        sel = card_header("Rute penjual ke pembeli", "s_map_flow", MONTH_LIST,
                          sub="Ketebalan garis mewakili jumlah pesanan.")
        # Keep both maps aligned while retaining the route selector below the map.
        map_panel = st.container()
        n = st.slider("Jumlah rute teratas", 10, 60, 30, step=5, key="s_map_flow_n")
        d_ = between_months(do, YM, sel)
        d_ = d_[d_["seller_state"] != d_["customer_state"]]          # rute dalam state yang sama tidak digambar
        f = aggregate_order_metrics(d_, ["seller_state", "customer_state"],
                                    metrics=("orders", "late_rate"))
        f = f.rename(columns={"late_rate": "late"}).nlargest(n, "orders")
        cen = state_centroids(dataset_revision("transactions"))
        f = (f.join(cen.add_prefix("s_"), on="seller_state").join(cen.add_prefix("c_"), on="customer_state")
             .dropna().reset_index(drop=True))
        if f.empty:
            return no_data()
        f["late"] *= 100
        lo, hi = f["late"].min(), f["late"].max()
        f["color"] = [rate_color(scale01(v, lo, hi)) + [190] for v in f["late"]]
        f["width"] = 1.5 + 8 * np.sqrt(f["orders"] / f["orders"].max())
        f["tip"] = [f"<b>{r.seller_state} → {r.customer_state}</b><br/>Pesanan &nbsp; {idn(r.orders)}"
                    f"<br/>Terlambat &nbsp; {idn(r.late, 1)}%" for r in f.itertuples()]
        nodes = cen.loc[sorted(set(f["seller_state"]) | set(f["customer_state"]))].reset_index()
        nodes["tip"] = "<b>" + nodes["state"] + "</b>"
        arcs = pdk.Layer("ArcLayer", f, get_source_position="[s_lng, s_lat]", get_target_position="[c_lng, c_lat]",
                         get_source_color="color", get_target_color="color", get_width="width", pickable=True)
        dots = pdk.Layer("ScatterplotLayer", nodes, get_position="[lng, lat]", get_radius=1, radius_min_pixels=4,
                         get_fill_color=[55, 65, 81], pickable=True)
        with map_panel:
            show_map(pdk.Deck(layers=[arcs, dots], initial_view_state=pdk.ViewState(
                latitude=-14.5, longitude=-52.0, zoom=2.4, pitch=25), map_style="light",
                tooltip={"html": "{tip}", "style": TIP_STYLE}))
            map_legend(lo, hi)
        t, hr = f.iloc[0], f.loc[f["late"].idxmax()]
        insight(f"Rute terpadat adalah {bold(t.seller_state + ' → ' + t.customer_state)} ({idn(t.orders)} pesanan, dengan keterlambatan {idn(t.late, 1)}%). "
                f"{len(f)} rute teratas mencakup {idn(f['orders'].sum() / max(len(d_), 1) * 100, 1)}% pesanan antarwilayah. "
                f"Keterlambatan tertinggi ada di rute {bold(hr.seller_state + ' → ' + hr.customer_state)} ({idn(hr.late, 1)}%). "
                "Peta hanya menampilkan rute antarwilayah.")


# ================================== TATA LETAK ==================================
with st.container(key="shipping-page"):
    render_kpi_grid([
        ("Pesanan terkirim", idn(count_orders(do))),
        ("Waktu kirim rata-rata", idn(mean_order_metric(do, "delivery_time_days"), 1) + " hari"),
        ("Pesanan terlambat", idn(order_late_rate(do) * 100, 2) + "%"),
        ("Ongkir rata-rata per barang", "R$ " + idn(dm["freight_value"].mean(), 2)),
    ])

    # Render every tab so per-chart month selections survive switching sections.
    delivery, maps, freight, sellers, stock = st.tabs([
        "Pengiriman", "Peta & rute", "Ongkos kirim", "Penjual", "Estimasi stok",
    ])
    with delivery:
        # Compare the monthly trend first, then destinations and delay bands.
        left, right = st.columns([1.4, 1])
        with left:
            chart_actual_vs_estimate()
        with right:
            chart_ontime_vs_late()

        left, right = st.columns(2)
        with left:
            chart_time_by_state()
        with right:
            chart_late_by_state()

        left, right = st.columns(2)
        with left:
            chart_delay_buckets()
        with right:
            chart_late_by_distance()

    with maps:
        left, right = st.columns(2)
        with left:
            map_late_by_state()
        with right:
            map_flows()

    with freight:
        c1, c2, c3 = st.columns([1, 1.23, 1])
        with c1:
            chart_freight_by_state()
        with c2:
            chart_freight_ratio()
        with c3:
            chart_freight_by_weight()

    with sellers:
        c1, c2, c3 = st.columns(3)
        with c1:
            chart_origin_state()
        with c2:
            chart_top_sellers()
        with c3:
            chart_late_sellers()

    with stock:
        st.caption(
            "Olist tidak mencatat stok aktual. Estimasi ini memakai volume penjualan. "
            "Stok pengaman dihitung dari 1,65 × simpangan baku unit bulanan (tingkat layanan sekitar 95%)."
        )
        left, right = st.columns(2)
        with left:
            chart_units_by_category()
        with right:
            chart_safety_stock()

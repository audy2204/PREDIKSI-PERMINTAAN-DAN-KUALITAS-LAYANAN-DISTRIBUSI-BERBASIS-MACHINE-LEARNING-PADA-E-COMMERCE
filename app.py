## Halaman awal: Dashboard Operasional.
import html
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from common import (setup, BUCKETS, CLEAN_COLS, STATES, bold, card_header_ym, chg, filter_ym, idn, insight,
                    load_clean, note, show_chart, trend_text, ym_name)
from core.data_contracts import DataContractError
from core.data_loading import dataset_revision, load_dataset
from core.data_views import build_data_views
from core.metrics import (aggregate_item_metrics, aggregate_order_metrics, count_orders,
                          mean_order_metric, order_late_rate, sum_item_revenue)
from components.ui import render_page_heading

ctx = setup("Dashboard")
f_state, f_per = ctx.f_state, ctx.f_per

# Urutan kategori untuk grafik EDA (bucket sama seperti di notebook)
DIST = ["<100", "100-300", "300-700", "700-1500", ">1500"]
DAYS = ["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"]

def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))

def obar(data, x, y, order, ytitle=None, color="#1F5FBF", ydomain=None):
    return alt.Chart(data).mark_bar(color=color).encode(
        x=alt.X(x, sort=order, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(y, title=ytitle, scale=alt.Scale(domain=ydomain) if ydomain else alt.Undefined),
        tooltip=[x, y])

def hbin(s, lo, hi, bins=30):
    # Histogram sederhana: nilai di luar [lo, hi] digabung ke ujung
    cnt, edges = np.histogram(s.dropna().clip(lo, hi), bins=bins, range=(lo, hi))
    return pd.Series(cnt, index=edges[:-1].round(0).astype(int))

try:
    raw = load_clean()
except DataContractError as exc:
    st.error(str(exc))
    st.stop()
if raw is None:
    st.error("Berkas transaksi tidak ditemukan. Simpan data_cleann.csv "
             "di folder data/.")
    st.stop()
miss = sorted(CLEAN_COLS - set(raw.columns))
if miss:
    st.error("Kolom berikut tidak ada di data_cleann.csv: " + ", ".join(miss))
    st.stop()

# Menggunakan filter dari sidebar (f_state dan f_per / bulan)
# Konversi f_per (tuple start/end string bulan) menjadi filter dataframe raw
start_month, end_month = f_per
active_states_clean = f_state if f_state else STATES
dm = raw[raw["customer_state"].isin(active_states_clean) & raw["order_purchase_yearmonth"].between(start_month, end_month)]

if dm.empty:
    st.warning("Tidak ada transaksi untuk cakupan wilayah dan periode ini. Periksa berkas transaksi.")
    st.stop()

# Pertahankan seluruh baris item; view order memakai aturan deduplikasi yang sama seperti sebelumnya.
data_views = build_data_views(dm, source="real")
dm, do = data_views.items, data_views.orders
do["delay_bucket"] = pd.cut(do["delivery_delay_days"], bins=[-np.inf, -7, 0, 3, 7, np.inf], labels=BUCKETS)
do["distance_km"] = haversine(do["seller_lat"], do["seller_lng"], do["customer_lat"], do["customer_lng"])
do["distance_bucket"] = pd.cut(do["distance_km"], bins=[0, 100, 300, 700, 1500, np.inf], labels=DIST)
do["same_state"] = do["customer_state"] == do["seller_state"]

def fmt_delta(change, unit="%", higher_is_better=True, digits=2):
    """Ubah angka perubahan menjadi (teks, panah, baik/buruk); None bila tidak ada pembanding."""
    if change is None or pd.isna(change):
        return None
    up = change >= 0
    return (("+" if up else "-") + idn(abs(change), digits) + unit, "↗" if up else "↘", up == higher_is_better)

def kpi_card(label, value, delta, comparison):
    change = "Tidak ada pembanding"
    if delta:
        text, _, good = delta
        tone = "up" if good else "down"
        if text.endswith(" pp"):
            text = text[:-3] + ' <abbr title="poin persentase">pp</abbr>'
        change = f'<span class="kpi-d {tone}">{text}</span> {comparison}'
    return (f'<article class="olist-dashboard-kpi"><div class="kpi-lbl">{label}</div>'
            f'<div class="kpi-val">{value}</div><div class="kpi-bot">{change}</div></article>')


def mom_change(series, pct=True):
    """Perubahan bulan terakhir vs bulan sebelumnya (series berindeks bulan). None bila < 2 bulan."""
    s = series.sort_index()
    if len(s) < 2:
        return None
    a, b = s.iloc[-1], s.iloc[-2]
    if pct:
        return None if b == 0 else (a / b - 1) * 100
    return a - b

ym = "order_purchase_yearmonth"
m_orders = aggregate_order_metrics(do, ym, metrics=("orders",)).set_index(ym)["orders"]
m_rev = aggregate_item_metrics(dm, ym, metrics=("revenue",)).set_index(ym)["revenue"]
m_late = aggregate_order_metrics(do, ym, metrics=("late_rate",)).set_index(ym)["late_rate"] * 100
m_score = aggregate_order_metrics(do, ym, metrics=("avg_review_score",)).set_index(ym)["avg_review_score"]
delay_mean = mean_order_metric(do, "delivery_delay_days")

render_page_heading(
    "Dashboard",
    f"{ym_name(start_month)} – {ym_name(end_month)} · {len(active_states_clean)} negara bagian di Brasil",
)

# Totals cover the whole period. Only the first four changes compare months.
periods = sorted(m_orders.index)
comparison = ""
if len(periods) > 1:
    current, previous = (ym_name(periods[i]) for i in (-1, -2))
    if current[-4:] == previous[-4:]:
        current = current.split()[0]
    comparison = f"· {current} vs {previous}"
cards = [
    kpi_card("Pesanan terkirim", idn(count_orders(do)), fmt_delta(mom_change(m_orders)), comparison),
    kpi_card("Pendapatan kotor", "R$ " + idn(sum_item_revenue(dm) / 1e6, 2) + " jt",
             fmt_delta(mom_change(m_rev)), comparison),
    kpi_card("Pesanan terlambat", idn(order_late_rate(do) * 100, 2) + "%",
             fmt_delta(mom_change(m_late, pct=False), " pp", higher_is_better=False), comparison),
    kpi_card("Skor ulasan", idn(mean_order_metric(do, "avg_review_score"), 2) + " / 5",
             fmt_delta(mom_change(m_score, pct=False), "", digits=2), comparison),
    kpi_card("Waktu kirim rata-rata", idn(mean_order_metric(do, "delivery_time_days"), 1) + " hari",
             fmt_delta(delay_mean, " hari", higher_is_better=False, digits=1), "· selisih dari estimasi"),
]
st.markdown('<section class="olist-dashboard-kpi-grid">' + "".join(cards) + "</section>", unsafe_allow_html=True)

# ===================== GRAFIK =====================
YM = "order_purchase_yearmonth"
MONTH_LIST = sorted(do[YM].dropna().unique())
C_BLUE, C_GREEN, C_RED = "#396BB0", "#107867", "#B34131"
fragment = getattr(st, "fragment", lambda f: f)     # tiap kartu dirender ulang sendiri saat filternya diubah


def pretty(s):
    return s.astype(str).str.replace("_", " ").str.title()


def no_data():
    st.info("Tidak ada data pada periode ini. Pilih bulan lain atau kembali ke semua periode.")


# Indonesian separators apply to printed ticks. Keep the numeric data untouched.
COUNT_LABEL = "replace(format(datum.value, ',.0f'), /,/g, '.')"
REVENUE_LABEL = ("datum.value >= 1000000 ? replace(format(datum.value / 1000000, '.2~f'), '.', ',') + ' jt' "
                 ": datum.value >= 1000 ? replace(format(datum.value / 1000, '.1~f'), '.', ',') + ' rb' "
                 ": replace(format(datum.value, '.2~f'), '.', ',')")


def month_axis():
    # Only shorten the printed ticks. Tooltips retain the full source month.
    return alt.Axis(labelAngle=0, labelOverlap="greedy", labelSeparation=14,
                    labelExpr="['Jan','Feb','Mar','Apr','Mei','Jun','Jul','Agu','Sep','Okt','Nov','Des']"
                              "[toNumber(slice(datum.label,5,7))-1] + ' ' + slice(datum.label,2,4)")


def trend(df, x, y, color, ytitle, fmt=",.0f", zero=True, area=True):
    base = alt.Chart(df).encode(
        x=alt.X(f"{x}:O", title=None, axis=month_axis()),
        y=alt.Y(f"{y}:Q", title=None, scale=alt.Scale(zero=zero),
                axis=alt.Axis(tickCount=5, labelExpr=COUNT_LABEL if fmt == ",.0f" else "replace(datum.label, '.', ',')")),
        tooltip=[alt.Tooltip(f"{x}:O", title="Bulan"), alt.Tooltip(f"{y}:Q", title=ytitle, format=fmt)])
    if not area:      # garis saja: sumbu Y boleh tidak mulai dari 0 (cocok untuk skor 1-5)
        return base.mark_line(color=color, strokeWidth=2.2, point={"color": color, "size": 18})
    return base.mark_area(color=color, opacity=.08, line={"color": color, "strokeWidth": 2.5},
                          point={"color": color, "size": 18})


def hbar(df, y, x, color, xtitle, fmt=",.0f", tips=None):
    # Reserve a numeric column on the right. The original frame still powers
    # both the bars and hover details, including every category and its rank.
    base = alt.Chart(df).encode(
        y=alt.Y(f"{y}:N", sort=df.sort_values(x, ascending=False, kind="stable")[y].tolist(), title=None,
                axis=alt.Axis(labelLimit=125, labelOverlap=False, labelAlign="right",
                              labelFlush=False, labelPadding=8, labelColor="#34404B")),
        tooltip=tips or [alt.Tooltip(f"{y}:N", title="Kategori"), alt.Tooltip(f"{x}:Q", title=xtitle, format=fmt)])
    bars = base.mark_bar(color=color, size=10).encode(
        x=alt.X(f"{x}:Q", axis=None, scale=alt.Scale(range=[0, alt.ExprRef(expr="max(1,width-58)")], nice=False)))
    labels = (base.transform_calculate(display_value=f"replace(format(datum.{x}, ',.0f'), /,/g, '.')")
              .mark_text(align="right", baseline="middle", color="#202933", fontSize=13, fontWeight=500)
              .encode(x=alt.value("width"), text="display_value:N"))
    return bars + labels


@fragment
def chart_order_revenue():
    with st.container(key="card_order"):
        sel = card_header_ym(
            "Pesanan dan pendapatan bulanan", "f_order", MONTH_LIST,
            sub='<span class="series-key">Pesanan · kiri</span>'
                '<span class="series-key line">Pendapatan kotor (R$) · kanan</span>')
        o = aggregate_order_metrics(filter_ym(do, YM, sel), YM, metrics=("orders",)).set_index(YM)["orders"].rename("order")
        r = aggregate_item_metrics(filter_ym(dm, YM, sel), YM, metrics=("revenue",)).set_index(YM)["revenue"]
        s = pd.concat([o, r], axis=1).fillna(0).reset_index()
        if s.empty:
            return no_data()
        pk = s.loc[s["order"].idxmax()]
        txt = f"Pesanan terbanyak tercatat pada {bold(ym_name(pk[YM]))} ({idn(pk['order'])} pesanan)."
        if len(s) > 1:
            f0, l0 = s.iloc[0], s.iloc[-1]
            txt += (f" Dari {ym_name(f0[YM])} ke {ym_name(l0[YM])}, jumlah pesanan {chg(l0['order'], f0['order'])} "
                    f"dan pendapatan kotor {chg(l0['revenue'], f0['revenue'])}.")
        note(txt)
        bx = alt.Chart(s).encode(x=alt.X(f"{YM}:O", title=None, axis=month_axis()))
        tips = [alt.Tooltip(f"{YM}:O", title="Bulan"),
                alt.Tooltip("order:Q", title="Pesanan", format=",.0f"),
                alt.Tooltip("revenue:Q", title="Pendapatan kotor (R$)", format=",.0f")]
        show_chart(alt.layer(
            bx.mark_bar(color=C_BLUE, opacity=1, cornerRadiusEnd=1).encode(
                y=alt.Y("order:Q", title=None,
                        axis=alt.Axis(labelExpr=COUNT_LABEL, labelColor=C_BLUE, tickCount=5)),
                tooltip=tips),
            bx.mark_line(color=C_GREEN, strokeWidth=2.2, point={"color": C_GREEN, "size": 18}).encode(
                y=alt.Y("revenue:Q", title=None, axis=alt.Axis(orient="right", grid=False, tickCount=5, labelExpr=REVENUE_LABEL, labelColor=C_GREEN)),
                tooltip=tips)
        ).resolve_scale(y="independent"))

@fragment
def chart_payment():
    with st.container(key="card_payment"):
        sel = card_header_ym("Metode pembayaran", "f_payment", MONTH_LIST, sub="Jumlah pesanan per metode")
        s = filter_ym(do, YM, sel)["payment_type_main"].value_counts().rename_axis("metode").reset_index(name="order")
        if s.empty:
            return no_data()
        s["metode"] = pretty(s["metode"])
        tot = s["order"].sum()
        txt = f"{bold(s.iloc[0]['metode'])} paling dominan ({idn(s.iloc[0]['order'] / tot * 100, 1)}% pesanan)"
        if len(s) > 1:
            txt += f", diikuti {s.iloc[1]['metode']} ({idn(s.iloc[1]['order'] / tot * 100, 1)}%)"
        note(txt + ". Metode ini dapat diprioritaskan saat menyusun pilihan pembayaran.")
        show_chart(hbar(s, "metode", "order", C_BLUE, "Pesanan"))


@fragment
def chart_region():
    with st.container(key="card_region"):
        sel = card_header_ym("Pesanan per wilayah", "f_region", MONTH_LIST, sub="10 negara bagian teratas")
        vc = filter_ym(do, YM, sel)["customer_state"].value_counts()
        s = vc.head(10).rename_axis("state").reset_index(name="order")
        if s.empty:
            return no_data()
        top3 = s.head(3)
        sh3 = top3["order"].sum() / vc.sum() * 100
        note(f"{bold(s.iloc[0]['state'])} menyumbang {idn(vc.iloc[0] / vc.sum() * 100, 1)}% pesanan. Tiga wilayah teratas "
             f"({', '.join(top3['state'])}) bersama = {idn(sh3, 1)}%, sehingga pasar "
             + ("sangat terkonsentrasi di beberapa wilayah." if sh3 > 60 else "relatif tersebar antar wilayah."))
        show_chart(hbar(s, "state", "order", C_BLUE, "Pesanan"))


@fragment
def chart_customer():
    with st.container(key="card_customer"):
        sel = card_header_ym("Pelanggan", "f_customer", MONTH_LIST, sub="Jumlah pelanggan per bulan")
        s = filter_ym(do, YM, sel).groupby(YM)["customer_unique_id"].nunique().reset_index(name="customer")
        if s.empty:
            return no_data()
        note(trend_text(s, YM, "customer", "Pelanggan"))
        show_chart(trend(s, YM, "customer", C_BLUE, "Pelanggan"))


@fragment
def chart_product():
    with st.container(key="card_product"):
        sel = card_header_ym("Kategori terlaris", "f_product", MONTH_LIST, sub="10 teratas menurut pesanan")
        s = (filter_ym(dm, YM, sel).groupby("product_category_name_english")["order_id"].nunique()
             .nlargest(10).rename_axis("kategori").reset_index(name="order"))
        if s.empty:
            return no_data()
        s["kategori"] = pretty(s["kategori"])
        tot_o = filter_ym(dm, YM, sel)["order_id"].nunique()
        parts = [f"{bold(r.kategori) if i == 0 else r.kategori} ({idn(r.order / tot_o * 100, 1)}%)" for i, r in enumerate(s.head(3).itertuples())]
        note("Kategori yang paling sering ada di keranjang: " + ", ".join(parts) + " dari seluruh pesanan. "
             "Kategori ini penentu utama volume, jadi ketersediaan stok dan kualitasnya paling berpengaruh.")
        show_chart(hbar(s, "kategori", "order", C_BLUE, "Pesanan"))


@fragment
def chart_late_orders():
    with st.container(key="card_late"):
        sel = card_header_ym("Keterlambatan per wilayah", "f_late", MONTH_LIST, sub="10 negara bagian dengan pesanan terlambat terbanyak")
        d_ = filter_ym(do, YM, sel)
        s = aggregate_order_metrics(d_, "customer_state", metrics=("late_orders", "orders"))
        s = s.rename(columns={"late_orders": "terlambat", "orders": "order"})
        if s.empty:
            return no_data()
        s["late_rate"] = s["terlambat"] / s["order"] * 100
        s = s.nlargest(10, "terlambat")
        nat = d_["is_late"].mean() * 100
        t0, r0 = s.iloc[0], s.loc[s["late_rate"].idxmax()]
        txt = (f"{bold(t0['customer_state'])} mencatat pesanan terlambat terbanyak ({idn(t0['terlambat'])} pesanan, "
               f"tingkat keterlambatan {idn(t0['late_rate'], 1)}% vs rata-rata {idn(nat, 1)}%).")
        if r0["customer_state"] != t0["customer_state"]:
            txt += (f" Tingkat keterlambatan tertinggi di antara 10 wilayah ini justru {bold(r0['customer_state'])} "
                    f"({idn(r0['late_rate'], 1)}%): volume besar tidak selalu berarti tingkat keterlambatan tinggi.")
        note(txt)
        show_chart(hbar(s, "customer_state", "terlambat", C_RED, "Pesanan terlambat", tips=[
            alt.Tooltip("customer_state:N", title="Wilayah"), alt.Tooltip("terlambat:Q", title="Pesanan terlambat", format=",.0f"),
            alt.Tooltip("order:Q", title="Total pesanan", format=",.0f"), alt.Tooltip("late_rate:Q", title="Tingkat keterlambatan (%)", format=".2f")]))


@fragment
def chart_delivery_time():
    with st.container(key="card_dtime"):
        sel = card_header_ym("Lama pengiriman", "f_dtime", MONTH_LIST, sub="Pesanan menurut durasi (hari)")
        d_ = filter_ym(do, YM, sel)
        if d_["delivery_time_days"].dropna().empty:
            return no_data()
        h = hbin(d_["delivery_time_days"], 0, 60).rename_axis("hari").reset_index(name="order")
        dt = d_["delivery_time_days"].dropna()
        note(f"Rata-rata waktu kirim {bold(idn(dt.mean(), 1) + ' hari')} (median {idn(dt.median(), 0)} hari). "
             f"{idn((dt > 30).mean() * 100, 1)}% pesanan butuh lebih dari 30 hari."
             + (" Rata-rata lebih tinggi dari median karena ada pesanan yang sangat lama (ekor panjang)." if dt.mean() > dt.median() else ""))
        show_chart(alt.Chart(h).mark_bar(color=C_BLUE, cornerRadiusEnd=1).encode(
            x=alt.X("hari:O", title=None, axis=alt.Axis(labelAngle=0, labelOverlap=True)),
            y=alt.Y("order:Q", title=None, axis=alt.Axis(labelExpr=COUNT_LABEL, tickCount=5)),
            tooltip=[alt.Tooltip("hari:O", title="Hari"), alt.Tooltip("order:Q", title="Pesanan", format=",.0f")]
        ), height=210)


@fragment
def chart_volume_late():
    with st.container(key="card_volume"):
        sel = card_header_ym(
            "Pesanan dan keterlambatan", "f_volume", MONTH_LIST,
            sub='<span class="series-key volume">Pesanan · kiri</span>'
                '<span class="series-key delayed">Terlambat (%) · kanan</span>')
        ml = aggregate_order_metrics(filter_ym(do, YM, sel), YM, metrics=("orders", "late_rate"))
        if ml.empty:
            return no_data()
        ml["late_rate"] *= 100
        w = ml.loc[ml["late_rate"].idxmax()]
        txt = f"Tingkat keterlambatan tertinggi {idn(w['late_rate'], 1)}% terjadi di {bold(ym_name(w[YM]))} (volume {idn(w['orders'])} pesanan)."
        if len(ml) >= 6:
            rr = ml["orders"].corr(ml["late_rate"])
            if pd.notna(rr):
                txt += (f" Korelasi volume dengan tingkat keterlambatan r = {idn(rr, 2)}: "
                        + ("lonjakan pesanan cenderung diikuti keterlambatan." if rr >= .5 else
                           "bulan yang sibuk cenderung justru lebih tepat waktu." if rr <= -.5 else
                           "hubungan keduanya lemah hingga sedang, volume bukan satu-satunya penyebab telat."))
        note(txt)
        bx = alt.Chart(ml).encode(x=alt.X(f"{YM}:O", title=None, axis=month_axis()))
        show_chart(alt.layer(
            bx.mark_bar(color="#92AFCE", cornerRadiusEnd=1).encode(
                y=alt.Y("orders:Q", title=None, axis=alt.Axis(labelExpr=COUNT_LABEL, tickCount=5)), tooltip=[alt.Tooltip(f"{YM}:O", title="Bulan"), alt.Tooltip("orders:Q", title="Pesanan", format=",.0f")]),
            bx.mark_line(color=C_RED, point=True, strokeWidth=2.2).encode(
                y=alt.Y("late_rate:Q", title=None, axis=alt.Axis(orient="right", grid=False, tickCount=5, labelColor=C_RED, labelExpr="replace(datum.label, '.', ',') + '%'")),
                tooltip=[alt.Tooltip(f"{YM}:O", title="Bulan"), alt.Tooltip("late_rate:Q", title="Tingkat keterlambatan (%)", format=".2f")])
        ).resolve_scale(y="independent"))


@fragment
def chart_delay_gap():
    with st.container(key="card_gap"):
        sel = card_header_ym("Selisih dari estimasi (hari)", "f_gap", MONTH_LIST, sub="Nilai negatif berarti tiba lebih awal")
        d_ = filter_ym(do, YM, sel)
        if d_["delivery_delay_days"].dropna().empty:
            return no_data()
        h = hbin(d_["delivery_delay_days"], -40, 40).rename_axis("hari").reset_index(name="order")
        h["status"] = ["Lebih cepat" if v < 0 else "Terlambat" for v in h["hari"]]
        dl = d_["delivery_delay_days"].dropna()
        note(f"{idn((dl < 0).mean() * 100, 1)}% pesanan tiba lebih cepat dari estimasi, sedangkan {idn((dl > 0).mean() * 100, 1)}% terlambat "
             f"(median selisih {idn(dl.median(), 0)} hari; negatif = lebih cepat)."
             + (" Estimasi platform cenderung longgar sehingga sebagian besar pesanan tiba lebih awal." if (dl < 0).mean() > .5 else ""))
        show_chart(alt.Chart(h).mark_bar(cornerRadiusEnd=1).encode(
            x=alt.X("hari:O", title=None, axis=alt.Axis(labelAngle=0, labelOverlap=True)), y=alt.Y("order:Q", title=None, axis=alt.Axis(labelExpr=COUNT_LABEL, tickCount=5)),
            color=alt.Color("status:N", legend=alt.Legend(title=None, orient="top"),
                            scale=alt.Scale(domain=["Lebih cepat", "Terlambat"], range=[C_GREEN, C_RED])),
            tooltip=[alt.Tooltip("hari:O", title="Selisih (hari)"), alt.Tooltip("order:Q", title="Pesanan", format=",.0f")]))


@fragment
def chart_top_late_months():
    with st.container(key="card_top5"):
        sel = card_header_ym("Puncak keterlambatan", "f_top5", MONTH_LIST, sub="5 bulan dengan tingkat tertinggi")
        ml = aggregate_order_metrics(filter_ym(do, YM, sel), YM, metrics=("orders", "late_rate"))
        ml["late_rate"] *= 100
        avg_all = ml.loc[ml[YM].between("2017-01", "2018-08"), "late_rate"].mean()
        ml = ml[ml[YM].between("2017-01", "2018-08")].nlargest(5, "late_rate")
        if ml.empty:
            return no_data()
        m0 = ml.iloc[0]
        note(f"Bulan terparah: {', '.join(ym_name(m) for m in ml[YM].head(3))}. Tingkat keterlambatan tertinggi {idn(m0['late_rate'], 1)}% di "
             f"{bold(ym_name(m0[YM]))}" + (f", {idn(m0['late_rate'] / avg_all, 1)}× rata-rata bulanan ({idn(avg_all, 1)}%)." if avg_all > 0 else "."))
        base = alt.Chart(ml).encode(x=alt.X(f"{YM}:O", sort="-y", title=None, axis=month_axis()),
                                    y=alt.Y("late_rate:Q", title=None, axis=alt.Axis(tickCount=4, labelExpr="datum.label + '%'")))
        show_chart(base.mark_bar(color=C_RED, cornerRadiusEnd=1, size=34).encode(tooltip=[
            alt.Tooltip(f"{YM}:O", title="Bulan"), alt.Tooltip("late_rate:Q", title="Tingkat keterlambatan (%)", format=".2f"),
            alt.Tooltip("orders:Q", title="Pesanan", format=",.0f")])
            + base.transform_calculate(label="replace(format(datum.late_rate, '.1f'), '.', ',') + '%'")
              .mark_text(dy=-9, fontSize=12, color="#374151").encode(text="label:N"))


@fragment
def chart_review_trend():
    with st.container(key="card_review"):
        sel = card_header_ym("Skor ulasan rata-rata per bulan", "f_review", MONTH_LIST)
        s = filter_ym(do, YM, sel).groupby(YM)["avg_review_score"].mean().reset_index(name="skor")
        if s.empty:
            return no_data()
        note(trend_text(s, YM, "skor", "Skor", nd=2, mode="abs", delta_unit=" poin"))
        show_chart(trend(s, YM, "skor", C_BLUE, "Skor rata-rata", fmt=".2f", zero=False, area=False), height=210)


@fragment
def chart_review_dist():
    with st.container(key="card_rdist"):
        sel = card_header_ym("Persentase pesanan per skor", "f_rdist", MONTH_LIST)
        r = filter_ym(do, YM, sel)["avg_review_score"].dropna().round().value_counts(normalize=True).sort_index() * 100
        if r.empty:
            return no_data()
        s = pd.DataFrame({"bintang": [f"★{int(i)}" for i in r.index], "persen": r.values})
        p45, p12 = r.reindex([4.0, 5.0]).fillna(0).sum(), r.reindex([1.0, 2.0]).fillna(0).sum()
        note(f"{idn(p45, 1)}% pesanan mendapat bintang 4–5, sedangkan {idn(p12, 1)}% mendapat bintang 1–2."
             + (" Porsi ulasan buruk cukup besar untuk ditelusuri penyebabnya (lihat halaman Ulasan pelanggan)." if p12 >= 10 else " Kepuasan secara umum terjaga."))
        show_chart(alt.Chart(s).mark_bar(cornerRadiusEnd=1, size=36).encode(
            x=alt.X("bintang:O", title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("persen:Q", title=None, axis=alt.Axis(tickCount=5, labelExpr="datum.label + '%'")),
            color=alt.Color("bintang:N", legend=None, scale=alt.Scale(
                domain=["★1", "★2", "★3", "★4", "★5"], range=["#AC3F32", "#C97A61", "#9A9FA7", "#52978B", "#107867"])),
            tooltip=[alt.Tooltip("bintang:O", title="Skor"), alt.Tooltip("persen:Q", title="% pesanan", format=".1f")]), height=210)


@st.cache_data(show_spinner=False)
def load_reviews(metadata_revision, sentiment_revision):
    """Join review predictions and metadata; cache against both source file revisions."""
    r = load_dataset("review_metadata", columns=[
        "review_id", "review_creation_date", "product_category_name_english", "customer_state", "delivery_delay_days"]
    ).drop_duplicates("review_id")
    p = load_dataset("sentiment_predictions", columns=["review_id", "review_score", "text_raw"])
    m = p.merge(r, on="review_id", how="inner")
    m["bulan"] = m["review_creation_date"].astype(str).str[:7]
    return m


@fragment
def chart_worst_reviews():
    with st.container(key="card_worst"):
        sel = card_header_ym("Ulasan bintang satu", "f_worst", MONTH_LIST,
                          sub="Delapan pengiriman dengan keterlambatan terpanjang")
        try:
            rv = load_reviews(dataset_revision("review_metadata"), dataset_revision("sentiment_predictions"))
        except DataContractError as exc:
            return st.warning(f"Ulasan terburuk tidak tersedia: {exc}")
        rv = rv[(rv["customer_state"].isin(active_states_clean)) & (rv["review_score"] == 1)]
        rv = filter_ym(rv[rv["bulan"].between(start_month, end_month)], "bulan", sel)
        rv = rv.sort_values("delivery_delay_days", ascending=False).head(8)
        if rv.empty:
            return no_data()
        rows = "".join(
            f'<tr><td>{r.bulan}</td><td>{html.escape(str(r.product_category_name_english).replace("_", " ").title())}</td>'
            f'<td>{html.escape(str(r.customer_state))}</td><td class="n">{"-" if pd.isna(r.delivery_delay_days) else int(r.delivery_delay_days)} hari</td>'
            f'<td>{html.escape(str(r.text_raw)[:200])}</td></tr>' for r in rv.itertuples())
        st.markdown('<div class="cc-table-wrap" tabindex="0" role="region" aria-label="Ulasan dan keterlambatan"><table class="cc-table"><thead><tr><th>Bulan</th><th>Kategori</th><th>Wilayah</th><th>Keterlambatan</th><th>Ulasan</th></tr></thead>'
                    f"<tbody>{rows}</tbody></table></div>", unsafe_allow_html=True)
        dly = rv["delivery_delay_days"].dropna()
        cat_top = rv["product_category_name_english"].astype(str).str.replace("_", " ").str.title().mode().iloc[0]
        insight(f"Pada {len(rv)} ulasan bintang 1 dengan keterlambatan terparah, rata-rata pesanan telat {bold(idn(dly.mean(), 0) + ' hari')} "
                f"(terparah {idn(dly.max(), 0)} hari). Kategori yang paling sering muncul: {bold(cat_top)}.")


with st.container(key="dashboard-layout"):
    sales, shipping, reviews = st.tabs(["Penjualan", "Pengiriman", "Ulasan pelanggan"])
    with sales:
        left, right = st.columns([1.85, 1])
        with left: chart_order_revenue()
        with right: chart_payment()
        a, b, c = st.columns(3)
        with a: chart_region()
        with b: chart_product()
        with c: chart_customer()
    with shipping:
        left, right = st.columns([1.35, 1])
        with left: chart_volume_late()
        with right: chart_late_orders()
        a, b, c = st.columns(3)
        with a: chart_delivery_time()
        with b: chart_delay_gap()
        with c: chart_top_late_months()
    with reviews:
        left, right = st.columns(2)
        with left: chart_review_trend()
        with right: chart_review_dist()
        chart_worst_reviews()

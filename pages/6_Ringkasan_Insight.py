## Halaman Ringkasan Insight: rangkuman temuan dari seluruh halaman dashboard (EDA, Data Mining, NLP, Logistik).
## Semua angka dihitung langsung dari CSV di folder data/ (tidak ada angka yang diketik manual),
## sehingga ikut berubah jika data diperbarui atau filter sidebar diaktifkan.

import html
import re

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from common import setup, idn, show_chart, ym_name
from core.data_contracts import DataContractError
from core.data_loading import dataset_revision, load_dataset
from core.data_views import build_data_views
from core.metrics import aggregate_order_metrics, count_orders, mean_order_metric, order_late_rate
from components.ui import chart_card, render_kpi_grid, render_page_heading

ctx = setup("Ringkasan Insight")
f_per, active_states = ctx.f_per, ctx.active_states

YM = "order_purchase_yearmonth"
C_GREEN, C_RED = "#16796E", "#B34131"
DIST = ["<100 km", "100–300 km", "300–700 km", "700–1.500 km", ">1.500 km"]
ORDER = ["positive", "neutral", "negative"]
MIN_SELLER_ORDERS = 20      # sama dengan halaman Shipping & Logistics
SELLER_LATE_FLAG = 0.15     # seller dianggap bermasalah jika late rate di atas 15%
MIN_STATE_ORDERS = 30
MIN_CAT_ITEMS = 100
MIN_CAT_REVIEWS = 30        # sama dengan halaman Customer Reviews
RELIABLE_SUPPORT = 0.01     # aturan asosiasi dianggap andal bila muncul di >= 1% keranjang

COLS = {"order_id", YM, "delivery_time_days", "delivery_delay_days", "estimated_delivery_days", "is_late",
        "avg_review_score", "customer_state", "seller_state", "customer_lat", "customer_lng", "seller_lat",
        "seller_lng", "product_category_name_english", "price", "freight_value", "seller_id",
        "customer_unique_id", "total_item_value"}

# Tema keluhan: salinan dari pages/2_Customer_Reviews.py (pencocokan kata kunci pada ulasan NEGATIF).
THEMES = {
    "Barang belum/tidak sampai": r"(not|n't|never)\s+(yet\s+)?(been\s+)?(receiv|arriv|deliver|came|come)|still\s+(waiting|have not|haven't|did not)|\bwaiting\b|where is|when will|not\s+(yet\s+)?arrived",
    "Pengiriman terlambat": r"\blate\b|delay|deadline|stipulated|took\s+(too\s+)?(long|more)|so long|too long|after the (date|term|period)|beyond",
    "Produk rusak/cacat": r"defect|broken|damag|\bbroke|not work|does not work|doesn't work|faulty|poor quality|bad quality|low quality|crooked|torn|crushed",
    "Tidak sesuai deskripsi / salah barang": r"different|not match|doesn't match|wrong|advertis|photo|description|not what|incorrect|another product|other product|not the same|fake|counterfeit|came in (white|black|blue|red|green)|exchange",
    "Barang kurang / tidak lengkap": r"missing|incomplete|\b(only|just)\s+(one|two|three|\d)|\d\s+(out )?of (the )?\d|one of the|part of|\bhalf\b",
    "Layanan penjual / CS buruk": r"contact|answer|respon|refund|customer service|no one|nobody|support|reply|e-?mail|complain|cancel|return",
}


# ============================== PEMUAT DATA ==============================
def load_orders_full():
    return load_dataset("transactions", columns=COLS)


@st.cache_data(show_spinner=False)
def load_sentiment_join(sentiment_revision, metadata_revision):
    """Prediksi sentimen + metadata; cache key mengikuti revisi kedua CSV sumber."""
    s = load_dataset("sentiment_predictions",
                     columns=["review_id", "review_score", "text_raw", "Predicted_Label", "Confidence"]
                     ).drop_duplicates("review_id")
    r = load_dataset("review_metadata",
                     columns=["review_id", "review_creation_date", "product_category_name_english",
                              "customer_state", "is_late"]).drop_duplicates("review_id")
    m = s.merge(r, on="review_id", how="inner")
    m["bulan"] = m["review_creation_date"].astype(str).str[:7]
    return m


def load_csv(name):
    dataset = {"category_clusters.csv": "category_clusters", "association_rules.csv": "association_rules"}.get(name)
    if dataset is None:
        return None
    return load_dataset(dataset)


def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def lab(v):
    return html.escape(str(v).replace("_", " ").strip().title())


def pc(x, nd=1):
    return idn(x * 100, nd) + "%"


# ============================== DATA & FILTER ==============================
render_page_heading(
    "Ringkasan temuan",
    f"{ym_name(f_per[0])} – {ym_name(f_per[1])} · {idn(len(active_states))} negara bagian tujuan di Brasil",
)

try:
    raw = load_orders_full()
except DataContractError as exc:
    st.error(str(exc))
    st.stop()
miss = sorted(COLS - set(raw.columns))
if miss:
    st.error("Kolom berikut tidak ada di data_cleann.csv: " + ", ".join(miss))
    st.stop()

start_month, end_month = f_per
dm = raw[raw["customer_state"].isin(active_states) & raw[YM].between(start_month, end_month)]   # 1 baris = 1 item
if dm.empty:
    st.warning("Tidak ada transaksi dalam periode dan wilayah yang dipilih. Periksa cakupan data untuk melihat temuan.")
    st.stop()
data_views = build_data_views(dm, source="real")
dm, do = data_views.items, data_views.orders                                                       # item-level dan order-level
do["distance_km"] = haversine(do["seller_lat"], do["seller_lng"], do["customer_lat"], do["customer_lng"])
do["distance_bucket"] = pd.cut(do["distance_km"], bins=[0, 100, 300, 700, 1500, np.inf], labels=DIST).astype(str)
do["same_state"] = do["customer_state"] == do["seller_state"]

sentiment_error = None
try:
    sv = load_sentiment_join(dataset_revision("sentiment_predictions"), dataset_revision("review_metadata"))
except DataContractError as exc:
    sv, sentiment_error = None, str(exc)
    st.warning(f"Temuan sentimen belum tersedia. {sentiment_error}")
if sv is not None:
    sv = sv[sv["customer_state"].isin(active_states) & sv["bulan"].between(start_month, end_month)]
    if sv.empty:
        sv = None

# ---------------- angka dasar ----------------
n_orders = count_orders(do)
late_rate = order_late_rate(do)
avg_score = mean_order_metric(do, "avg_review_score")
cust = do.groupby("customer_unique_id")["order_id"].nunique()
repeat_share = (cust > 1).mean()
sc_on = do.loc[do["is_late"] == 0, "avg_review_score"].mean()
sc_late = do.loc[do["is_late"] == 1, "avg_review_score"].mean()

# ============================== KPI ==============================
neg_share = (sv["Predicted_Label"] == "negative").mean() if sv is not None else None
kpis = [
    ("Pesanan terkirim", idn(n_orders)),
    ("Pesanan terlambat", pc(late_rate, 2)),
    ("Skor ulasan", idn(avg_score, 2) + " / 5"),
    ("Ulasan negatif", pc(neg_share, 1) if neg_share is not None else "-"),
    ("Pelanggan berulang", pc(repeat_share, 1)),
]
render_kpi_grid(kpis)
if sv is None and sentiment_error is None:
    st.caption("Tidak ada ulasan dengan hasil sentimen untuk periode dan wilayah ini.")

# ============================== PERHITUNGAN INSIGHT ==============================
cards = []   # (tag, tone, judul, bukti, aksi)


def add(tag, tone, title, evidence, action):
    cards.append((tag, tone, title, evidence, action))


# ---- 1. Keterlambatan -> kepuasan
low = do[do["avg_review_score"] <= 2]
ct_star = pd.crosstab(do["is_late"], do["avg_review_score"].round(), normalize="index") * 100
star1_late = ct_star.loc[1.0, 1.0] if (1.0 in ct_star.index and 1.0 in ct_star.columns) else np.nan
star1_on = ct_star.loc[0.0, 1.0] if (0.0 in ct_star.index and 1.0 in ct_star.columns) else np.nan
gain = late_rate * (sc_on - sc_late)
add("Kepuasan", "red", "Keterlambatan adalah pemicu utama review buruk",
    f"Order terlambat hanya <b>{pc(late_rate)}</b> dari seluruh order, tetapi menyumbang <b>{pc(low['is_late'].mean(), 0)}</b> "
    f"dari order ber-skor 1–2. Skor rata-rata <b>{idn(sc_late, 2)}</b> (terlambat) vs <b>{idn(sc_on, 2)}</b> (tepat waktu); "
    f"<b>{idn(star1_late, 0)}%</b> order terlambat memberi bintang 1 (tepat waktu: {idn(star1_on, 0)}%).",
    f"Jadikan ketepatan kirim prioritas pertama. Bila keterlambatan ditekan ke nol, skor rata-rata berpotensi naik sekitar "
    f"<b>+{idn(gain, 2)}</b> poin ({idn(avg_score, 2)} → {idn(avg_score + gain, 2)}). Ini hubungan asosiasi, bukan bukti sebab-akibat.")

# ---- 2. Jarak & estimasi
by_d = aggregate_order_metrics(do, "distance_bucket", metrics=("orders", "late_rate"))
by_d = by_d.rename(columns={"orders": "n", "late_rate": "late"}).set_index("distance_bucket").reindex(DIST).dropna()
same = aggregate_order_metrics(do, "same_state", metrics=("late_rate", "avg_delivery_days"))
same = same.rename(columns={"late_rate": "late", "avg_delivery_days": "days"}).set_index("same_state")
est = mean_order_metric(do, "estimated_delivery_days")
act = mean_order_metric(do, "delivery_time_days")
if len(by_d) >= 2 and True in same.index and False in same.index:
    near, far = by_d.iloc[0], by_d.iloc[-1]
    add("Operasional", "amber", "Jarak jauh melipatgandakan risiko telat, sementara estimasi terlalu longgar",
        f"Late rate naik dari <b>{pc(near['late'])}</b> ({html.escape(by_d.index[0])}) menjadi <b>{pc(far['late'])}</b> ({html.escape(by_d.index[-1])}). "
        f"Pengiriman lintas state butuh <b>{idn(same.loc[False, 'days'], 1)} hari</b> vs <b>{idn(same.loc[True, 'days'], 1)} hari</b> satu state. "
        f"Di sisi lain, estimasi rata-rata <b>{idn(est, 0)} hari</b> padahal paket tiba dalam <b>{idn(act, 0)} hari</b>.",
        "Dorong seller dan stok lokal (gudang fulfillment di hub besar) untuk rute jauh. Kalibrasi estimasi per jarak/state: "
        "rute dekat bisa dijanjikan lebih cepat, rute jauh tetap diberi ruang aman.")

# ---- 3. Wilayah prioritas
stt = aggregate_order_metrics(do, "customer_state", metrics=("orders", "late_orders", "avg_review_score", "avg_delivery_days"))
stt = stt.rename(columns={"orders": "n", "late_orders": "late", "avg_review_score": "score",
                          "avg_delivery_days": "days"})
stt["late_rate"] = stt["late"] / stt["n"]
stt["share_order"] = stt["n"] / stt["n"].sum()
stt["share_late"] = stt["late"] / stt["late"].sum() if stt["late"].sum() else 0
big = stt[stt["n"] >= MIN_STATE_ORDERS]
top_late_states = stt.nlargest(3, "late")
if not top_late_states.empty and len(big) > 1:
    hi = big.nlargest(1, "late_rate").iloc[0]
    prio = top_late_states[top_late_states["late_rate"] > late_rate]
    prio_txt = ", ".join(html.escape(x) for x in prio["customer_state"]) if not prio.empty else html.escape(top_late_states.iloc[0]["customer_state"])
    parts = ", ".join(f"<b>{html.escape(r.customer_state)}</b> ({pc(r.share_late, 0)} dari order telat, {pc(r.share_order, 0)} dari order)"
                      for r in top_late_states.itertuples())
    add("Operasional", "amber", "Wilayah dengan keterlambatan terbesar",
        f"Kontributor terbesar order terlambat: {parts}. Late rate tertinggi (≥{MIN_STATE_ORDERS} order) ada di "
        f"<b>{html.escape(hi['customer_state'])}</b> (<b>{pc(hi['late_rate'])}</b>) dengan skor review {idn(hi['score'], 2)}.",
        f"Mulai evaluasi kurir dan seller dari state yang volumenya besar sekaligus late rate-nya di atas rata-rata ({pc(late_rate)}): "
        f"<b>{prio_txt}</b>. State dengan late rate tinggi tetapi volume kecil cukup dipantau.")

# ---- 4. Musiman
mth = aggregate_order_metrics(do, YM, metrics=("orders", "late_rate", "avg_review_score"))
mth = mth.rename(columns={"late_rate": "late", "avg_review_score": "score"})
if len(mth) >= 4:
    mth["mom"] = mth["orders"].pct_change()
    big_m = mth[mth["orders"] >= mth["orders"].median()]          # abaikan bulan awal yang volumenya masih kecil
    jump = big_m.loc[big_m["mom"].idxmax()]
    worst = mth.loc[mth["late"].idxmax()]
    vol_rank = int(mth["orders"].rank(ascending=False)[mth["late"].idxmax()])
    add("Operasional", "amber", "Lonjakan order dan bulan bermasalah pengiriman",
        f"Lonjakan terbesar terjadi di <b>{jump[YM]}</b> (order <b>+{idn(jump['mom'] * 100, 0)}%</b> dari bulan sebelumnya) dengan late rate "
        f"<b>{pc(jump['late'])}</b>. Late rate tertinggi justru di <b>{worst[YM]}</b> (<b>{pc(worst['late'])}</b>), padahal volumenya hanya "
        f"peringkat {vol_rank} dari {len(mth)} bulan.",
        "Siapkan kapasitas dan stok pengaman sebelum bulan puncak, dan pasang peringatan dini bila late rate bulanan melewati ambang. "
        "Keterlambatan tinggi tidak selalu karena volume, jadi telusuri penyebabnya di level seller/kurir (data tidak memuat penyebabnya).")

# ---- 5. Keluhan pelanggan (NLP)
theme_tbl = None
if sv is not None:
    neg = sv[sv["Predicted_Label"] == "negative"]["text_raw"].fillna("").str.lower().str.replace("\u2019", "'", regex=False)
    theme_tbl = pd.DataFrame([(k, neg.str.contains(p, regex=True).mean() * 100) for k, p in THEMES.items()],
                             columns=["Tema", "pct"]).sort_values("pct", ascending=False).reset_index(drop=True)
    cl = sv.groupby("is_late")["Predicted_Label"].apply(lambda s: (s == "negative").mean())
    pos_share = (sv["Predicted_Label"] == "positive").mean()
    t1, t2 = theme_tbl.iloc[0], theme_tbl.iloc[1]
    late_txt = ""
    if 0.0 in cl.index and 1.0 in cl.index:
        late_txt = f" Pesanan terlambat memicu <b>{pc(cl[1.0], 0)}</b> ulasan negatif vs <b>{pc(cl[0.0], 0)}</b> bila tepat waktu."
    add("Kepuasan", "red", "Keluhan terbanyak: paket tak kunjung sampai dan respons penjual",
        f"Dari {idn(len(sv))} ulasan bertulis, <b>{pc(pos_share, 0)}</b> positif dan <b>{pc(neg_share, 0)}</b> negatif. Tema keluhan terbesar: "
        f"<b>{t1['Tema'][0].lower() + t1['Tema'][1:]}</b> ({idn(t1['pct'], 0)}% ulasan negatif) dan <b>{t2['Tema'][0].lower() + t2['Tema'][1:]}</b> ({idn(t2['pct'], 0)}%)." + late_txt,
        "Kirim notifikasi status paket secara proaktif, tetapkan batas waktu balasan seller (SLA), dan sediakan jalur klaim cepat "
        "untuk paket yang melewati estimasi.")

# ---- 6. Kategori produk (sentimen x volume)
cat = None
if sv is not None:
    j = sv.dropna(subset=["product_category_name_english"])
    ctab = pd.crosstab(j["product_category_name_english"], j["Predicted_Label"])
    for c in ORDER:
        if c not in ctab.columns:
            ctab[c] = 0
    nrev = ctab[ORDER].sum(axis=1)
    cat = pd.DataFrame({"kategori": ctab.index, "n_ulasan": nrev.values,
                        "pct_positif": (ctab["positive"] / nrev * 100).values,
                        "pct_negatif": (ctab["negative"] / nrev * 100).values})
    ov_pos, ov_neg = (j["Predicted_Label"] == "positive").mean() * 100, (j["Predicted_Label"] == "negative").mean() * 100
    try:
        clus = load_csv("category_clusters.csv")
    except DataContractError as exc:
        clus = None
        st.warning(f"Volume kategori menggunakan jumlah ulasan karena data pesanan per kategori tidak tersedia. {exc}")
    if clus is not None and {"product_category_name_english", "n_orders"} <= set(clus.columns):
        cat = cat.merge(clus[["product_category_name_english", "n_orders"]], left_on="kategori",
                        right_on="product_category_name_english", how="left")
        cat["volume"] = cat["n_orders"].fillna(cat["n_ulasan"])
    else:
        cat["volume"] = cat["n_ulasan"]
    med_vol = cat["volume"].median()

    def _rec(r):                      # aturan sama dengan tab "Rekomendasi Produk" di halaman Customer Reviews
        if r["n_ulasan"] < MIN_CAT_REVIEWS:
            return "Ulasan sedikit"
        if r["pct_negatif"] >= ov_neg + 5:
            return "Perbaiki dulu"
        if r["pct_positif"] >= ov_pos + 5 and r["volume"] >= med_vol:
            return "Promosikan"
        if r["pct_positif"] >= ov_pos + 5:
            return "Dorong visibilitas"
        return "Pertahankan"

    cat["rekomendasi"] = cat.apply(_rec, axis=1)
    fix, promo = cat[cat["rekomendasi"] == "Perbaiki dulu"], cat[cat["rekomendasi"] == "Promosikan"]
    if not fix.empty:
        f0 = fix.nlargest(1, "n_ulasan").iloc[0]
        promo_txt = ""
        if not promo.empty:
            p0 = promo.nlargest(1, "pct_positif").iloc[0]
            promo_txt = (f" Sebaliknya <b>{idn(len(promo))} kategori</b> layak dipromosikan (laris dan disukai), terbaik "
                         f"<b>{lab(p0['kategori'])}</b> ({idn(p0['pct_positif'], 0)}% positif).")
        add("Pertumbuhan", "green", "Kategori yang perlu dibenahi vs layak dipromosikan",
            f"<b>{idn(len(fix))} kategori</b> punya ulasan negatif jauh di atas rata-rata ({idn(ov_neg, 0)}%). Dampak terbesar: "
            f"<b>{lab(f0['kategori'])}</b> ({idn(f0['n_ulasan'])} ulasan, <b>{idn(f0['pct_negatif'], 0)}%</b> negatif)." + promo_txt,
            "Benahi kualitas, kesesuaian deskripsi, dan pengemasan di kategori bermasalah sebelum dipromosikan. Pakai kategori yang disukai "
            "untuk banner, voucher, dan ruang rekomendasi di halaman depan.")

# ---- 7. Pola beli bersama + segmentasi (Data Mining)
try:
    rules = load_csv("association_rules.csv")
except DataContractError as exc:
    rules = None
    st.warning(f"Temuan pola pembelian belum tersedia. {exc}")
rel = pd.DataFrame()
if rules is not None and {"antecedents", "consequents", "support", "confidence", "lift"} <= set(rules.columns):
    rules = rules.copy()
    for c in ("support", "confidence", "lift"):
        rules[c] = pd.to_numeric(rules[c], errors="coerce")
    rules = rules.dropna(subset=["support", "confidence", "lift"])
    items = lambda v: ", ".join(lab(x) for x in re.findall(r"'([^']*)'", str(v)))
    rules["Jika membeli"], rules["Maka juga membeli"] = rules["antecedents"].map(items), rules["consequents"].map(items)
    n_basket = int(round(1 / rules["support"].min())) if rules["support"].min() > 0 else 0
    rel = rules[(rules["support"] >= RELIABLE_SUPPORT) & (rules["lift"] > 1)].sort_values(["lift", "confidence"], ascending=False)
    if not rel.empty:
        b = rel.iloc[0]
        add("Pertumbuhan", "green", "Pola beli bersama yang andal masih sedikit",
            f"Dari <b>{idn(len(rules))}</b> aturan asosiasi, hanya <b>{idn(len(rel))}</b> yang muncul di ≥{idn(RELIABLE_SUPPORT * 100, 0)}% keranjang. "
            f"Sisanya bertumpu pada segelintir keranjang (basis analisis ±{idn(n_basket)} keranjang), jadi lift ekstrem seperti "
            f"<b>{idn(rules['lift'].max(), 0)}×</b> kemungkinan kebetulan. Terkuat yang andal: <b>{b['Jika membeli']} → {b['Maka juga membeli']}</b> "
            f"(confidence {pc(b['confidence'], 0)}, lift {idn(b['lift'], 1)}×, support {pc(b['support'])}).",
            "Uji bundling/rekomendasi checkout hanya pada pasangan yang andal (atur filter Support minimum 1% di halaman Market Segmentation) lewat A/B test. Jangan membuat promo "
            "dari aturan dengan support sangat kecil.")

# ---- 8. Retensi
if len(cust) > 0:
    add("Pertumbuhan", "green", "Hampir semua pelanggan hanya membeli sekali",
        f"Hanya <b>{pc(repeat_share)}</b> dari {idn(len(cust))} pelanggan unik yang berbelanja lebih dari sekali pada periode ini.",
        "Bangun program repeat order: voucher pembelian kedua setelah paket diterima tepat waktu, serta rekomendasi kategori pasangan "
        "(dari pola beli bersama yang andal) pada email/notifikasi pasca-pembelian.")

# ---- 9. Seller
sl = aggregate_order_metrics(do, "seller_id", metrics=("orders", "late_rate", "late_orders"))
sl = sl.rename(columns={"orders": "order", "late_rate": "late", "late_orders": "late_n"}).set_index("seller_id")
if len(sl) > 10:
    srt = sl["order"].sort_values(ascending=False)
    top_share = srt.head(max(1, int(len(srt) * 0.1))).sum() / srt.sum()
    elig = sl[sl["order"] >= MIN_SELLER_ORDERS]
    flag = elig[elig["late"] > SELLER_LATE_FLAG]
    flag_share = flag["late_n"].sum() / sl["late_n"].sum() if sl["late_n"].sum() else 0
    add("Operasional", "amber", "Volume terpusat di segelintir seller; sebagian punya late rate tinggi",
        f"<b>{idn(len(sl))}</b> seller aktif, tetapi 10% teratas memegang <b>{pc(top_share, 0)}</b> order. Dari {idn(len(elig))} seller dengan "
        f"≥{MIN_SELLER_ORDERS} order, <b>{idn(len(flag))}</b> punya late rate &gt;{idn(SELLER_LATE_FLAG * 100, 0)}% dan menyumbang "
        f"<b>{pc(flag_share, 0)}</b> dari seluruh order terlambat.",
        "Buat scorecard seller (late rate, skor review, % ulasan negatif) dengan peringatan dan pendampingan bagi seller di atas ambang. "
        "Utamakan seller besar karena dampaknya paling luas.")

# ---- 10. Ongkir
fr_ratio = dm["freight_value"].sum() / dm["price"].sum() if dm["price"].sum() else np.nan
fs = dm.groupby("customer_state").agg(f=("freight_value", "mean"), n=("order_id", "count"))
fs = fs[fs["n"] >= MIN_STATE_ORDERS]
cg = dm.groupby("product_category_name_english").agg(f=("freight_value", "sum"), p=("price", "sum"), n=("order_id", "count"))
cg = cg[(cg["n"] >= MIN_CAT_ITEMS) & (cg["p"] > 0)]
if len(fs) > 1 and not cg.empty and not np.isnan(fr_ratio):
    cg["ratio"] = cg["f"] / cg["p"]
    cmax, cmin = fs["f"].idxmax(), fs["f"].idxmin()
    top3 = ", ".join(f"<b>{lab(i)}</b> ({pc(r)})" for i, r in cg["ratio"].nlargest(3).items())
    add("Biaya", "blue", "Ongkir membebani wilayah jauh dan kategori tertentu",
        f"Ongkir rata-rata setara <b>{pc(fr_ratio)}</b> dari harga barang. Per item, tujuan <b>{html.escape(cmax)}</b> membayar "
        f"<b>R$ {idn(fs.loc[cmax, 'f'], 2)}</b> vs <b>R$ {idn(fs.loc[cmin, 'f'], 2)}</b> untuk <b>{html.escape(cmin)}</b>. "
        f"Rasio ongkir/harga tertinggi: {top3}.",
        "Tawarkan gratis ongkir berbasis ambang belanja atau bundling satu seller untuk kategori berongkir tinggi, dan dorong stok "
        "dari seller terdekat untuk wilayah berongkir mahal.")

# ============================== TEMUAN UTAMA ==============================
INS_CSS = """
<style>
.ins-index {
  --ins-label-width: 9rem;
  color: var(--olist-text);
  overflow-wrap: anywhere;
}
.ins-index details { border-bottom: 1px solid var(--olist-border); }
.ins-index summary {
  display: grid;
  grid-template-columns: var(--ins-label-width) minmax(0, 1fr) 1rem;
  align-items: baseline;
  gap: 4px 16px;
  padding: 12px 0;
  cursor: pointer;
  list-style: none;
}
.ins-index summary::-webkit-details-marker { display: none; }
.ins-index summary::after {
  content: "";
  width: 7px;
  height: 7px;
  margin-right: 4px;
  align-self: center;
  justify-self: end;
  border-right: 1.5px solid currentColor;
  border-bottom: 1.5px solid currentColor;
  transform: rotate(45deg);
}
.ins-index [open] summary::after { transform: rotate(225deg); }
.ins-index summary:hover, .ins-index [open] summary { color: var(--olist-primary); }
.ins-index summary:focus-visible { outline: 2px solid var(--olist-primary); outline-offset: -2px; }
.ins-index .ins-tag, .ins-index .ins-lbl { font-size: .8125rem; color: var(--olist-text-muted); }
.ins-index .ins-title { font-size: .9375rem; font-weight: 600; line-height: 1.45; }
.ins-index .ins-detail {
  display: grid;
  grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr);
  gap: 16px 32px;
  padding: 0 32px 20px calc(var(--ins-label-width) + 16px);
}
.ins-index .ins-lbl { font-weight: 600; margin-bottom: 4px; }
.ins-index .ins-txt { font-size: .875rem; line-height: 1.6; max-width: 72ch; }
.ins-index .ins-txt b { font-variant-numeric: tabular-nums; font-weight: 650; }
.st-key-insight-methods [data-testid="stExpander"] :is(p, ul) { max-width: 76ch; }
@media (max-width: 1120px) {
  .ins-index { --ins-label-width: 7rem; }
  .ins-index .ins-detail { grid-template-columns: minmax(0, 1fr); }
}
@media (max-width: 850px) {
  .ins-index summary { grid-template-columns: minmax(0, 1fr) 1rem; }
  .ins-index summary::after { grid-area: 1 / 2 / 3 / 3; }
  .ins-index .ins-tag, .ins-index .ins-title { grid-column: 1; }
  .ins-index .ins-detail { padding-right: 0; padding-left: 0; }
}
</style>
"""

findings, evidence = st.tabs([f"Temuan utama ({len(cards)})", "Bukti pendukung"])
with findings:
    # Satu daftar mengikuti urutan analisis. Setiap rincian dapat dibuka sendiri
    # dengan keyboard dan tidak memicu penghitungan ulang saat dibaca.
    rows = "".join(
        f'<details class="ins"{" open" if i == 0 else ""}><summary>'
        f'<span class="ins-tag">{tag}</span><span class="ins-title">{title}</span></summary>'
        '<div class="ins-detail">'
        f'<section><div class="ins-lbl">Bukti dari data</div><div class="ins-txt">{ev}</div></section>'
        f'<section><div class="ins-lbl">Saran tindakan</div><div class="ins-txt">{ac}</div></section>'
        '</div></details>'
        for i, (tag, _tone, title, ev, ac) in enumerate(cards)
    )
    st.markdown(INS_CSS + f'<section class="ins-index" aria-label="Temuan dan saran tindakan">{rows}</section>',
                unsafe_allow_html=True)

# ============================== BUKTI PENDUKUNG ==============================
with evidence, chart_card(
    "insight-evidence",
    "Skor ulasan menurut ketepatan pengiriman",
    "Setiap batang menunjukkan persentase pesanan pada satu skor dalam kelompok pengirimannya.",
):
    d_ = do.dropna(subset=["avg_review_score"]).copy()
    d_["bintang"] = "★" + d_["avg_review_score"].round().astype(int).astype(str)
    d_["status"] = np.where(d_["is_late"] == 1, "Terlambat", "Tepat waktu")
    s = (d_.groupby("status")["bintang"].value_counts(normalize=True).mul(100).rename("persen").reset_index())
    if s.empty:
        st.caption("Belum ada pesanan dengan skor ulasan untuk dibandingkan.")
    else:
        bars = alt.Chart(s).encode(
            x=alt.X("bintang:O", title="Skor ulasan", axis=alt.Axis(labelAngle=0, labelExpr="slice(datum.label, 1)")),
            xOffset=alt.XOffset("status:N", sort=["Tepat waktu", "Terlambat"]),
            y=alt.Y("persen:Q", title=None, axis=alt.Axis(labelExpr="datum.value + '%'"),
                    scale=alt.Scale(zero=True)),
            tooltip=[
                alt.Tooltip("status:N", title="Pengiriman"),
                alt.Tooltip("bintang:O", title="Skor"),
                alt.Tooltip("persen:Q", title="Persentase pesanan", format=".1f"),
            ],
        )
        grouped = bars.mark_bar(cornerRadiusEnd=1).encode(
            color=alt.Color("status:N", legend=alt.Legend(title=None, orient="top", symbolType="square"),
                            scale=alt.Scale(domain=["Tepat waktu", "Terlambat"], range=[C_GREEN, C_RED])),
        )
        # Koma desimal hanya untuk label. Nilai asli tetap dipakai oleh sumbu dan tooltip.
        labels = bars.transform_calculate(
            label="replace(format(datum.persen, '.1f'), '.', ',')"
        ).mark_text(dy=-8, fontSize=11, color="#303943").encode(text=alt.Text("label:N"))
        show_chart(grouped + labels, height=280)
        st.caption(
            f"Skor rata-rata dari 5 · Tepat waktu {idn(sc_on, 2)} · Terlambat {idn(sc_late, 2)}. "
            "Perbedaan ini menunjukkan hubungan statistik. Penyebabnya perlu diteliti lebih lanjut."
        )

with st.container(key="insight-methods"), st.expander("Metode, sumber data, dan batasan"):
    st.markdown(
        "**Cakupan analisis**\n\n"
        "Ringkasan memakai transaksi dari `data_cleann.csv`, data ulasan dari `prediksi_sentiment.csv` dan "
        "`reviews_for_nlp.csv`, serta hasil analisis kategori dan keranjang dari `category_clusters.csv` "
        "dan `association_rules.csv`. Periode dan wilayah tujuan mengikuti pilihan pada dasbor untuk data "
        "yang memiliki kedua atribut tersebut. Proyeksi permintaan memakai data simulasi sehingga tidak masuk ringkasan.\n\n"
        "**Cara membaca hasil**\n\n"
        "- Keterlambatan dan skor ulasan saling berkaitan. Data ini belum membuktikan sebab dan akibat. "
        "Perkiraan kenaikan skor hanya memberi gambaran.\n"
        "- Model sentimen hanya menilai ulasan berisi teks. Pelanggan yang tidak menulis ulasan tidak terwakili. "
        "Tema keluhan dikelompokkan lewat pencocokan kata kunci.\n"
        "- Rekomendasi mengabaikan pasangan produk yang terlalu jarang muncul bersama karena polanya bisa terjadi secara kebetulan.\n"
        "- Olist tidak mencatat penyebab keterlambatan maupun stok aktual. Periksa kondisi di lapangan sebelum menerapkan saran.\n\n"
        "Grafik jarak, wilayah, tren bulanan, tema keluhan, kategori, dan pola pembelian tersedia di halaman analisis masing-masing."
    )

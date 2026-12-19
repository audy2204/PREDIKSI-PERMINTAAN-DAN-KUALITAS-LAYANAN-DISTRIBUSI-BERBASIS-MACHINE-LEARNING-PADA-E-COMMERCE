## Berisi: konstanta, fungsi pemuat data, helper grafik, sidebar navigasi (collapsible) dan filter global.Setiap halaman cukup memanggil  ctx = setup("Nama Menu")  di bagian atas filenya.

import html
from types import SimpleNamespace
import numpy as np
import altair as alt
import pandas as pd
import streamlit as st
from core.data_loading import load_dataset, load_model_artifact
from core.data_views import build_data_views
from components.ui import install_shared_styles, style_chart

CATS = ["bed_bath_table", "health_beauty", "sports_leisure", "computers_accessories", "furniture_decor",
        "housewares", "watches_gifts", "telephony", "auto", "toys"]

STATES = ["SP", "RJ", "MG", "RS", "PR", "SC", "BA", "DF", "GO", "ES"]

MONTHS = pd.period_range("2017-01", "2018-08", freq="M").astype(str).tolist()

BUCKETS = ["Cepat >7 hari", "Cepat 0–7 hari", "Telat 1–3 hari", "Telat 4–7 hari", "Telat >7 hari"]

CLEAN_COLS = {"order_id", "order_purchase_yearmonth", "order_purchase_dayofweek", "total_item_value", "payment_type_main",
              "delivery_time_days", "delivery_delay_days", "estimated_delivery_days", "is_late", "avg_review_score",
              "customer_state", "seller_state", "customer_lat", "customer_lng", "seller_lat", "seller_lng",
              "product_category_name_english", "price", "freight_value", "customer_unique_id"}

def dummy():
    st.caption("🧪 Data dummy — ganti dengan CSV hasil notebook (master_transaction.csv, dll.)")

def real():
    st.caption("✅ Angka dari hasil notebook")

@st.cache_data
def load_orders():
    # DUMMY. Nanti ganti: return pd.read_csv("master_transaction.csv") lalu agregasi per bulan/kategori/state
    rng = np.random.default_rng(42)
    base = dict(zip(CATS, [90, 80, 70, 60, 55, 50, 45, 40, 35, 30]))
    share = dict(zip(STATES, [.42, .13, .12, .06, .06, .04, .04, .03, .03, .03]))
    rows = []
    for t, m in enumerate(MONTHS):
        season = 1 + .15 * np.sin(t / 12 * 2 * np.pi)
        for c in CATS:
            for s in STATES:
                n = rng.poisson(base[c] * share[s] * (1 + .12 * t) * season)
                late = float(np.clip(rng.normal(.07 if s in ("SP", "RJ") else .12, .02), 0, 1))
                score = float(np.clip(rng.normal(4.3 - 3 * late, .1), 1, 5))
                rows.append((m, c, s, n, late, score))
    return pd.DataFrame(rows, columns=["bulan", "kategori", "state", "n_orders", "late_rate", "review_score"])

def load_clean():
    # Sumber Beranda/Dashboard: data_cleann.csv (hasil notebook bagian 9). Kalau tidak ada, Beranda menampilkan pesan.
    return load_dataset("transactions", columns=CLEAN_COLS)

def load_model():
    return load_model_artifact("sentiment_model")

def wavg(g, col):
    return np.average(g[col], weights=g["n_orders"]) if g["n_orders"].sum() else 0

def idn(x, nd=0):
    # Format angka gaya Indonesia: 1.234,5
    if pd.isna(x):
        return "-"
    return f"{x:,.{nd}f}".replace(",", "X").replace(".", ",").replace("X", ".")


# =====================================================================
# Sidebar navigasi (bisa diciutkan -> hanya ikon) + filter global
# =====================================================================
APP_NAME = "Olist Analytics"

# Stable internal names keep existing routes, button keys and saved searches working.
PAGE_LABELS = {
    "Dashboard": "Dashboard",
    "Market Segmentation": "Segmentasi pasar",
    "Customer Reviews": "Ulasan pelanggan",
    "Demand Forecasting": "Prediksi permintaan",
    "Shipping & Logistics": "Pengiriman dan logistik",
    "Chatbot": "Asisten analisis",
    "Ringkasan Insight": "Ringkasan temuan",
}

NAV_GENERAL = [
    ("Dashboard", "app.py", ":material/dashboard:"),
    ("Market Segmentation", "pages/1_Market_Segmentation.py", ":material/hub:"),
    ("Customer Reviews", "pages/2_Customer_Reviews.py", ":material/reviews:"),
    ("Demand Forecasting", "pages/3_Demand_Forecasting.py", ":material/trending_up:"),
    ("Shipping & Logistics", "pages/4_Shipping_and_Logistics.py", ":material/local_shipping:"),
    ("Chatbot", "pages/5_Chatbot.py", ":material/smart_toy:"),
    ("Ringkasan Insight", "pages/6_Ringkasan_Insight.py", ":material/insights:"),
]

# The three bars echo the monthly order series.
LOGO_SVG = (
    '<svg width="24" height="24" viewBox="0 0 24 24" aria-hidden="true" fill="#2457A7">'
    '<path d="M1 12h5v10H1zM9 3h5v19H9zM17 7h5v15h-5z"/></svg>'
)

_ss = st.session_state

def _toggle_sidebar():
    _ss.sb_open = not _ss.sb_open

def _open_sidebar():
    _ss.sb_open = True

def _btn(label, **kw):
    try:
        return st.button(label, width="stretch", **kw)
    except TypeError:
        return st.button(label, use_container_width=True, **kw)

def _nav_item(name, path, icon, current, collapsed):
    label = PAGE_LABELS.get(name, name)
    clicked = _btn(label, icon=icon, key=f"nav_{name}", help=label if collapsed else None,
                   type="primary" if name == current else "secondary")
    if clicked and name != current:
        st.switch_page(path)

def render_sidebar(current):
    _ss.setdefault("sb_open", True)
    _ss.setdefault("_f_cat", [])
    _ss.setdefault("_f_state", [])
    _ss.setdefault("_f_per", (MONTHS[0], MONTHS[-1]))

    with st.sidebar:
        if _ss.sb_open:
            brand, toggle = st.columns([5, 1], vertical_alignment="center")
            brand.markdown(f'<div class="sb-brand">{LOGO_SVG}<span>Olist <b>Analytics</b></span></div>',
                           unsafe_allow_html=True)
            toggle.button("", icon=":material/left_panel_close:", key="sb_toggle",
                          on_click=_toggle_sidebar, help="Ciutkan menu")
        else:
            st.markdown(f'<div class="sb-rail-logo">{LOGO_SVG}</div>', unsafe_allow_html=True)
            st.button("", icon=":material/left_panel_open:", key="sb_toggle",
                      on_click=_toggle_sidebar, help="Buka menu")
        for group, items in (("Laporan", NAV_GENERAL[:5]), ("Analisis", NAV_GENERAL[5:])):
            marker = f'<div class="sb-label">{group}</div>' if _ss.sb_open else '<div class="sb-rail-sep"></div>'
            st.markdown(marker, unsafe_allow_html=True)
            for name, path, icon in items:
                _nav_item(name, path, icon, current, collapsed=not _ss.sb_open)
        if _ss.sb_open:
            st.markdown(
                '<aside class="sb-info"><b>Olist Brasil</b><span>Data 2016–2018</span>'
                '<details><summary>Tentang data</summary>'
                '<p>Brazilian E-Commerce (Olist) dan Olist Order Reviews Translated. '
                'Cakupan sekitar 100 ribu pesanan.</p>'
                f'<p>Periode analisis utama {ym_name(MONTHS[0])} – {ym_name(MONTHS[-1])}. '
                'Prediksi permintaan menggunakan data simulasi.</p></details></aside>',
                unsafe_allow_html=True,
            )


CHATBOT_PAGE = ("Chatbot", "pages/5_Chatbot.py")

# Kata kunci tambahan agar pencarian menemukan halaman lewat istilah lain
SEARCH_KEYWORDS = {
    "Dashboard": "ringkasan penjualan order pesanan revenue pendapatan pengiriman logistik terlambat kepuasan tren wilayah state",
    "Market Segmentation": "pola pembelian asosiasi association rules keranjang segmentasi cluster kategori produk lift",
    "Customer Reviews": "ulasan review sentimen positif negatif keluhan rating bintang nlp topik",
    "Demand Forecasting": "prediksi forecast permintaan demand proyeksi tren xgboost",
    "Shipping & Logistics": "pengiriman shipping logistik ongkir freight stok seller kurir jarak estimasi",
    "Chatbot": "chatbot tanya bot gemini asisten ai",
    "Ringkasan Insight": "ikhtisar temuan insight analitik bukti tindakan rekomendasi ringkasan",
}

def _pick_result(path):
    """Dipanggil saat hasil pencarian diklik: kosongkan kolom cari dan catat halaman tujuan."""
    _ss["topbar_search"] = ""
    _ss["_goto"] = path


def _search_pages(query):
    """Cari halaman berdasarkan nama atau kata kunci; semua kata pada query harus cocok."""
    tokens = query.lower().split()
    items = list(NAV_GENERAL) + list(globals().get("NAV_HELP", []))
    hits = []
    for name, path, icon in items:
        hay = f"{name} {PAGE_LABELS.get(name, '')} {SEARCH_KEYWORDS.get(name, '')}".lower()
        if all(t in hay for t in tokens):
            hits.append((0 if all(t in name.lower() for t in tokens) else 1, name, path, icon))
    return [h[1:] for h in sorted(hits, key=lambda h: h[0])][:6]

def render_topbar(current):
    target = _ss.pop("_goto", None)          # pindah halaman hasil klik pencarian
    if target:
        st.switch_page(target)
    with st.container(key="app_topbar"):
        c_search, c_chat = st.columns([6, 1], vertical_alignment="center")
        with c_search:
            kw = dict(label_visibility="collapsed", key="topbar_search",
                      placeholder="Cari laporan atau topik…")
            try:
                st.text_input("Cari", icon=":material/search:", **kw)
            except TypeError:      # Streamlit versi lama belum punya parameter icon
                st.text_input("Cari", **kw)
        with c_chat:
            if st.button("Tanya asisten", icon=":material/chat_bubble_outline:", key="topbar_chat", help="Buka asisten analisis") \
                    and current != CHATBOT_PAGE[0]:
                st.switch_page(CHATBOT_PAGE[1])

        query = (_ss.get("topbar_search") or "").strip()
        if query:
            hits = _search_pages(query)
            st.markdown('<div class="topbar-hit-label">Hasil pencarian</div>', unsafe_allow_html=True)
            if not hits:
                st.caption(f"Tidak ada halaman yang cocok dengan “{query}”.")
            else:
                cols = st.columns(4)      # lebar tombol hasil tetap, berapa pun jumlah hasilnya
                for i, (name, path, icon) in enumerate(hits):
                    with cols[i % len(cols)]:
                        _btn(PAGE_LABELS.get(name, name), icon=icon, key=f"srch_{name}", on_click=_pick_result,
                             args=(path if name != current else None,),
                             type="primary" if name == current else "secondary")

# =====================================================================
# Kartu grafik (latar putih) + filter bulan per grafik
# =====================================================================
CHART_H = 205            # tinggi area grafik (px)
MONTH_ID = dict(zip(("01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12"),
                    ("Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des")))

def month_filter(key, months, mode="single"):
    """Filter bulan kecil di pojok kartu.
    mode="single": pilih satu bulan atau "Semua bulan" -> (bulan, bulan) / (None, None)
    mode="range": pilih rentang bulan (untuk grafik tren) -> (awal, akhir)"""
    months = sorted(months)
    if not months:
        return (None, None)
    key = f"{key}_{months[0]}_{months[-1]}"
    if mode == "range":
        if len(months) < 2:
            return (months[0], months[0])
        return tuple(st.select_slider("Bulan", options=months, value=(months[0], months[-1]), key=key,
                                      label_visibility="collapsed"))
    pilihan = st.selectbox("Bulan", ["Semua bulan"] + months, key=key, label_visibility="collapsed")
    return (None, None) if pilihan == "Semua bulan" else (pilihan, pilihan)


def card_header(title, key, months, mode="single", sub=None):
    """Judul kartu di kiri, filter bulan di kanan. Mengembalikan pilihan bulan (awal, akhir)."""
    c_title, c_filter = st.columns([4, 3] if mode == "range" else [5, 3], vertical_alignment="center")
    c_title.markdown(f'<div class="cc-title">{title}</div>' +
                     (f'<div class="cc-sub">{sub}</div>' if sub else ""), unsafe_allow_html=True)
    with c_filter:
        return month_filter(key, months, mode)


def _pick(kind, label, options, key):
    """Tombol pilihan (segmented_control / pills); fallback ke radio horizontal."""
    st.caption(label)
    fmt = lambda v: MONTH_ID.get(v, v)
    fn = getattr(st, kind, None)
    if fn is None:
        return st.radio(label, options, horizontal=True, key=key, label_visibility="collapsed", format_func=fmt)
    return fn(label, options, default=options[0], key=key, label_visibility="collapsed", format_func=fmt) or options[0]


def _popover(label):
    for kw in ({"icon": ":material/calendar_month:", "width": "stretch"},
               {"icon": ":material/calendar_month:", "use_container_width": True}, {}):
        try:
            return st.popover(label, **kw)
        except TypeError:
            continue


def ym_filter(key, months):
    """Tombol Tahun & Bulan per grafik -> (tahun, bulan), atau None untuk semua."""
    months = sorted(months)
    if not months:
        return (None, None)
    key = f"{key}_{months[0]}_{months[-1]}"
    ky, km = f"{key}_y", f"{key}_m"
    years = ["Semua"] + sorted({m[:4] for m in months})
    mons = ["Semua"] + sorted({m[5:7] for m in months})
    y0, m0 = _ss.get(ky) or "Semua", _ss.get(km) or "Semua"
    parts = ([MONTH_ID.get(m0, m0)] if m0 != "Semua" else []) + ([y0] if y0 != "Semua" else [])
    with _popover(" ".join(parts) or "Semua periode"):
        y = _pick("segmented_control", "Tahun", years, ky)
        m = _pick("pills", "Bulan", mons, km)
    return (None if y == "Semua" else y, None if m == "Semua" else m)


def card_header_ym(title, key, months, sub=None):
    """Judul kartu di kiri, tombol Tahun & Bulan di kanan. Mengembalikan (tahun, bulan)."""
    c_title, c_filter = st.columns([5, 3], vertical_alignment="center")
    c_title.markdown('<div class="cc-head"><div class="cc-title">' + title + '</div>' +
                     (f'<div class="cc-sub">{sub}</div>' if sub else "") + '</div>', unsafe_allow_html=True)
    with c_filter:
        return ym_filter(key, months)


def filter_ym(df, col, sel):
    """Saring DataFrame (YYYY-MM) berdasarkan (tahun, bulan); None berarti semua."""
    year, month = sel
    s_ = df[col].astype(str)
    mask = pd.Series(True, index=df.index)
    if year:
        mask &= s_.str[:4] == year
    if month:
        mask &= s_.str[5:7] == month
    return df[mask]


def between_months(df, col, sel):
    """Saring DataFrame ke bulan terpilih; sel=(None, None) berarti semua."""
    if sel[0] is None:
        return df
    return df[df[col].between(*sel)]


def show_chart(chart, height=None):
    """Gunakan tampilan yang sama tanpa mengubah data atau skala grafik."""
    chart = style_chart(chart.properties(height=height or CHART_H,
                        padding={"left": 2, "right": 5, "top": 8, "bottom": 3}))
    try:
        st.altair_chart(chart, width="stretch", theme=None)
    except TypeError:
        st.altair_chart(chart, use_container_width=True, theme=None)
    pending = _ss.pop("_note", None)
    if pending:
        insight(pending)


def esc(x):
    """Escape teks dari data sebelum disisipkan ke insight HTML."""
    return html.escape(str(x))


def bold(x):
    return f"<b>{esc(x)}</b>"


def insight(text):
    """Kotak insight kecil (HTML)."""
    st.markdown(f'<details class="cc-insight"><summary>Baca ringkasan</summary><div>{text}</div></details>',
                unsafe_allow_html=True)


def note(text):
    """Simpan insight untuk ditampilkan otomatis tepat setelah grafik digambar."""
    _ss["_note"] = text


def ym_name(ym):
    s = str(ym)
    return f"{MONTH_ID.get(s[5:7], s[5:7])} {s[:4]}" if len(s) >= 7 else s


def chg(new, old, nd=1):
    """Format perubahan relatif new terhadap old."""
    if old is None or new is None or pd.isna(old) or pd.isna(new) or old == 0:
        return "tidak dapat dibandingkan"
    p = (new / old - 1) * 100
    return f"{'naik' if p >= 0 else 'turun'} {idn(abs(p), nd)}%"


def trend_text(df, x, y, what, nd=1, unit="", mode="pct", delta_unit=""):
    """Kalimat ringkas untuk tren bulanan: puncak, titik terendah, dan perubahan awal ke akhir."""
    d = df.dropna(subset=[y]).sort_values(x)
    if d.empty:
        return ""
    hi, lo = d.loc[d[y].idxmax()], d.loc[d[y].idxmin()]
    t = f"{what} tertinggi di {bold(ym_name(hi[x]))} ({idn(hi[y], nd)}{unit})"
    if len(d) > 1:
        first, last = d.iloc[0], d.iloc[-1]
        if mode == "abs":
            delta = last[y] - first[y]
            ch = f"{'naik' if delta >= 0 else 'turun'} {idn(abs(delta), nd)}{delta_unit}"
        else:
            ch = chg(last[y], first[y])
        t += f", terendah di {ym_name(lo[x])} ({idn(lo[y], nd)}{unit}). Dari {ym_name(first[x])} ke {ym_name(last[x])} {ch}"
    return t + "."


def setup(current):
    st.set_page_config(page_title=f"{PAGE_LABELS.get(current, current)} · {APP_NAME}", page_icon=":material/analytics:", layout="wide",
                       initial_sidebar_state="auto")
    _ss.setdefault("sb_open", True)
    install_shared_styles(sidebar_open=_ss.sb_open)
    render_sidebar(current)
    render_topbar(current)
    df = load_orders()

    f_cat, f_state, f_per = _ss._f_cat, _ss._f_state, _ss._f_per
    if not isinstance(f_per, (tuple, list)) or len(f_per) != 2:
        f_per = (MONTHS[0], MONTHS[-1])
    f_per = tuple(f_per)

    # Jika filter kosong (default awal), tampilkan seluruh kategori & state
    active_cats = f_cat if f_cat else CATS
    active_states = f_state if f_state else STATES

    d = df[df.kategori.isin(active_cats) & df.state.isin(active_states) & df.bulan.between(*f_per)]
    if d.empty:
        st.warning("Tidak ada data untuk filter ini. Ubah filter di sidebar.")
        st.stop()
    data_views = build_data_views(df, source="synthetic")
    filtered_data_views = build_data_views(d, source="synthetic")
    return SimpleNamespace(df=df, d=d, f_cat=f_cat, f_state=f_state, f_per=f_per,
                           active_cats=active_cats, active_states=active_states,
                           data_views=data_views, filtered_data_views=filtered_data_views,
                           data_source=data_views.source)

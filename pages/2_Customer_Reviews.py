## Halaman Ulasan Pelanggan (analisis sentimen).

import re
import unicodedata
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from components.ui import chart_card, render_page_heading, render_section_heading, style_chart

from common import setup, idn
from core.data_contracts import DataContractError
from core.data_loading import dataset_revision, load_dataset, load_model_artifact

ctx = setup("Customer Reviews")

ORDER = ["positive", "neutral", "negative"]

# ---- Konstanta halaman Sentimen (angka dari notebook NLP) ----
LABEL_ID = {"positive": "Positif", "neutral": "Netral", "negative": "Negatif"}

SENT_COLORS = {"positive": "#16796E", "neutral": "#89939F", "negative": "#B34131"}

# Hasil penggabungan ulasan dengan data pengiriman di notebook (tidak ada di CSV prediksi).
# Perbarui jika notebook dijalankan ulang.
LATE_VS_ONTIME = {
    "Tepat waktu": {"positive": 58.9, "neutral": 15.3, "negative": 25.8},
    "Terlambat": {"positive": 14.3, "neutral": 10.8, "negative": 74.9},
}

MODEL_CV_F1 = 0.953  # Macro-F1 cross-validation 5-fold, Linear SVM + TF-IDF

N_LABELED = 1500     # jumlah ulasan berlabel manual untuk melatih model

# ---------------- NLP: loader & preprocessing ----------------
def load_sentiment():
    # Hasil notebook NLP: prediksi_sentiment.csv (atau prediksi_sentiment_YYYYMMDD.csv)
    sdf = load_dataset("sentiment_predictions", columns=["review_id", "review_score", "text_raw", "Predicted_Label", "Confidence"])
    return sdf.drop_duplicates("review_id")

def load_sentiment_model():
    return load_model_artifact("sentiment_model")

@st.cache_data
def load_category_sentiment(sentiment_revision, metadata_revision):
    """Sentimen per kategori produk: gabung prediksi sentimen dengan reviews_for_nlp.csv lewat review_id.
    Return (tabel_kategori, %positif_keseluruhan, %negatif_keseluruhan) atau None bila file belum ada."""
    sdf = load_sentiment()
    m = load_dataset("review_metadata", columns=["review_id", "product_category_name_english"]).drop_duplicates("review_id")
    j = sdf.merge(m, on="review_id", how="inner").dropna(subset=["product_category_name_english"])
    if j.empty:
        return None
    ct = pd.crosstab(j["product_category_name_english"], j["Predicted_Label"])
    for c in ORDER:
        if c not in ct.columns:
            ct[c] = 0
    n = ct[ORDER].sum(axis=1)
    out = pd.DataFrame({"kategori": ct.index, "n_ulasan": n.values,
                        "pct_positif": (ct["positive"] / n * 100).values,
                        "pct_negatif": (ct["negative"] / n * 100).values}).reset_index(drop=True)
    return out, float((j["Predicted_Label"] == "positive").mean() * 100), float((j["Predicted_Label"] == "negative").mean() * 100)

# Salinan persis preprocess_light() di notebook (model dilatih pada teks "light").
CONTRACTIONS = [
    (r"\bcan't\b", "can not"), (r"\bcannot\b", "can not"), (r"\bwon't\b", "will not"),
    (r"\bshan't\b", "shall not"), (r"\bain't\b", "is not"), (r"n't\b", " not"),
    (r"'re\b", " are"), (r"'m\b", " am"), (r"'ve\b", " have"), (r"'ll\b", " will"),
    (r"'d\b", " would"), (r"'s\b", ""),
]

EMOTICONS = {":)": " smile ", ":-)": " smile ", "=)": " smile ", ":d": " laugh ",
             ":(": " sad ", ":-(": " sad ", ";)": " wink ", ":'(": " cry "}

NORMALIZE = {"u": "you", "ur": "your", "plz": "please", "pls": "please", "thx": "thanks",
             "thanx": "thanks", "tks": "thanks", "gr": "great", "gud": "good", "bcz": "because",
             "cuz": "because", "coz": "because", "ok": "okay", "okey": "okay", "bom": "good",
             "boa": "good", "otimo": "excellent", "nao": "not", "produto": "product",
             "obrigado": "thanks"}

ANON_NAMES = {"lannister", "targaryen", "stark", "baratheon", "tyrell", "greyjoy", "arryn",
              "tully", "martell"}

try:
    import emoji as _emoji
except Exception:  # paket emoji opsional
    _emoji = None

def clean_light(text):
    text = str(text).replace("\u2019", "'").replace("`", "'")
    if _emoji is not None:
        text = _emoji.demojize(text, delimiters=(" ", " ")).replace("_", " ")
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    for pattern, repl in CONTRACTIONS:
        text = re.sub(pattern, repl, text)
    for emo, word in EMOTICONS.items():
        text = text.replace(emo, word)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = []
    for w in text.split():
        w = NORMALIZE.get(w, w)
        if w in ANON_NAMES:
            continue
        tokens.extend(w.split())
    return " ".join(t for t in tokens if len(t) > 1)

# Tema keluhan: pencocokan kata kunci pada ulasan NEGATIF (satu ulasan bisa masuk >1 tema).
THEMES = {
    "Barang belum/tidak sampai": r"(not|n't|never)\s+(yet\s+)?(been\s+)?(receiv|arriv|deliver|came|come)|still\s+(waiting|have not|haven't|did not)|\bwaiting\b|where is|when will|not\s+(yet\s+)?arrived",
    "Pengiriman terlambat": r"\blate\b|delay|deadline|stipulated|took\s+(too\s+)?(long|more)|so long|too long|after the (date|term|period)|beyond",
    "Produk rusak/cacat": r"defect|broken|damag|\bbroke|not work|does not work|doesn't work|faulty|poor quality|bad quality|low quality|crooked|torn|crushed",
    "Tidak sesuai deskripsi / salah barang": r"different|not match|doesn't match|wrong|advertis|photo|description|not what|incorrect|another product|other product|not the same|fake|counterfeit|came in (white|black|blue|red|green)|exchange",
    "Barang kurang / tidak lengkap": r"missing|incomplete|\b(only|just)\s+(one|two|three|\d)|\d\s+(out )?of (the )?\d|one of the|part of|\bhalf\b",
    "Layanan penjual / CS buruk": r"contact|answer|respon|refund|customer service|no one|nobody|support|reply|e-?mail|complain|cancel|return",
}

def theme_table(neg_texts):
    t = neg_texts.fillna("").str.lower().str.replace("\u2019", "'", regex=False)
    rows = [(name, t.str.contains(p, regex=True).mean() * 100) for name, p in THEMES.items()]
    out = pd.DataFrame(rows, columns=["Tema", "% ulasan negatif"])
    return out.sort_values("% ulasan negatif", ascending=False).reset_index(drop=True)

# Kata umum yang tidak informatif untuk "ulasan pelanggan" (negasi tetap dipertahankan).
_KEEP = {"no", "not", "nor", "never", "very", "too", "but", "only", "more", "most", "against"}

_EXTRA_STOP = {"product", "products", "produto", "did", "does", "do", "bought", "buy", "purchase", "purchased",
               "got", "get", "came", "come", "one", "order", "ordered", "item", "thing", "make", "made",
               "just", "also", "really", "still", "even", "ok", "okay"}

_LEMMA = {"received": "receive", "receiving": "receive", "delivered": "deliver", "arrived": "arrive",
          "recommended": "recommend", "satisfied": "satisfy", "liked": "like", "loved": "love",
          "wanted": "want", "expected": "expect", "waiting": "wait", "waited": "wait"}

@st.cache_data
def sentiment_terms(sentiment_revision):
    """Kata & frasa paling sering per sentimen (dari teks ulasan)."""
    from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
    sdf = load_sentiment()
    stop = list((set(ENGLISH_STOP_WORDS) - _KEEP) | _EXTRA_STOP)
    clean = sdf["text_raw"].fillna("").map(
        lambda t: " ".join(_LEMMA.get(w, w) for w in clean_light(t).split()))
    out = {}
    for lbl in ORDER:
        x = clean[sdf["Predicted_Label"] == lbl]
        res = []
        for ng, mdf in [((1, 1), 5), ((2, 2), 5)]:
            cv = CountVectorizer(stop_words=stop, ngram_range=ng, min_df=mdf)
            m = cv.fit_transform(x)
            f = pd.Series(np.asarray(m.sum(axis=0)).ravel(), index=cv.get_feature_names_out()).nlargest(10)
            res.append(f.rename_axis("istilah").reset_index(name="jumlah"))
        out[lbl] = tuple(res)
    return out

def draw(chart):
    st.altair_chart(style_chart(chart), width="stretch", theme=None)


def recommendation_label(value):
    # Keep the original category codes for filtering and CSV export.
    return value.lstrip("⚪🔴🟢🔵🟡 ")


def ranked_bars(data, category, measure, color, fmt, tips, *, height, limit=145):
    """Place values at the ends of bars so the ranking can be read without hovering."""
    base = alt.Chart(data).encode(
        y=alt.Y(f"{category}:N", sort=data[category].tolist(), title=None,
                axis=alt.Axis(labelLimit=limit, labelOverlap=False, grid=False)),
        x=alt.X(f"{measure}:Q", axis=None, scale=alt.Scale(zero=True, nice=False)),
        tooltip=tips,
    )
    label = (f"replace(format(datum['{measure}'], '.1f'), '.', ',') + '%'"
             if fmt == "percent" else f"replace(format(datum['{measure}'], ',.0f'), ',', '.')")
    values = base.transform_calculate(display=label).mark_text(
        align="left", dx=5, color="#272B32"
    ).encode(text="display:N")
    return (base.mark_bar(color=color, size=11) + values).properties(height=height, padding={"right": 48})


def composition(data, group, order, label, *, height):
    """Use the same left-to-right sentiment order for ratings and delivery status."""
    labels = [LABEL_ID[item] for item in ORDER]
    bars = alt.Chart(data).transform_stack(
        stack="persen", groupby=[group], sort=[alt.SortField(field="sentimen", order="descending")],
        offset="normalize", as_=["start", "end"],
    ).transform_calculate(
        middle="(datum.start + datum.end) / 2",
        share="replace(format(datum.persen, '.1f'), '.', ',') + '%'",
    ).encode(
        y=alt.Y(f"{group}:N", title=None, sort=order, axis=alt.Axis(grid=False)),
        tooltip=[alt.Tooltip(f"{group}:N", title=label), alt.Tooltip("sentimen:N", title="Sentimen"),
                 alt.Tooltip("share:N", title="Porsi ulasan")],
    )
    body = bars.mark_bar(size=25).encode(
        x=alt.X("start:Q", title=None, scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".0%", values=[0, .25, .5, .75, 1], grid=False)),
        x2="end:Q",
        color=alt.Color("sentimen:N", title=None,
                        scale=alt.Scale(domain=labels, range=[SENT_COLORS[item] for item in ORDER]),
                        legend=alt.Legend(orient="top", columns=3, symbolType="square", columnPadding=12)),
    )
    # Narrow segments retain precise percentages in the tooltip.
    numbers = bars.mark_text(fontSize=11, fontWeight=600).encode(
        x=alt.X("middle:Q", title=None),
        text=alt.condition("(datum.end - datum.start) * width > 43", alt.Text("share:N"), alt.value("")),
        color=alt.condition("datum.sentimen === 'Netral'", alt.value("#15191D"), alt.value("white")),
    )
    return (body + numbers).properties(height=height)


def render_sentimen():
    with st.container(key="customer-reviews-page"):
        render_page_heading(
            "Ulasan pelanggan",
            "Sentimen dalam teks ulasan menurut skor bintang, waktu pengiriman, dan kategori produk.",
        )
        try:
            sdf = load_sentiment()
        except DataContractError as exc:
            st.error(str(exc))
            return

        share = (sdf["Predicted_Label"].value_counts(normalize=True) * 100).reindex(ORDER).fillna(0)
        with st.container(key="customer-review-kpis"):
            k = st.columns(4)
            k[0].metric("Ulasan dianalisis", idn(len(sdf)))
            k[1].metric("Positif", idn(share["positive"], 1) + "%")
            k[2].metric("Netral", idn(share["neutral"], 1) + "%")
            k[3].metric("Negatif", idn(share["negative"], 1) + "%")

        dom = [LABEL_ID[o] for o in ORDER]
        tones = alt.Color("sentimen:N", legend=None,
                          scale=alt.Scale(domain=dom, range=[SENT_COLORS[o] for o in ORDER]))
        t1, t3, t5, t4 = st.tabs(["Ringkasan", "Keluhan", "Rekomendasi produk", "Coba prediksi"])

        with t1:
            stars, delivery = st.columns([1.4, 1])
            with stars, chart_card("reviews-stars", "Sentimen menurut skor bintang",
                                   "Setiap baris mewakili seluruh ulasan dengan skor yang sama."):
                ct = pd.crosstab(sdf["review_score"], sdf["Predicted_Label"], normalize="index") * 100
                ct = ct.reindex(columns=ORDER, fill_value=0)
                long = ct.reset_index().melt(id_vars="review_score", var_name="sentimen", value_name="persen")
                long["sentimen"] = long["sentimen"].map(LABEL_ID)
                long["bintang"] = "★" + long["review_score"].astype(int).astype(str)
                draw(composition(long, "bintang", [f"★{n}" for n in range(5, 0, -1)], "Bintang", height=250))
                _low = sdf[sdf["review_score"] <= 2]
                _high = sdf[sdf["review_score"] >= 4]
            with delivery, chart_card("reviews-timing", "Sentimen menurut pengiriman",
                                      "Persentase ulasan untuk setiap status pengiriman."):
                lt = pd.DataFrame(LATE_VS_ONTIME).T.reset_index().rename(columns={"index": "status"})
                lt = lt.melt(id_vars="status", var_name="sentimen", value_name="persen")
                lt["sentimen"] = lt["sentimen"].map(LABEL_ID)
                draw(composition(lt, "status", ["Tepat waktu", "Terlambat"], "Pengiriman", height=155))
                _a = LATE_VS_ONTIME["Terlambat"]["negative"]
                _b = LATE_VS_ONTIME["Tepat waktu"]["negative"]
                st.markdown(
                    f"Ulasan negatif mencapai **{idn(_a, 1)}%** pada pesanan yang terlambat "
                    f"dan **{idn(_b, 1)}%** pada pesanan yang tiba tepat waktu."
                )

            mix, length, model = st.columns([1, 1, 1.2])

            def sentiment_bars(data, measure, label, suffix=""):
                expression = f"replace(format(datum.{measure}, '.1f'), '.', ',') + '{suffix}'"
                base = alt.Chart(data).transform_calculate(display=expression).encode(
                    y=alt.Y("sentimen:N", sort=dom, title=None, axis=alt.Axis(grid=False)),
                    x=alt.X(f"{measure}:Q", axis=None, scale=alt.Scale(zero=True, nice=False)),
                    tooltip=[alt.Tooltip("sentimen:N", title="Sentimen"),
                             alt.Tooltip("display:N", title=label)],
                )
                values = base.mark_text(align="left", dx=5, color="#272B32").encode(text="display:N")
                draw((base.mark_bar(size=14).encode(color=tones) + values).properties(
                    height=126, padding={"right": 48}
                ))

            with mix, chart_card("reviews-mix", "Porsi seluruh ulasan", "Persentase menurut sentimen"):
                distribution = share.rename(index=LABEL_ID).reset_index()
                distribution.columns = ["sentimen", "persen"]
                sentiment_bars(distribution, "persen", "Porsi", "%")
            with length, chart_card("reviews-length", "Panjang ulasan", "Rata-rata kata per ulasan"):
                nw = sdf["text_raw"].fillna("").str.split().str.len()
                ln = nw.groupby(sdf["Predicted_Label"]).mean().reindex(ORDER)
                lnd = pd.DataFrame({"sentimen": [LABEL_ID[i] for i in ln.index], "kata": ln.values})
                sentiment_bars(lnd, "kata", "Rata-rata kata")
            with model, chart_card("reviews-model", "Cakupan analisis"):
                low_conf = (sdf["Confidence"] < 0.6).mean() * 100
                st.write(
                    "Analisis hanya mencakup ulasan yang berisi teks. "
                    f"Sekitar {idn(low_conf, 0)}% prediksi memiliki tingkat keyakinan di bawah 60%."
                )
                with st.expander("Cara model menilai ulasan"):
                    st.write(
                        f"Model Linear SVM dengan TF-IDF dilatih menggunakan {idn(N_LABELED)} ulasan "
                        f"berlabel manual. Skor macro-F1 pada validasi silang lima lipatan adalah "
                        f"{idn(MODEL_CV_F1, 3)}. Skor bintang dan sentimen teks dapat berbeda."
                    )

        # ---------------- Penyebab keluhan
        with t3:
            neg = sdf[sdf["Predicted_Label"] == "negative"]
            top_l, top_r = st.columns([1.05, 1.35])
            with top_l, chart_card("reviews-complaints", "Tema keluhan", "Persentase ulasan negatif yang memuat kata kunci tiap tema"):
                tt = theme_table(neg["text_raw"])
                draw(ranked_bars(
                    tt, "Tema", "% ulasan negatif", SENT_COLORS["negative"], "percent",
                    [alt.Tooltip("Tema:N"), alt.Tooltip("% ulasan negatif:Q", format=".1f")],
                    height=235, limit=170,
                ))
                _top = tt.iloc[0]
                st.caption("Satu ulasan bisa memuat lebih dari satu keluhan, dan sebagian tidak masuk tema mana pun.")
            with top_r, chart_card("reviews-samples", "Contoh ulasan", "Sampel dengan tingkat keyakinan model minimal 90%"):
                f_sel, f_btn = st.columns([2, 1], vertical_alignment="bottom")
                pick = f_sel.selectbox("Sentimen", ORDER, format_func=LABEL_ID.get)
                if "nlp_seed" not in st.session_state:
                    st.session_state.nlp_seed = 0
                if f_btn.button("Contoh lain", width="stretch"):
                    st.session_state.nlp_seed += 1
                pool = sdf[(sdf["Predicted_Label"] == pick) & (sdf["Confidence"] >= 0.9)]
                sample = pool.sample(min(8, len(pool)), random_state=st.session_state.nlp_seed)
                st.dataframe(sample[["review_score", "text_raw"]].rename(
                    columns={"review_score": "Bintang", "text_raw": "Ulasan"}),
                    hide_index=True, width="stretch", height=232,
                    column_config={"Bintang": st.column_config.NumberColumn(width=76),
                                   "Ulasan": st.column_config.TextColumn(width="large")})
                if sample.empty:
                    st.caption("Tidak ada sampel untuk sentimen ini. Pilih sentimen lain.")

            render_section_heading("Kata dan frasa yang sering muncul", "Jumlah kemunculan dalam teks ulasan setelah kata umum disaring.")
            terms = sentiment_terms(dataset_revision("sentiment_predictions"))
            if terms is None:
                st.warning("Periksa berkas prediksi sentimen untuk menampilkan kata dan frasa.")
            else:
                def term_rankings(index, title):
                    for col, lbl in zip(st.columns(3), ORDER):
                        with col, chart_card(f"reviews-terms-{lbl}-{index}", f"{title} · {LABEL_ID[lbl].lower()}"):
                            draw(ranked_bars(
                                terms[lbl][index], "istilah", "jumlah", SENT_COLORS[lbl], "count",
                                [alt.Tooltip("istilah:N", title=title), alt.Tooltip("jumlah:Q", title="Kemunculan")],
                                height=235, limit=112,
                            ))

                term_rankings(0, "Kata")
                with st.expander("Frasa yang sering muncul menurut sentimen"):
                    term_rankings(1, "Frasa")
                st.caption("Contoh kata yang disaring meliputi *product* dan *order*. Kata negasi tetap dihitung.")

        # ---------------- Rekomendasi produk berdasarkan sentimen
        with t5:
            render_section_heading("Prioritas kategori", "Penilaian memerlukan sedikitnya 30 ulasan per kategori. Garis putus-putus menunjukkan rata-rata semua ulasan yang memiliki kategori.")
            category_error = None
            try:
                cs_all = load_category_sentiment(
                    dataset_revision("sentiment_predictions"), dataset_revision("review_metadata"))
            except DataContractError as exc:
                cs_all, category_error = None, str(exc)
            if cs_all is None:
                if category_error:
                    st.warning(f"Rekomendasi per kategori tidak tersedia: {category_error}")
                else:
                    st.info("Tambahkan metadata ulasan yang memenuhi kontrak di folder data/ untuk melihat "
                            "sentimen pelanggan per kategori produk.")
            else:
                cs_tbl, ov_pos, ov_neg = cs_all
                lab = lambda v: str(v).replace("_", " ").strip().title()

                # volume & cluster dari hasil segmentasi (opsional)
                try:
                    cc = load_dataset("category_clusters", columns=["product_category_name_english", "n_orders", "cluster"])
                except DataContractError as exc:
                    cc = None
                    st.warning(f"Volume/cluster kategori memakai fallback jumlah ulasan: {exc}")
                cat = cs_tbl.copy()
                if cc is not None:
                    cat = cat.merge(cc, left_on="kategori", right_on="product_category_name_english", how="left")
                    cat["volume"] = cat["n_orders"].fillna(cat["n_ulasan"])
                else:
                    cat["volume"] = cat["n_ulasan"]
                med_vol = cat["volume"].median()

                def _rec(r):
                    if r["n_ulasan"] < 30:
                        return "⚪ Ulasan terlalu sedikit"
                    if r["pct_negatif"] >= ov_neg + 5:
                        return "🔴 Perbaiki dulu"
                    if r["pct_positif"] >= ov_pos + 5 and r["volume"] >= med_vol:
                        return "🟢 Promosikan"
                    if r["pct_positif"] >= ov_pos + 5:
                        return "🔵 Dorong visibilitas"
                    return "🟡 Pertahankan"

                cat["Rekomendasi"] = cat.apply(_rec, axis=1)
                cat["Kategori"] = cat["kategori"].apply(lab)
                cnt = cat["Rekomendasi"].value_counts()

                m = st.columns(4)
                m[0].metric("Layak dipromosikan", idn(cnt.get("🟢 Promosikan", 0)))
                m[1].metric("Dorong visibilitas", idn(cnt.get("🔵 Dorong visibilitas", 0)))
                m[2].metric("Perlu diperbaiki", idn(cnt.get("🔴 Perbaiki dulu", 0)))
                m[3].metric("Kategori dinilai", idn((cat["n_ulasan"] >= 30).sum()) + " dari " + idn(len(cat)))

                names = {"n_ulasan": "Jumlah Ulasan", "pct_positif": "% Positif", "pct_negatif": "% Negatif"}
                def _grp_chart(g, col, color, avg):
                    g = g.sort_values(col, ascending=False)
                    bars = alt.Chart(g).mark_bar(color=color, size=12).encode(
                        x=alt.X(f"{col}:Q", scale=alt.Scale(domain=[0, 100]),
                                axis=alt.Axis(values=[0, 25, 50, 75, 100]),
                                title="% ulasan positif" if col == "pct_positif" else "% ulasan negatif"),
                        y=alt.Y("Kategori:N", sort=g["Kategori"].tolist(), title=None, axis=alt.Axis(labelLimit=140, labelOverlap=False)),
                        tooltip=["Kategori", alt.Tooltip("n_ulasan:Q", title="Jumlah ulasan"),
                                 alt.Tooltip("pct_positif:Q", format=".1f", title="% Positif"),
                                 alt.Tooltip("pct_negatif:Q", format=".1f", title="% Negatif")])
                    lbl = bars.transform_calculate(
                        display=f"replace(format(datum.{col}, '.1f'), '.', ',') + '%'"
                    ).mark_text(align="left", dx=5, color="#272B32").encode(text="display:N")
                    rule = alt.Chart(pd.DataFrame({"x": [avg]})).mark_rule(color="#596273", strokeDash=[4, 4]).encode(x="x:Q")
                    return (bars + lbl + rule).properties(background="#FFFFFF", height=max(200, 23 * len(g) + 60))

                l, r = st.columns(2)
                with l, chart_card("reviews-promote", "Layak dipromosikan"):
                    st.caption("Positif ≥ 5 poin persentase di atas rata-rata dan volume ≥ median.")
                    g = cat[cat["Rekomendasi"] == "🟢 Promosikan"]
                    if g.empty:
                        st.info("Belum ada kategori yang memenuhi kriteria ini.")
                    else:
                        draw(_grp_chart(g, "pct_positif", SENT_COLORS["positive"], ov_pos))
                        _gt = g.sort_values("pct_positif", ascending=False).iloc[0]
                        st.caption(f"Rata-rata keseluruhan mencapai {idn(ov_pos, 1)}% positif.")
                with r, chart_card("reviews-improve", "Perlu diperbaiki"):
                    st.caption("Negatif ≥ 5 poin persentase di atas rata-rata.")
                    g = cat[cat["Rekomendasi"] == "🔴 Perbaiki dulu"]
                    if g.empty:
                        st.info("Belum ada kategori yang memenuhi kriteria ini.")
                    else:
                        draw(_grp_chart(g, "pct_negatif", SENT_COLORS["negative"], ov_neg))
                        _gw = g.sort_values("pct_negatif", ascending=False).iloc[0]
                        _gv = g.sort_values("n_ulasan", ascending=False).iloc[0]
                        st.caption(f"Rata-rata keseluruhan mencapai {idn(ov_neg, 1)}% negatif.")

                bot_l, bot_r = st.columns([1, 1.35])
                with bot_l, chart_card("reviews-worst", "Kategori dengan ulasan negatif tertinggi"):
                    rated = cat[cat["n_ulasan"] >= 30]
                    if not rated.empty:
                        worst = rated.nlargest(10, "pct_negatif")
                        bars = alt.Chart(worst).mark_bar(color=SENT_COLORS["negative"], size=12).encode(
                            x=alt.X("pct_negatif:Q", title="% ulasan negatif"),
                            y=alt.Y("Kategori:N", sort=worst["Kategori"].tolist(), title=None, axis=alt.Axis(labelLimit=140, labelOverlap=False)),
                            tooltip=["Kategori", alt.Tooltip("pct_negatif:Q", title="Negatif (%)", format=".1f"), alt.Tooltip("n_ulasan:Q", title="Ulasan")])
                        rule = alt.Chart(pd.DataFrame({"x": [ov_neg]})).mark_rule(color="#596273", strokeDash=[4, 4]).encode(x="x:Q")
                        draw((bars + rule).properties(height=285))
                        st.caption(f"Rata-rata keseluruhan mencapai {idn(ov_neg, 1)}% negatif.")
                        _w0 = worst.iloc[0]
                        _big = worst.sort_values("n_ulasan").iloc[-1]
                    else:
                        st.caption("Belum ada kategori dengan sedikitnya 30 ulasan.")
                with bot_r, chart_card("reviews-categories", "Rekomendasi per kategori"):
                    opts = ["Semua"] + sorted(cat["Rekomendasi"].unique())
                    pick_r = st.selectbox("Filter rekomendasi", opts, format_func=recommendation_label)
                    tb = cat if pick_r == "Semua" else cat[cat["Rekomendasi"] == pick_r]
                    cols_all = ["Kategori", "volume", "n_ulasan", "pct_positif", "pct_negatif", "Rekomendasi"]
                    if cc is not None:
                        cols_all.insert(1, "cluster")
                    result = (tb[cols_all].rename(columns={**names, "volume": "Jumlah Order", "cluster": "Cluster"})
                              .sort_values("Jumlah Order", ascending=False).round(1))
                    st.dataframe(
                        result.style.format({"Rekomendasi": recommendation_label}),
                        hide_index=True, width="stretch", height=285,
                        column_order=["Kategori", "Rekomendasi", "Jumlah Ulasan", "% Positif", "% Negatif", "Jumlah Order"]
                        + (["Cluster"] if cc is not None else []),
                        column_config={
                            "Kategori": st.column_config.TextColumn(width=145),
                            "Rekomendasi": st.column_config.TextColumn(width=155),
                            "Jumlah Ulasan": "Ulasan",
                            "Cluster": st.column_config.NumberColumn("Kelompok", format="%.0f"),
                            "Jumlah Order": st.column_config.NumberColumn(
                                "Pesanan" if cc is not None else "Volume (ulasan)", format="%.0f"
                            ),
                            "% Positif": st.column_config.NumberColumn("Positif", format="%.1f%%"),
                            "% Negatif": st.column_config.NumberColumn("Negatif", format="%.1f%%"),
                        },
                    )

        # ---------------- Coba prediksi
        with t4:
            p_l, p_r = st.columns([1.15, 1])
            with p_l, chart_card("reviews-input", "Uji satu ulasan", "Ubah contoh di bawah untuk menilai sentimen teks lain."):
                txt = st.text_area("Tulis ulasan (bahasa Inggris)", "the product did not arrive and nobody answered", height=140)
                run_pred = st.button("Prediksi", type="primary")
            with p_r, chart_card("reviews-output", "Hasil prediksi"):
                if run_pred:
                    try:
                        m = load_sentiment_model()
                    except DataContractError as exc:
                        m = None
                        model_error = str(exc)
                    else:
                        model_error = None
                    if m is None:
                        st.error(model_error or "Model sentimen tidak tersedia.")
                        st.caption("Simpan model asli di folder data, lalu coba lagi. Analisis ulasan tersimpan tetap tersedia.")
                    elif not clean_light(txt):
                        st.warning("Teks kosong setelah dibersihkan. Coba kalimat yang lebih lengkap.")
                    else:
                        p = m.predict_proba([clean_light(txt)])[0]
                        cls = list(m.classes_)
                        best = cls[int(np.argmax(p))]
                        st.markdown(f"**{LABEL_ID.get(best, best)}** · tingkat keyakinan {idn(p.max() * 100, 0)}%")
                        probabilities = pd.Series({LABEL_ID[c]: float(v) for c, v in zip(cls, p)})
                        data = probabilities.rename_axis("sentimen").reset_index(name="probabilitas")
                        draw(alt.Chart(data).mark_bar(size=16).encode(
                            y=alt.Y("sentimen:N", sort=dom, title=None),
                            x=alt.X("probabilitas:Q", title=None, scale=alt.Scale(domain=[0, 1]),
                                    axis=alt.Axis(format=".0%")),
                            color=tones,
                            tooltip=[alt.Tooltip("sentimen:N", title="Sentimen"),
                                     alt.Tooltip("probabilitas:Q", title="Peluang", format=".1%")],
                        ).properties(height=145))
                else:
                    st.write("Pilih **Prediksi** untuk melihat sentimen dan peluang setiap kelas.")
                    st.caption("Fitur ini memerlukan berkas model sentimen di folder data. Teks percobaan tidak ditambahkan ke data ulasan.")

render_sentimen()

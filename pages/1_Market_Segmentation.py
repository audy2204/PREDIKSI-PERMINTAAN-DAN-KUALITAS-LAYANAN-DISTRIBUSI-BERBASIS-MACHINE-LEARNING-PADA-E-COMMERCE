## Halaman Pola & Segmentasi Pasar.

import altair as alt
import streamlit as st
from common import setup, idn
from components.ui import chart_card, render_page_heading, render_section_heading, style_chart
from core.data_loading import load_dataset
from core.features.segmentation import (
    CLUSTER_REQUIRED_COLUMNS,
    RULE_REQUIRED_COLUMNS,
    category_label,
    filter_association_rules,
    missing_columns,
    parse_itemset,
    prepare_association_rules,
    prepare_category_clusters,
    profile_clusters,
)
ctx = setup("Market Segmentation")

render_page_heading(
    "Segmentasi pasar",
    "Pasangan produk dalam satu keranjang dan profil kategori berdasarkan hasil K-Means.",
)

BLUE = "#2457A7"
CLUSTER_COLORS = [BLUE, "#16796E", "#A97022", "#596273", "#765482"]


def draw(chart):
    st.altair_chart(style_chart(chart), width="stretch", theme=None)


def category_tips(*fields):
    """Keep source field names in the data, with Indonesian labels and units on hover."""
    labels = {
        "product_category_name_english": ("Kategori", None),
        "Kategori": ("Kategori", None),
        "avg_price": ("Harga rata-rata (R$)", ",.2f"),
        "avg_freight_value": ("Ongkir rata-rata (R$)", ",.2f"),
        "n_orders": ("Pesanan", ",.0f"),
        "total_qty": ("Unit terjual", ",.0f"),
        "late_rate": ("Terlambat", ".1%"),
        "avg_review_score": ("Skor ulasan", ".2f"),
        "cluster": ("Kelompok", None),
    }
    return [alt.Tooltip(field, title=labels[field][0], format=labels[field][1] or alt.Undefined)
            for field in fields]


def load_dm_csv(filename):
    dataset = {"association_rules.csv": "association_rules", "category_clusters.csv": "category_clusters"}.get(filename)
    if dataset is None:
        return None
    try:
        return load_dataset(dataset)
    except Exception as e:
        st.error(f"Gagal membaca {filename}: {e}")
        return None

with st.container(key="market-segmentation-page"):
    tab_rule, tab_cluster = st.tabs(["Pola pembelian", "Segmentasi kategori"])

    # ==========================================
    # 1. Association Rules
    # ==========================================
    with tab_rule:
        rules = load_dm_csv("association_rules.csv")
        if rules is None:
            st.error("Periksa berkas `data/association_rules.csv`, lalu muat ulang halaman.")
        else:
            missing = missing_columns(rules, RULE_REQUIRED_COLUMNS)
            if missing:
                st.error("Kolom wajib tidak ditemukan di association_rules.csv: " + ", ".join(sorted(missing)))
            else:
                rules = prepare_association_rules(rules)

                m1, m2, m3 = st.columns(3)
                m1.metric("Seluruh aturan", f"{len(rules):,}".replace(",", "."))
                m2.metric("Aturan dengan lift > 1", f"{int((rules['lift'] > 1).sum()):,}".replace(",", "."))
                m3.metric("Lift tertinggi", f"{rules['lift'].max():.2f}".replace(".", ","))

                heading, guide = st.columns(2, vertical_alignment="center")
                with heading:
                    render_section_heading("Batas pencarian")
                with guide, st.container(horizontal=True, horizontal_alignment="right"), st.popover(
                    "Istilah", icon=":material/help_outline:"
                ):
                    st.markdown(
                        "**A dan B** adalah produk atau kelompok produk dalam keranjang yang sama. "
                        "A menjadi acuan untuk menghitung seberapa sering B ikut dibeli.\n\n"
                        "**Support** adalah persentase semua keranjang yang memuat A dan B. "
                        "Nilai 0,05% berarti 50 dari 100.000 keranjang.\n\n"
                        "**Confidence** adalah persentase keranjang berisi A yang juga memuat B. "
                        "Nilai 40% berarti 4 dari 10 keranjang berisi A juga memuat B.\n\n"
                        "**Lift** membandingkan peluang pembelian B ketika ada A dengan peluang pembelian B secara umum. "
                        "Di atas 1 berarti lebih sering, tepat 1 berarti sama sering, dan di bawah 1 berarti lebih jarang. "
                        "Hubungan ini tidak membuktikan sebab akibat."
                    )

                f1, f2, f3, f4 = st.columns([1, 1.2, 1, .9])
                with f1:
                    min_support_pct = st.number_input(
                        "Min. support (%)", min_value=0.0, max_value=100.0,
                        value=0.0, step=0.01, help="Persentase seluruh keranjang yang memuat kedua produk."
                    )
                with f2:
                    min_conf_pct = st.slider("Min. confidence (%)", 0, 100, 0, 5, help="Persentase keranjang berisi produk awal yang juga memuat pasangannya.")
                with f3:
                    min_lift = st.number_input("Min. lift", min_value=0.0, value=1.0, step=0.5, help="Nilai di atas 1 menunjukkan kedua produk lebih sering muncul bersama daripada yang diperkirakan jika pembelian saling bebas.")
                with f4:
                    show_n = st.selectbox("Baris tabel", [10, 20, 50, 100, "Semua"], index=0)

                filtered = filter_association_rules(rules, min_support_pct, min_conf_pct, min_lift)
                shown = filtered if show_n == "Semua" else filtered.head(int(show_n))

                display_rules = shown[[
                    "Jika membeli", "Maka juga membeli", "Support (%)", "Confidence (%)", "lift"
                ]].rename(columns={"lift": "Lift (Keeratan)"})
                display_rules = display_rules.round({"Support (%)": 3, "Confidence (%)": 2, "Lift (Keeratan)": 2})

                if not filtered.empty:
                    # Baris 1: Daftar aturan pembelian dan Top 10 pasangan produk
                    with st.container(key="association-rules-row"):
                        top_left, top_right = st.columns([1.6, 1])

                        with top_left:
                            with chart_card("market-rules", "Pasangan produk", f"{idn(len(shown))} dari {idn(len(filtered))} aturan yang memenuhi batas"):
                                st.dataframe(
                                    display_rules, width="stretch", hide_index=True, height=315, row_height=28,
                                    column_config={
                                        "Jika membeli": st.column_config.TextColumn("Produk awal", width=178),
                                        "Maka juga membeli": st.column_config.TextColumn("Dibeli bersama", width=178),
                                        "Support (%)": st.column_config.NumberColumn("Support", width=76, format="%.3f%%"),
                                        "Confidence (%)": st.column_config.NumberColumn("Confidence", width=96, format="%.2f%%"),
                                        "Lift (Keeratan)": st.column_config.NumberColumn("Lift", width=64, format="%.2f"),
                                    },
                                )

                        with top_right:
                            with chart_card("market-pairs", "Lift tertinggi", "Hingga 10 pasangan, produk awal di baris pertama"):

                                top10 = filtered.head(10).copy()
                                top10["Pasangan Produk"] = (
                                    top10["Jika membeli"] + " ➔ " + top10["Maka juga membeli"]
                                )

                                rule_tips = [
                                    alt.Tooltip("Jika membeli:N", title="Produk awal"),
                                    alt.Tooltip("Maka juga membeli:N", title="Dibeli bersama"),
                                    alt.Tooltip("Support (%):Q", format=".3f"),
                                    alt.Tooltip("Confidence (%):Q", format=".2f"),
                                    alt.Tooltip("lift:Q", title="Lift", format=".2f"),
                                ]
                                pairs = alt.Chart(top10).encode(
                                    x=alt.X("lift:Q", axis=None, scale=alt.Scale(zero=True, nice=False)),
                                    y=alt.Y("Pasangan Produk:N", sort=top10["Pasangan Produk"].tolist(), title=None, axis=alt.Axis(
                                        labelExpr="split(datum.label, ' ➔ ')", labelLimit=150,
                                        labelLineHeight=12, labelBaseline="middle", labelOffset=-5,
                                        labelOverlap=False, grid=False,
                                    )),
                                    tooltip=rule_tips,
                                )
                                bars = pairs.mark_bar(color=BLUE, size=10)
                                values = pairs.mark_text(align="left", dx=5, color="#272B32").transform_calculate(
                                    label="replace(format(datum.lift, '.2f'), '.', ',')"
                                ).encode(
                                    text=alt.Text("label:N")
                                )
                                draw((bars + values).properties(height=max(72, 31 * len(top10)), padding={"right": 48}))

                                from collections import Counter
                                _cnt = Counter(
                                    it
                                    for _, r_ in top10.iterrows()
                                    for it in parse_itemset(r_["antecedents"])
                                    + parse_itemset(r_["consequents"])
                                )

                    # Baris 2: Peta sebaran dan insight utama
                    with st.container(key="association-insights-row"):
                        chart_col1, chart_col2 = st.columns([1.25, 1])

                        with chart_col1:
                            with chart_card("market-scatter", "Confidence dan lift", "Hingga 30 aturan dengan lift tertinggi. Warna lebih gelap menandakan support lebih besar."):

                                scatter_chart = alt.Chart(filtered.head(30)).mark_circle(
                                    size=72, opacity=0.85, stroke="white", strokeWidth=0.6
                                ).encode(
                                    x=alt.X(
                                        "Confidence (%):Q",
                                        title="Confidence (%)"
                                    ),
                                    y=alt.Y(
                                        "lift:Q",
                                        title="Lift"
                                    ),
                                    color=alt.Color(
                                        "Support (%):Q",
                                        scale=alt.Scale(range=["#86ADC6", "#153F79"]),
                                        legend=alt.Legend(orient="top", gradientLength=105),
                                        title="Support (%)"
                                    ),
                                    tooltip=rule_tips,
                                ).properties(
                                    background="#FFFFFF",
                                    height=265,
                                    autosize=alt.AutoSizeParams(
                                        type="fit",
                                        contains="padding",
                                        resize=True
                                    )
                                )

                                draw(scatter_chart)

                                sc = filtered.head(30)
                                _quad = sc[
                                    (sc["lift"] >= sc["lift"].median())
                                    & (sc["Confidence (%)"] >= sc["Confidence (%)"].median())
                                ]

                                st.caption("Titik di kanan atas menunjukkan pasangan dengan confidence dan lift tinggi.")

                        with chart_col2:
                            with chart_card("market-actions", "Pasangan dengan lift tertinggi"):
                                best = filtered.iloc[0]
                                st.markdown(f"**{best['Jika membeli']}** dan **{best['Maka juga membeli']}**")
                                st.write(
                                    f"Dari keranjang yang berisi {best['Jika membeli']}, "
                                    f"{idn(best['Confidence (%)'], 1)}% juga berisi {best['Maka juga membeli']}. "
                                    f"Peluang ini {idn(best['lift'], 2)} kali peluang pembelian produk kedua secara umum."
                                )
                                if best["support"] < 0.005:
                                    st.caption(
                                        "Pasangan ini muncul di kurang dari 0,5% keranjang. "
                                        "Lakukan uji A/B pada sebagian pembeli sebelum memperluas promosi."
                                    )
                                with st.expander("Pilihan promosi untuk diuji"):
                                    st.markdown(
                                        f"1. Tawarkan gratis ongkir untuk paket {best['Jika membeli']} dan {best['Maka juga membeli']}.\n"
                                        f"2. Tampilkan {best['Maka juga membeli']} saat pembeli memasukkan {best['Jika membeli']} ke keranjang.\n"
                                        f"3. Berikan voucher diskon 10% untuk {best['Maka juga membeli']} kepada pembeli {best['Jika membeli']}."
                                    )
                else:
                    st.dataframe(display_rules, width="stretch", hide_index=True, column_config={
                        "Jika membeli": "Produk awal", "Maka juga membeli": "Dibeli bersama",
                        "Lift (Keeratan)": "Lift",
                    })
                    st.info("Tidak ada pasangan yang cocok. Turunkan batas support, confidence, atau lift untuk melihat lebih banyak aturan.")

    # ==========================================
    # 2. Clustering K-Means
    # ==========================================
    with tab_cluster:
        clusters = load_dm_csv("category_clusters.csv")
        if clusters is None:
            st.error("Periksa berkas `data/category_clusters.csv`, lalu muat ulang halaman.")
        else:
            missing = missing_columns(clusters, CLUSTER_REQUIRED_COLUMNS)
            if missing:
                st.error("Kolom wajib tidak ditemukan di category_clusters.csv: " + ", ".join(sorted(missing)))
            else:
                clusters = prepare_category_clusters(clusters)
                profile = profile_clusters(clusters)

                k1, k2, k_info = st.columns([1, 1, 2.2], vertical_alignment="center")
                k1.metric("Kategori produk", f"{clusters['product_category_name_english'].nunique():,}".replace(",", "."))
                k2.metric("Kelompok", f"{clusters['cluster'].nunique():,}".replace(",", "."))
                k_info.caption("K-Means mengelompokkan kategori berdasarkan harga, jumlah pesanan, ongkir, keterlambatan, dan kepuasan pembeli. Nomor kelompok hanya penanda.")

                pd_show = profile.rename(columns={
                    "jumlah_kategori": "Jumlah Kategori",
                    "rata_rata_order": "Rata-rata Order",
                    "rata_rata_qty": "Rata-rata Unit Terjual",
                    "rata_rata_harga": "Harga Rata-rata (R$)",
                    "rata_rata_ongkir": "Ongkir Rata-rata (R$)",
                    "rata_rata_nilai_item": "Nilai Transaksi (R$)",
                    "rata_rata_selisih_pengiriman": "Delay Kirim (Hari)",
                    "tingkat_telat": "Late Rate (%)",
                    "rata_rata_review": "Skor Review (1-5)",
                    "rata_rata_jangkauan_state": "Jangkauan Wilayah"
                }).copy()

                pd_show["Late Rate (%)"] = (pd_show["Late Rate (%)"] * 100).round(2)
                pd_show = pd_show.round({
                    "Rata-rata Order": 1, "Rata-rata Unit Terjual": 1, "Harga Rata-rata (R$)": 2,
                    "Ongkir Rata-rata (R$)": 2, "Nilai Transaksi (R$)": 2, "Delay Kirim (Hari)": 2,
                    "Skor Review (1-5)": 2, "Jangkauan Wilayah": 1,
                })
                with chart_card("market-profile", "Profil kelompok", "Rata-rata per kategori produk. Selisih hari negatif berarti pesanan tiba lebih cepat dari estimasi."):
                    st.dataframe(pd_show, width="stretch", column_config={
                        "_index": st.column_config.NumberColumn("Kelompok", pinned=True),
                        "Jumlah Kategori": "Kategori", "Rata-rata Order": "Pesanan",
                        "Rata-rata Unit Terjual": "Unit terjual", "Harga Rata-rata (R$)": "Harga (R$)",
                        "Ongkir Rata-rata (R$)": "Ongkir (R$)", "Nilai Transaksi (R$)": "Transaksi (R$)",
                        "Delay Kirim (Hari)": "Selisih (hari)", "Late Rate (%)": "Terlambat (%)",
                        "Skor Review (1-5)": "Skor (1–5)", "Jangkauan Wilayah": "Wilayah",
                    })

                cluster_color = alt.Color("cluster:N", title="Kelompok", scale=alt.Scale(range=CLUSTER_COLORS),
                                          legend=alt.Legend(orient="top"))
                cluster_tips = category_tips("product_category_name_english", "cluster", "avg_price", "n_orders",
                                              "late_rate", "avg_review_score")
                col_chart1, col_chart2 = st.columns(2)
                with col_chart1, chart_card("market-price-volume", "Harga dan jumlah pesanan"):
                    chart_scatter = alt.Chart(clusters).mark_circle(size=68, opacity=.85, stroke="white", strokeWidth=.6).encode(
                        x=alt.X("avg_price:Q", title="Harga rata-rata (R$)"),
                        y=alt.Y("n_orders:Q", title="Pesanan"),
                        color=cluster_color,
                        tooltip=cluster_tips
                    ).properties(background="#FFFFFF", height=220)
                    draw(chart_scatter)
                    _c_pr, _c_vo = profile["rata_rata_harga"].idxmax(), profile["rata_rata_order"].idxmax()
                    _r_po = clusters["avg_price"].corr(clusters["n_orders"])

                with col_chart2, chart_card("market-late-score", "Keterlambatan dan skor ulasan"):
                    chart_satisfaction = alt.Chart(clusters).mark_circle(size=68, opacity=.85, stroke="white", strokeWidth=.6).encode(
                        x=alt.X("late_rate:Q", title="Pesanan terlambat", axis=alt.Axis(format=".0%")),
                        y=alt.Y("avg_review_score:Q", title="Skor ulasan rata-rata", scale=alt.Scale(domain=[3, 5])),
                        color=cluster_color,
                        tooltip=cluster_tips
                    ).properties(background="#FFFFFF", height=220)
                    draw(chart_satisfaction)
                    _r_lr = clusters["late_rate"].corr(clusters["avg_review_score"])
                    _wr = clusters.loc[clusters["avg_review_score"].idxmin()]

                render_section_heading("Rincian kelompok")

                sel_col, sel_desc = st.columns([1, 2.2], vertical_alignment="bottom")
                with sel_col:
                    selected_cluster = st.selectbox(
                        "Kelompok kategori",
                        sorted(clusters["cluster"].unique().tolist()),
                        format_func=str
                    )

                selected_rows = clusters[clusters["cluster"] == selected_cluster].copy()
                selected_profile = profile.loc[selected_cluster]

                # Rata-rata keseluruhan sebagai pembanding
                overall_price = clusters["avg_price"].mean()
                overall_orders = clusters["n_orders"].mean()
                overall_late = clusters["late_rate"].mean()
                overall_review = clusters["avg_review_score"].mean()
                p = selected_profile

                with sel_desc:
                    st.caption(
                        f"**{int(p['jumlah_kategori'])} kategori** · {idn(p['rata_rata_order'], 0)} pesanan per kategori · "
                        f"Harga rata-rata R$ {idn(p['rata_rata_harga'], 2)}"
                    )

                # Render the existing four comparisons with their reference values.
                comparisons = [
                    ("Harga", p["rata_rata_harga"], overall_price, "R$ ", "", 2),
                    ("Pesanan", p["rata_rata_order"], overall_orders, "", "", 1),
                    ("Terlambat", p["tingkat_telat"] * 100, overall_late * 100, "", "%", 2),
                    ("Skor ulasan", p["rata_rata_review"], overall_review, "", "", 2),
                ]
                detail_left, detail_right = st.columns([1, 1.45])
                with detail_left, chart_card("market-traits", "Perbandingan rata-rata"):
                    rows = ["| Ukuran | Kelompok | Semua |", "|:--|--:|--:|"]
                    above = []
                    for label, value, reference, prefix, suffix, digits in comparisons:
                        if value > reference:
                            above.append(label.lower())
                        rows.append(
                            f"| {label} | {prefix}{idn(value, digits)}{suffix} "
                            f"| {prefix}{idn(reference, digits)}{suffix} |"
                        )
                    st.markdown("\n".join(rows))
                    if above:
                        st.caption("Ukuran di atas rata-rata mencakup " + ", ".join(above) + ".")
                    else:
                        st.caption("Semua ukuran setara dengan atau di bawah rata-rata seluruh kategori.")
                    with st.expander("Saran untuk kelompok ini"):
                        if p["rata_rata_order"] > overall_orders and p["tingkat_telat"] > overall_late:
                            st.markdown(
                                "Pesanan dan keterlambatan sama-sama tinggi. Ajak penjual utama menyimpan stok "
                                "di gudang konsinyasi dekat kota tujuan. Sesuaikan estimasi pengiriman dengan waktu tempuh aktual."
                            )
                        elif p["rata_rata_order"] > overall_orders and p["rata_rata_harga"] <= overall_price:
                            st.markdown(
                                "Kategori ini banyak dipesan dengan harga relatif rendah. Tampilkan di beranda "
                                "dan tawarkan produk pelengkap untuk meningkatkan nilai keranjang."
                            )
                        elif p["rata_rata_harga"] > overall_price:
                            st.markdown(
                                "Untuk barang berharga tinggi, tawarkan asuransi pengiriman, kemasan pelindung gratis, "
                                "dan pilihan cicilan 0%."
                            )
                        else:
                            st.markdown(
                                "Tinjau kinerja penjual. Uji promosi musiman atau diskon untuk mengurangi stok yang lambat terjual."
                            )

                with detail_right, chart_card("market-products", f"Kategori dalam kelompok {selected_cluster}"):
                    st.dataframe(
                        selected_rows[[
                            "product_category_name_english", "n_orders", "total_qty", "avg_price",
                            "avg_freight_value", "late_rate", "avg_review_score", "n_states_served"
                        ]].rename(columns={
                            "product_category_name_english": "Kategori Produk",
                            "n_orders": "Jumlah Order",
                            "total_qty": "Unit Terjual",
                            "avg_price": "Harga Rata-rata (R$)",
                            "avg_freight_value": "Ongkir (R$)",
                            "late_rate": "Late Rate",
                            "avg_review_score": "Skor Review",
                            "n_states_served": "Jangkauan State"
                        }).sort_values("Jumlah Order", ascending=False).style.format({"Kategori Produk": category_label}),
                        width="stretch", hide_index=True, height=232,
                        column_config={
                            "Kategori Produk": st.column_config.TextColumn("Kategori", pinned=True, width=148),
                            "Jumlah Order": "Pesanan", "Unit Terjual": "Unit",
                            "Harga Rata-rata (R$)": st.column_config.NumberColumn("Harga (R$)", format="%.2f"),
                            "Ongkir (R$)": st.column_config.NumberColumn("Ongkir (R$)", format="%.2f"),
                            "Late Rate": st.column_config.NumberColumn("Terlambat", format="percent"),
                            "Skor Review": st.column_config.NumberColumn("Skor ulasan", format="%.2f"),
                            "Jangkauan State": "Wilayah",
                        }
                    )

                with st.expander(f"Penjualan, ulasan, dan ongkir per kategori · Kelompok {selected_cluster}"):
                    vis_col1, vis_col2 = st.columns(2)
                    with vis_col1, chart_card("market-quantity", "Kategori terlaris menurut unit terjual"):
                        top_qty_df = selected_rows.sort_values("total_qty", ascending=False).head(15).copy()
                        top_qty_df["Kategori"] = top_qty_df["product_category_name_english"].apply(category_label)

                        chart_top_qty = alt.Chart(top_qty_df).mark_bar(color=BLUE, size=11).encode(
                            x=alt.X("total_qty:Q", title="Unit terjual"),
                            y=alt.Y("Kategori:N", sort=top_qty_df["Kategori"].tolist(), title=None),
                            tooltip=category_tips("Kategori", "total_qty", "n_orders", "avg_price")
                        ).properties(background="#FFFFFF", height=max(195, len(top_qty_df) * 20))
                        draw(chart_top_qty)
                        _tq = selected_rows["total_qty"].sum()
                        _t0 = top_qty_df.iloc[0]

                    with vis_col2, chart_card("market-score", "Kategori dengan skor ulasan terendah"):
                        review_df = selected_rows.sort_values("avg_review_score", ascending=True).head(15).copy()
                        review_df["Kategori"] = review_df["product_category_name_english"].apply(category_label)

                        chart_review = alt.Chart(review_df).mark_bar(color=BLUE, size=11).encode(
                            x=alt.X("avg_review_score:Q", title="Skor ulasan (1–5)", scale=alt.Scale(domain=[0, 5]), axis=alt.Axis(values=[0, 1, 2, 3, 4, 5])),
                            y=alt.Y("Kategori:N", sort=review_df["Kategori"].tolist(), title=None),
                            tooltip=category_tips("Kategori", "avg_review_score", "late_rate", "n_orders")
                        ).properties(background="#FFFFFF", height=max(195, len(review_df) * 20))
                        draw(chart_review)
                        _lo_r = selected_rows.loc[selected_rows["avg_review_score"].idxmin()]
                        _hi_r = selected_rows.loc[selected_rows["avg_review_score"].idxmax()]

                    with chart_card("market-freight", "Harga dan ongkir per kategori"):
                        price_df = selected_rows.copy()
                        price_df["Kategori"] = price_df["product_category_name_english"].apply(category_label)

                        chart_price = alt.Chart(price_df).mark_bar().encode(
                            x=alt.X("Kategori:N", sort="-y", title=None, axis=alt.Axis(labelAngle=-45, labelLimit=95, labelOverlap=True)),
                            y=alt.Y("avg_price:Q", title="Harga rata-rata (R$)"),
                            color=alt.Color("avg_freight_value:Q", scale=alt.Scale(range=["#A1BFDA", "#153F79"]), title="Ongkir (R$)", legend=alt.Legend(orient="top")),
                            tooltip=category_tips("Kategori", "avg_price", "avg_freight_value", "n_orders")
                        ).properties(background="#FFFFFF", height=245)
                        draw(chart_price)
                        _pr = price_df[price_df["avg_price"] > 0].assign(rasio=lambda d: d["avg_freight_value"] / d["avg_price"] * 100)

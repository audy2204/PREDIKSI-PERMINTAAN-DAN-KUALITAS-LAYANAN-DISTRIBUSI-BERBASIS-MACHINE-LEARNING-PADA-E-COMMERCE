"""Asisten analisis dengan percakapan lokal atau konteks transaksi Gemini."""

import os
import time

import numpy as np
import pandas as pd
import streamlit as st

from common import setup, BUCKETS, STATES, load_clean, ym_name
from core.data_contracts import DataContractError
from core.data_views import build_data_views
from components.ui import render_page_heading

ctx = setup("Chatbot")
d, f_state, f_per = ctx.filtered_data_views.aggregates, ctx.f_state, ctx.f_per

CHAT_CSS = """
<style>
.st-key-chatbot-conversation {
  border-top: 1px solid var(--olist-border);
  gap: 0 !important;
}
.st-key-chatbot-conversation [data-testid="stChatMessage"] {
  padding: 16px 0;
  background: transparent;
  border: 0;
  border-bottom: 1px solid var(--olist-border);
  border-radius: 0;
  box-shadow: none;
}
.st-key-chatbot-conversation [data-testid^="stChatMessageAvatar"] { display: none; }
.st-key-chatbot-conversation [data-testid="stChatMessageContent"] {
  min-width: 0;
  overflow-wrap: anywhere;
}
.st-key-chatbot-conversation [data-testid="stChatMessageContent"] > [data-testid="stVerticalBlock"] {
  display: grid;
  grid-template-columns: 7rem minmax(0, 72ch);
  align-items: baseline;
  gap: 8px 20px;
}
.st-key-chatbot-conversation .speaker {
  color: var(--olist-text-muted);
  font-size: .875rem;
  font-weight: 600;
}
.st-key-chatbot-conversation .speaker.assistant { color: var(--olist-primary); }
.st-key-chatbot-conversation .question-guide {
  padding: 20px 0;
  display: grid;
  grid-template-columns: 7rem minmax(0, 72ch);
  align-items: baseline;
  gap: 8px 20px;
  font-size: .875rem;
}
.question-guide dl { margin: 0; display: grid; grid-template-columns: auto 1fr; gap: 12px 24px; }
.question-guide dt { font-weight: 600; }
.question-guide dd { margin: 0; color: var(--olist-text-muted); }
.st-key-chatbot-settings pre { overflow-x: auto; max-height: 20rem; }
.stApp:has(.st-key-chatbot-conversation) [data-testid="stChatInput"] > div {
  border: 1px solid var(--olist-text-muted);
  border-radius: 6px;
  box-shadow: none;
}
.stApp:has(.st-key-chatbot-conversation) [data-testid="stChatInput"]:focus-within > div {
  outline: 2px solid var(--olist-primary);
  outline-offset: 2px;
}
.stApp:has(.st-key-chatbot-conversation) [data-testid="stChatInputSubmitButton"]:enabled {
  background: var(--olist-primary);
  color: white;
  border-radius: 4px;
}
@media (max-width: 850px) {
  .st-key-chatbot-settings [data-testid="stHorizontalBlock"] { flex-direction: column; }
  .st-key-chatbot-settings [data-testid="stHorizontalBlock"] > div { width: 100% !important; flex: auto !important; }
  .st-key-chatbot-conversation [data-testid="stChatMessageContent"] > [data-testid="stVerticalBlock"],
  .st-key-chatbot-conversation .question-guide { grid-template-columns: minmax(0, 1fr); }
  .question-guide dl { grid-template-columns: minmax(0, 1fr); gap: 4px; }
  .question-guide dd { margin-bottom: 8px; }
}
</style>
"""
st.markdown(CHAT_CSS, unsafe_allow_html=True)

GEMINI_MODEL = "gemini-3.8-flash"  # ganti kalau di Google AI Studio kamu memakai varian lain
GEMINI_FALLBACKS = ["gemini-3.7-flash"]  # dipakai kalau model utama sibuk / tidak tersedia
RETRYABLE = (429, 500, 503, 504)  # error sementara -> dicoba ulang otomatis
# Kode error Gemini -> (nama singkat, artinya, saran)
ERR_INFO = {
    400: ("Permintaan tidak valid / API key salah", "Permintaan ditolak, atau API key tidak valid.",
          "Cek isi GEMINI_API_KEY di secrets.toml (tanpa spasi atau karakter berlebih)."),
    401: ("Tidak terautentikasi", "API key tidak dikenali oleh Google.",
          "Buat key baru di Google AI Studio lalu ganti di secrets.toml."),
    403: ("Akses ditolak", "Key tidak punya izin untuk model ini, API belum aktif, atau akun/wilayah dibatasi.",
          "Cek key dan project di Google AI Studio, atau coba model lain."),
    404: ("Model tidak ditemukan", "Nama model salah, sudah dipensiunkan, atau belum tersedia untuk akunmu.",
          "Cek daftar model di AI Studio, lalu ubah GEMINI_MODEL / GEMINI_FALLBACKS."),
    429: ("Kuota / batas request terlampaui", "Terlalu banyak request per menit, atau kuota harian/gratis habis.",
          "Tunggu sekitar 1 menit lalu coba lagi, atau cek kuota dan billing di AI Studio."),
    500: ("Error internal server Google", "Masalah di sisi Google, bukan di aplikasimu.",
          "Coba lagi beberapa saat kemudian."),
    503: ("Server sibuk", "Model sedang kelebihan permintaan (biasanya hanya sementara).",
          "Tunggu beberapa menit lalu coba lagi. Aplikasi sudah mencoba ulang dan beralih ke model cadangan."),
    504: ("Server timeout", "Gemini terlalu lama merespons.", "Coba lagi, atau persingkat pertanyaan."),
}

def gemini_key():
    # Urutan: .streamlit/secrets.toml -> environment variable GEMINI_API_KEY
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return os.environ.get("GEMINI_API_KEY")

def explain_error(e):
    # Ubah exception jadi (kode, nama singkat, artinya, saran, detail teknis)
    code = getattr(e, "code", None)
    raw = str(e).replace("`", "'")[:200]
    if code not in ERR_INFO and "UNAVAILABLE" in raw:
        code = 503
    if code in ERR_INFO:
        label, arti, saran = ERR_INFO[code]
    elif any(k in raw for k in ("Name or service not known", "getaddrinfo", "Connection", "Network")) \
            or type(e).__name__ in ("ConnectError", "ConnectTimeout"):
        label, arti, saran = ("Tidak bisa terhubung ke server Gemini", "Koneksi internet putus atau diblokir.",
                              "Cek koneksi internet / VPN / proxy lalu coba lagi.")
    elif "Timeout" in type(e).__name__ or "timed out" in raw:
        label, arti, saran = ERR_INFO[504]
    else:
        label, arti, saran = ("Error tidak dikenal", "Penyebabnya belum bisa dipastikan.",
                              "Lihat detail teknis; kirim ke pengembang kalau berulang.")
    return code, label, arti, saran, raw

def build_context(dm_, start, end, states):
    do_ = build_data_views(dm_, source="real").orders
    do_["delay_bucket"] = pd.cut(do_["delivery_delay_days"], bins=[-np.inf, -7, 0, 3, 7, np.inf], labels=BUCKETS)
    f = lambda x, n=2: "-" if pd.isna(x) else f"{x:.{n}f}"
    ot = do_.groupby("is_late")["avg_review_score"].mean()
    per_state = do_.groupby("customer_state").agg(
        order=("order_id", "count"), late_pct=("is_late", lambda s: s.mean() * 100),
        skor=("avg_review_score", "mean"), hari_kirim=("delivery_time_days", "mean")).round(2)
    per_month = do_.groupby("order_purchase_yearmonth").agg(
        order=("order_id", "count"), late_pct=("is_late", lambda s: s.mean() * 100)).round(2)
    per_cat = dm_.groupby("product_category_name_english")["order_id"].nunique().nlargest(10)
    per_bucket = do_.groupby("delay_bucket", observed=True)["avg_review_score"].mean().round(2)
    return "\n".join([
        "Kamu asisten dashboard operasional e-commerce Olist (Brasil). Jawab singkat, jelas, dalam bahasa Indonesia, "
        "HANYA berdasarkan data di bawah. Jika data tidak ada, katakan tidak tahu; jangan mengarang angka.",
        f"Periode: {start} s/d {end}. State: {', '.join(states)}.",
        f"Order terkirim: {len(do_)}. Revenue: R$ {f(dm_['total_item_value'].sum())}. "
        f"Order terlambat: {f(do_['is_late'].mean() * 100)}%. Rata-rata skor review: {f(do_['avg_review_score'].mean())}/5. "
        f"Rata-rata waktu kirim: {f(do_['delivery_time_days'].mean(), 1)} hari. "
        f"Rata-rata selisih vs estimasi: {f(do_['delivery_delay_days'].mean(), 1)} hari (negatif = lebih cepat).",
        f"Skor review rata-rata: tepat waktu {f(ot.get(0.0, np.nan))}, terlambat {f(ot.get(1.0, np.nan))}.",
        "Per state pelanggan:\n" + per_state.to_string(),
        "Per bulan pembelian:\n" + per_month.to_string(),
        "10 kategori dengan order terbanyak:\n" + per_cat.to_string(),
        "Metode pembayaran (jumlah order):\n" + do_["payment_type_main"].value_counts().to_string(),
        "Skor review rata-rata menurut keterlambatan:\n" + per_bucket.to_string(),
        "Hasil NLP sentimen ulasan (dari notebook, seluruh periode): positif 52,0%, netral 14,3%, negatif 33,7%. "
        "Order tepat waktu: 58,9% positif, 25,8% negatif. Order terlambat: 74,9% negatif. "
        "Model terbaik: Linear SVM, macro-F1 0,963.",
    ])

if "msgs" not in st.session_state:
    st.session_state.msgs = [("assistant", "Halo! Tanya soal demand, keterlambatan, atau sentimen.")]

# Siapkan konteks data asli + klien Gemini
api_key = gemini_key()
try:
    raw_chat = load_clean()
    raw_chat_error = None
except DataContractError as exc:
    raw_chat, raw_chat_error = None, str(exc)
use_gemini = False
if not api_key:
    local_reason = ("GEMINI_API_KEY belum diisi (.streamlit/secrets.toml atau environment variable). "
                    "Memakai jawaban cadangan berbasis aturan.")
elif raw_chat_error:
    local_reason = f"Data transaksi untuk Gemini tidak tersedia: {raw_chat_error} Memakai jawaban cadangan berbasis aturan."
else:
    try:
        from google import genai
        from google.genai import types
        use_gemini = True
    except ImportError:
        local_reason = ("Paket google-genai belum terpasang (pip install -U google-genai). "
                        "Memakai jawaban cadangan berbasis aturan.")

if use_gemini:
    c_states = f_state if f_state else STATES
    render_page_heading(
        "Asisten analisis",
        f"Gemini · {ym_name(f_per[0])} – {ym_name(f_per[1])} · {len(c_states)} negara bagian",
    )
    dm_chat = raw_chat[raw_chat["customer_state"].isin(c_states)
                       & raw_chat["order_purchase_yearmonth"].between(*f_per)]
    if dm_chat.empty:
        st.warning("Tidak ada transaksi untuk periode dan wilayah ini. Periksa cakupan data sebelum bertanya.")
        st.stop()
    ctx_key = (tuple(c_states), f_per)
    if st.session_state.get("ctx_key") != ctx_key:
        st.session_state.ctx_key = ctx_key
        st.session_state.ctx_text = build_context(dm_chat, f_per[0], f_per[1], c_states)
    with st.container(key="chatbot-settings"):
        st.caption(
            f"Setiap pertanyaan dikirim ke Gemini ({GEMINI_MODEL}) bersama percakapan terakhir dan ringkasan data. "
            "Angka sentimen mencakup seluruh periode."
        )
        context_panel, debug_panel = st.columns(2, gap="small")
        with context_panel.expander("Data yang dikirim ke Gemini"):
            st.caption("Konteks transaksi berasal dari data_cleann.csv. Riwayat yang dikirim mencakup hingga sepuluh pesan terakhir.")
            st.code(st.session_state.ctx_text, language=None, wrap_lines=True)
        with debug_panel.expander("Status permintaan terakhir"):
            dbg_ = st.session_state.get("dbg")
            if not dbg_:
                st.write("Status akan muncul setelah pertanyaan pertama dikirim.")
            else:
                status = "Berhasil" if dbg_["ok"] else "Gagal"
                st.markdown(f"**{status}** · {dbg_['detik']} detik · {dbg_['model'] or 'Tidak ada jawaban'}")
                st.code("\n".join(dbg_["lines"]), language=None, wrap_lines=True)
            st.markdown("**Panduan kode kesalahan**")
            st.markdown("\n".join(f"- **{k} · {v[0]}**  \n  {v[1]} {v[2]}" for k, v in ERR_INFO.items()))
else:
    render_page_heading(
        "Asisten analisis",
        "Mode lokal · Jawaban mengikuti kata kunci. Permintaan memakai data simulasi, sedangkan angka ulasan sudah ditetapkan.",
    )
    with st.expander("Mengapa Gemini tidak aktif?"):
        st.warning(local_reason)
        st.caption("Dalam mode lokal, pertanyaan tetap di aplikasi. Gemini memerlukan kunci pribadi dan akses internet.")

with st.container(key="chatbot-conversation"):
    for role, text in st.session_state.msgs:
        with st.chat_message(role):
            speaker = "Anda" if role == "user" else "Asisten"
            st.markdown(f'<div class="speaker {role}">{speaker}</div>', unsafe_allow_html=True)
            st.write(text)

    # Contoh hanya tampil sebelum pertanyaan pertama. Riwayat yang dikirim tetap sama.
    if len(st.session_state.msgs) == 1:
        examples = (
            ("Penjualan", "Kategori apa yang paling sering dipesan?"),
            ("Pengiriman", "Bulan mana yang paling banyak mengalami keterlambatan?"),
            ("Ulasan", "Bagaimana perbedaan skor pesanan tepat waktu dan terlambat?"),
        ) if use_gemini else (
            ("Permintaan", "Wilayah mana yang memiliki demand tertinggi?"),
            ("Pengiriman", "Berapa persen ulasan negatif untuk pesanan yang telat?"),
            ("Ulasan", "Bagaimana pembagian sentimen pelanggan?"),
        )
        rows = "".join(f"<dt>{topic}</dt><dd>{sample}</dd>" for topic, sample in examples)
        st.markdown(
            '<section class="question-guide"><span class="speaker">Contoh</span>'
            f'<dl>{rows}</dl></section>',
            unsafe_allow_html=True,
        )

# Di tingkat halaman, Streamlit menjaga kolom pesan tetap terlihat saat riwayat panjang.
q = st.chat_input("Tulis pertanyaan")
if q:
    if use_gemini:
        # Riwayat percakapan (tanpa sapaan awal, maksimal 10 pesan terakhir) + pertanyaan baru
        hist = [(r, t) for r, t in st.session_state.msgs[1:]][-10:]
        while hist and hist[0][0] != "user":
            hist = hist[1:]
        contents = [types.Content(role="user" if r == "user" else "model", parts=[types.Part(text=t)])
                    for r, t in hist + [("user", q)]]
        # Server Gemini kadang sibuk (503/429): coba ulang, lalu pindah ke model cadangan
        ans, used, tried, dbg_lines, t0 = None, None, [], [], time.time()
        with st.spinner("Menunggu jawaban Gemini…"):
            # Klien harus disimpan di variabel; kalau dirantai langsung, ia ikut ter-garbage-collect
            # dan tertutup sebelum request terkirim ("client has been closed")
            client = genai.Client(api_key=api_key)
            for mdl in [GEMINI_MODEL] + GEMINI_FALLBACKS:
                for attempt in range(3):
                    try:
                        resp = client.models.generate_content(
                            model=mdl, contents=contents,
                            config=types.GenerateContentConfig(system_instruction=st.session_state.ctx_text,
                                                               temperature=0.3))
                        if not resp.text:
                            try:
                                alasan = str(resp.candidates[0].finish_reason)
                            except Exception:
                                alasan = "tidak diketahui"
                            dbg_lines.append(f"{mdl} #{attempt + 1}: respons kosong (finish_reason: {alasan})")
                            ans = ("Gemini tidak mengembalikan teks (finish_reason: " + alasan + "). Kemungkinan "
                                   "diblokir filter keamanan atau melewati batas token. Coba perjelas pertanyaannya.")
                            break
                        ans = resp.text
                        u = getattr(resp, "usage_metadata", None)
                        tok = f" · token masuk {u.prompt_token_count}, keluar {u.candidates_token_count}" if u else ""
                        dbg_lines.append(f"{mdl} #{attempt + 1}: berhasil{tok}")
                        if tried and mdl != GEMINI_MODEL:
                            ans += (f"\n\n_(dijawab oleh {mdl} karena {GEMINI_MODEL} gagal: "
                                    f"{tried[0][2].lower()})_")
                        elif tried:
                            ans += f"\n\n_(sempat gagal {len(tried)}× — {tried[0][2].lower()} — lalu berhasil dicoba ulang)_"
                        break
                    except Exception as e:
                        code, label, arti, saran, raw = explain_error(e)
                        tried.append((mdl, code, label, arti, saran, raw))
                        dbg_lines.append(f"{mdl} #{attempt + 1}: {code or type(e).__name__} {label}")
                        if code in RETRYABLE:
                            if attempt < 2:
                                time.sleep(2 * (attempt + 1))  # tunggu 2 dtk, lalu 4 dtk, lalu coba lagi
                            continue
                        break  # error lain (model tidak ada, key salah): lanjut ke model berikutnya
                if ans is not None:
                    used = mdl
                    break
        if ans is None:
            grup = {}
            for mdl, code, label, arti, saran, raw in tried:
                n = grup.get(mdl, [0])[0] + 1
                grup[mdl] = [n, code, label, arti, saran, raw]
            ans = "**Gagal memanggil Gemini.** Rincian per model:\n\n" + "\n\n".join(
                f"- `{mdl}` — **{v[1] or 'Error'}: {v[2]}** (dicoba {v[0]}×)\n"
                f"  - Artinya: {v[3]}\n  - Saran: {v[4]}\n  - Detail teknis: `{v[5]}`"
                for mdl, v in grup.items())
        st.session_state.dbg = {"ok": used is not None, "model": used, "detik": round(time.time() - t0, 1),
                                "lines": dbg_lines}
    else:
        top = d.groupby("state")["n_orders"].sum().idxmax()
        ans = ("Wilayah dengan demand tertinggi saat ini: " + top) if "demand" in q.lower() else \
              "Pesanan terlambat 74,9% berujung review negatif." if "telat" in q.lower() or "late" in q.lower() else \
              "Sentimen: 52% positif, 14,3% netral, 33,7% negatif."
    st.session_state.msgs += [("user", q), ("assistant", ans)]
    st.rerun()

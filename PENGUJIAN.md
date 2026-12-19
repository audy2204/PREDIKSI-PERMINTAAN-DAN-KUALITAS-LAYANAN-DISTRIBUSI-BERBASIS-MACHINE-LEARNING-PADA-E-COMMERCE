# Olist Analytics versi 2 · Pemeriksaan sebelum dan sesudah

Pengujian dilakukan pada 7 Desember 2026 di Windows dengan Python 3.12 dan Streamlit 1.68.0. Versi pembanding berasal dari ProyekPSD.zip. Kedua versi memakai data dan lingkungan Python yang sama, tanpa kunci Gemini.

## Hasil utama

| Pemeriksaan | Hasil |
|---|---|
| Integritas sumber | Enam CSV, seluruh modul Python di `core/`, empat berkas tes bawaan dan `requirements.txt` identik dengan isi ZIP. |
| Tes bawaan | 26 dari 26 lulus pada kedua versi. Cakupan meliputi filter, metrik, segmentasi dan proyeksi. |
| Perbandingan aplikasi | Tujuh tampilan awal dan 15 kondisi interaksi cocok pada nilai yang diperiksa. Tidak ada pengecualian aplikasi yang tidak tertangani. |
| Tampilan Chrome | Sebanyak 18 tampilan diperiksa pada lebar 320, 390, 820, 1.024 dan 1.440 piksel, total 90 kombinasi. Tidak ditemukan halaman yang melebar keluar layar pada tampilan yang diperiksa. Tabel dan baris tab yang panjang bisa digeser di dalam panelnya. |
| Tinggi dashboard awal | Pada 1.440 × 900, area isi berubah dari 3.111 menjadi 1.027 piksel, sekitar 67% lebih pendek. Pengukuran baru memakai tab Penjualan dengan ringkasan tertutup. Panel lain tetap tersedia lewat tab. |

Pengukuran tinggi menunjukkan berkurangnya jarak gulir di tampilan awal. Waktu pemuatan tidak diukur. Streamlit tetap menyiapkan isi tab agar pilihan filter bertahan.

## Angka pembanding

Pada Januari 2017 hingga Agustus 2018 dengan sepuluh negara bagian bawaan, kedua versi menampilkan hasil yang sama.

| Metrik | Nilai |
|---|---:|
| Pesanan terkirim | 86.619 |
| Pendapatan kotor | R$ 13,37 juta |
| Pesanan terlambat | 7,10% |
| Skor ulasan | 4,16 dari 5 |
| Waktu kirim rata-rata | 11,3 hari |

## Cakupan per halaman

Perbandingan memakai Streamlit AppTest. Pada tampilan awal, pemeriksaan mencakup nilai kartu, data untuk 50 grafik, enam tabel Streamlit, dua peta dan isi sepuluh temuan beserta sarannya. Bentuk grafik, warna, dan posisi boleh berubah.

| Halaman | Interaksi tambahan yang dibandingkan |
|---|---|
| Ikhtisar penjualan | Pencarian Shipping, menu diciutkan, filter grafik order tahun 2017 |
| Segmentasi pasar | 20 aturan, pilihan cluster, confidence 100%, kombinasi tanpa hasil |
| Ulasan pelanggan | Contoh lain, filter rekomendasi, pesan saat model tidak tersedia |
| Prediksi permintaan | Kategori health_beauty |
| Pengiriman dan logistik | November 2017 dan pilihan sepuluh rute |
| Asisten analisis | Pertanyaan demand dan telat dalam mode cadangan |
| Ringkasan temuan | Judul, bukti, dan saran diperiksa saat halaman dibuka |

Pemeriksaan khusus prediksi dan logistik mencakup 33 kondisi yang sebagian beririsan dengan 22 kondisi di atas. Pemeriksaan ini meliputi sepuluh pilihan kategori termasuk bawaan, seluruh 20 bulan di kedua peta, serta variasi jumlah rute. Setelah menyamakan nama kolom dan label satuan, data grafik dan tabel cocok. Perbandingan peta mencakup koordinat, nilai dan angka pada keterangan. Warna tampilan boleh berbeda.

Pada segmentasi, petunjuk batas pencarian dan pesan tanpa hasil ditata ulang. Nilai metrik dibandingkan terpisah dari teks label. Di ikhtisar dan logistik, angka pesanan tampil tanpa akhiran “unit” karena label sudah menjelaskan apa yang dihitung. Lonceng tanpa daftar notifikasi dan nama Admin statis dihilangkan.

Di browser, pemeriksaan juga mencakup pencarian dengan nama lama dan baru, tombol asisten, perpindahan halaman, menu ikon, laci navigasi ponsel, pergantian tab, pembukaan ringkasan, dan pemilihan periode. Pada halaman logistik, bulan terpilih tetap sama setelah berpindah tab lalu kembali.

## Batas pemeriksaan

Prediksi teks baru memerlukan model sentimen yang tidak tersedia di arsip. Analisis ulasan tersimpan tetap bisa dipakai. Pengujian Gemini memakai simulasi respons berhasil dan gagal. Layanan langsung dengan kunci pengguna belum diuji. Prediksi permintaan tetap memakai simulasi bawaan. Peta dasar memerlukan akses ke penyedia peta. Lapisan titik dan rute diperiksa terpisah. Pengujian layar menggunakan simulasi ukuran jendela Chrome. Beberapa label grafik panjang dapat disingkat otomatis. Pemeriksaan otomatis tampilan tidak menjangkau semua komponen dinamis Streamlit sehingga hasilnya dilengkapi pemeriksaan di browser. Hasil berlaku pada skenario yang dicoba.

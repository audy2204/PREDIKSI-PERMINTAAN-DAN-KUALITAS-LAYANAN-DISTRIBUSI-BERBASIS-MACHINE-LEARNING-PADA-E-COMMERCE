# Panduan tampilan Olist Analytics

## Cara membaca laporan

Mulai dengan judul dan cakupan data. Kelompokkan angka utama dalam satu baris dengan pemisah tipis. Tempatkan angka pembanding dekat nilai terkait dan tulis periode serta satuannya. Di ikhtisar, perubahan bulanan dan selisih terhadap estimasi memiliki arti berbeda. Gunakan poin persentase untuk selisih dua persentase.

## Tata letak dan tipografi

- Sejajarkan tepi judul, baris angka, tab dan grafik. Gunakan garis untuk memisahkan bagian. Ruang antar kolom utama pada desktop umumnya 28 piksel.
- Gunakan IBM Plex Sans lokal. Angka berlebar tetap memudahkan perbandingan. Gunakan ketebalan huruf untuk membedakan nilai, judul dan keterangan.
- Latar putih, menu abu muda `#F7F8F9`, teks `#181C23`, garis `#DCE1E6`. Biru `#2457A7` menandai pilihan aktif dan seri utama. Hijau kebiruan `#16796E` membedakan seri kedua.
- Kaitkan warna status dengan arti bisnis. Kenaikan keterlambatan merugikan. Sertakan tanda, angka atau label supaya makna tetap terbaca tanpa warna.
- Letakkan filter di dekat grafik yang berubah. Pertahankan label lengkap pada detail ketika ruang sumbu terbatas. Buka penjelasan panjang sesuai kebutuhan.

## Saat mengubah halaman

Gunakan komponen bersama dan tema Streamlit. Periksa menu penuh, menu ikon, laci ponsel, fokus keyboard, isi kosong, kesalahan dan nilai panjang. Biarkan kolom bertumpuk pada layar sempit. Tabel dan tab panjang boleh bergeser di dalam area masing-masing. Pastikan halaman tetap selebar layar. Setelah memperbarui Streamlit, periksa kembali aturan CSS yang bergantung pada struktur komponennya.

Font IBM Plex Sans Latin variabel berasal dari Fontsource. Lisensi SIL Open Font License disertakan di `static/OFL.txt`.

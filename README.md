# Peramalan Bisnis dengan XGBoost (versi sederhana)

Web untuk meramal indeks bulanan dengan metode XGBoost. Semua perhitungan berjalan di browser, jadi tidak perlu instal Python atau Node.js dan tidak perlu internet.

## Isi folder

| File | Fungsi |
|---|---|
| `index.html` | Kerangka halaman |
| `style.css` | Tampilan (mode terang dan gelap, tombol tema di pojok kanan atas) |
| `app.js` | Logika: baca file, algoritma XGBoost, metrik, grafik |
| `vendor/chart.umd.js` | Library grafik Chart.js 4.4.1 |
| `vendor/xlsx.full.min.js` | Library pembaca Excel SheetJS 0.18.5 |

## Cara menjalankan di VS Code

**Cara 1 (disarankan): Live Server**
1. Ekstrak file zip, lalu di VS Code pilih File > Open Folder dan buka folder `proyek`.
2. Pasang ekstensi **Live Server** (VS Code akan menawarkannya otomatis).
3. Klik kanan `index.html`, pilih **Open with Live Server**.

**Cara 2: tanpa ekstensi**
Klik dua kali `index.html` di File Explorer agar terbuka di browser.

**Cara 3: lewat terminal VS Code** (jika Python terpasang)
```
python -m http.server 8000
```
Lalu buka http://localhost:8000

## Cara memakai
1. Unggah file Excel atau CSV, atau tempel nilai di kotak teks (satu nilai per baris).
2. Pilih sheet dan baris atau kolom data. Untuk file `XGBoost_Simpel_IndeksTotal_2027.xlsx`, pilihan otomatisnya adalah sheet Tabel 1 dan baris INDEKS TOTAL.
3. Ubah parameter di panel kanan atas. Hasil dihitung ulang otomatis.
4. Baca metrik, grafik, dan tabel ramalan.
5. Klik **Unduh ramalan (CSV)** di atas tabel ramalan untuk menyimpan hasilnya. Pilih format "Excel Indonesia" agar kolom terpisah rapi saat dibuka di Excel berbahasa Indonesia.

## Cara kerja algoritma (di `app.js`)
- Target: kenaikan atau penurunan indeks dari bulan lalu.
- Fitur: nomor bulan dan indeks bulan lalu (Lag-1).
- Tebakan awal: rata-rata target.
- Tiap ronde: hitung gradien (tebakan dikurangi kenyataan), cari pemisahan data dengan gain terbesar (fungsi `build`), lalu koreksi tebakan sebesar bobot daun dikali learning rate.
- Peramalan berantai: indeks bulan depan = indeks bulan ini + prediksi kenaikan, dan hasilnya dipakai untuk bulan berikutnya.

Dengan pengaturan default (eta 0,3, lambda 1, gamma 0, min child weight 3, 10 ronde, kedalaman 1), hasilnya sama dengan file Excel: MAPE data latih 3,40% dan ramalan Jan 2027 sekitar 221,21.

## Catatan
- Ini implementasi XGBoost yang ditulis sendiri dalam JavaScript, bukan library `xgboost` resmi. Fiturnya lebih sederhana (tanpa subsample, early stopping, dan sebagainya).
- Jika "Data uji" diisi 0, metrik dihitung pada data latih dan cenderung terlalu optimis. Isi 6 atau 12 untuk penilaian yang lebih jujur.
- Angka Okt 2026 di file contoh adalah angka prakiraan, tetapi tetap dipakai sebagai data.

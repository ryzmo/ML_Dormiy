# Pembagian Tugas Penyusunan PPT Presentasi (5 Orang)

Dokumen ini membagi konten dari [`present.md`](file:///c:/Users/farha/OneDrive/Documents/A-PPTI23/CAWU4/ML/ASSIGNMENT/smart_inventory_system/present.md) menjadi **10 slide terstruktur (2 slide per anggota)** lengkap dengan sumber notebook, cell, dan grafik yang perlu dimasukkan ke slide.

---

## Ringkasan Pembagian Slide

| Anggota | Nama | Fokus Pembahasan | Sumber di `present.md` | Target Slide |
| :--- | :--- | :--- | :---: | :---: |
| **Orang 1** | *[Isi Nama]* | Profil Dataset & Keseimbangan 21 Kategori | Bagian 1 & 2.A | Slide 1 – 2 |
| **Orang 2** | *[Isi Nama]* | Pola Teks, Outlier, Korelasi & Diskretisasi | Bagian 2.B – 2.D | Slide 3 – 4 |
| **Orang 3** | *[Isi Nama]* | Data Cleaning, Feature Engineering & Transformasi | Bagian 3 (Poin 1–4) | Slide 5 – 6 |
| **Orang 4** | *[Isi Nama]* | Audit Gambar & Batas Token CLIP (Stage 2) | Bagian 5 (Poin 1–3) | Slide 7 – 8 |
| **Orang 5** | *[Isi Nama]* | Bukti Penggabungan `21 → 17` & *Talking Points* Client | Bagian 5 (Poin 4–5) & Bagian 4 | Slide 9 – 10 |

---

## 👤 Orang 1 — Profil Dataset & Keseimbangan Kelas
- **Sumber di `present.md`:** **Bagian 1** & **Bagian 2.A**
- **Slide 1 — Cover & Alur Besar Data:**
  - Jelaskan perjalanan skala data dari sumber yang sama (**`46.229` baris `train.csv`**):
    - Jalur Teks (SBERT): `46.228` baris bersih → **`2.100` item** katalog operasional (`100` × `21` kategori).
    - Jalur Gambar (CLIP + SVM 512): **`42.000` produk bergambar valid** → **`3.400`** data seimbang *fine-tuning* CLIP & **`16.442`** data bersih training SVM 512-dim (`17` kategori).
  - Cantumkan pesan utama ke client bahwa data tidak dimasukkan mentah ke AI, melainkan dibersihkan dan dianalisis polanya terlebih dahulu.
- **Slide 2 — Keseimbangan 21 Kategori (Anti-Bias):**
  - Tampilkan bahwa tiap kategori memiliki sekitar **`2.200` sampel (`4,76% – 4,81%`)** sehingga model adil dan tidak berat sebelah di semua jenis barang.
- **Visual untuk Slide:**
  - Tabel frekuensi kategori dari [`01_eda_and_preprocessing.ipynb`](file:///c:/Users/farha/OneDrive/Documents/A-PPTI23/CAWU4/ML/ASSIGNMENT/smart_inventory_system/notebooks/01_eda_and_preprocessing.ipynb) (**Cell 6–7**).
  - Grafik [`02_inventory_category_distribution.png`](file:///c:/Users/farha/OneDrive/Documents/A-PPTI23/CAWU4/ML/ASSIGNMENT/smart_inventory_system/plots/02_inventory_category_distribution.png).

---

## 👤 Orang 2 — Temuan EDA Teks, Outlier & Diskretisasi
- **Sumber di `present.md`:** **Bagian 2.B**, **2.C**, & **2.D**
- **Slide 3 — Distribusi & Outlier Panjang Teks:**
  - Tampilkan tabel perbandingan panjang judul (`mean 8,46` kata, max `89`) vs deskripsi (`median 48` kata, max **`1.953` kata** / **`20.082` huruf**, *skewness* `6,90`, *kurtosis* `117,55`).
  - Jelaskan dampaknya: batas `256` token + menaruh kategori dan nama barang di awal teks agar tidak terpotong oleh *outlier*.
- **Slide 4 — Alasan Teknis Memilih AI Semantik (SBERT):**
  - Tunjukkan korelasi panjang judul vs deskripsi sangat lemah (**`0,0565`**) sehingga keduanya wajib digabung.
  - Soroti perbedaan panjang antar-kategori (`Cell Phones & Accessories` judul terpanjang `14,14` kata vs `Electronics` deskripsi terpanjang `118,73` kata).
  - Tampilkan hasil diskretisasi: **`39,47%` (`18.246` produk)** berdeskripsi pendek (`Low`, `< 37` kata) → bukti pencarian kata kunci biasa sering meleset.
- **Visual untuk Slide:**
  - Histogram & Boxplot dari `01_eda_and_preprocessing.ipynb` (**Cell 10–11**).
  - Barplot rata-rata kata judul per 21 kategori (**Cell 14–15**).

---

## 👤 Orang 3 — Data Cleaning, Feature Engineering & Transformasi Data
- **Sumber di `present.md`:** **Bagian 3 (Poin 1–4)**
- **Slide 5 — Data Cleaning & Feature Engineering:**
  - Penanganan *Missing Values*: eliminasi **`1` baris `title` kosong** (`46.228` baris bersih) dan imputasi **`1.042` deskripsi kosong (`~2,25%`)** agar tetap bisa dicari lewat judulnya.
  - Pembersihan noise Regex: menghapus tag HTML (`<...>`), URL (`http`/`www`), entitas HTML (`&amp;`, `&lt;`, `&gt;`), dan spasi ganda.
  - Penambahan fitur numerik (`title_char_len`, `title_word_count`, `desc_char_len`, `desc_word_count`) dan pembentukan `combined_text` / `doc`.
- **Slide 6 — Encoding, Scaling, Diskretisasi & Katalog Gudang:**
  - Ringkas transformasi: **Label Encoding** (`0–20`), **Min-Max Scaling `[0, 1]`**, **Z-Score (`μ=0, σ=1`)**, dan **Diskretisasi (`Low/Medium/High`)**.
  - Konstruksi katalog operasional [`inventory_catalog.csv`](file:///c:/Users/farha/OneDrive/Documents/A-PPTI23/CAWU4/ML/ASSIGNMENT/smart_inventory_system/data/processed/inventory_catalog.csv) (`2.100` item seimbang + stok, kondisi, lokasi rak) dan [`combination_rules.csv`](file:///c:/Users/farha/OneDrive/Documents/A-PPTI23/CAWU4/ML/ASSIGNMENT/smart_inventory_system/data/processed/combination_rules.csv) (`13` aturan paket kegiatan).
- **Visual untuk Slide:**
  - Cuplikan tabel hasil cleaning & scaling dari `01_eda_and_preprocessing.ipynb` (**Cell 18–26**).
  - Grafik alokasi rak gudang [`03_warehouse_location_allocation.png`](file:///c:/Users/farha/OneDrive/Documents/A-PPTI23/CAWU4/ML/ASSIGNMENT/smart_inventory_system/plots/03_warehouse_location_allocation.png).

---

## 👤 Orang 4 — Audit Gambar & Penyesuaian Token CLIP (Stage 2)
- **Sumber di `present.md`:** **Bagian 5 (Poin 1–3)**
- **Slide 7 — Audit Ketersediaan, Kualitas Foto & Skala Penuh CLIP (`42.000 → 16.442`):**
  - Audit sampel lokal (`01b`): **`1.852` (`88,19%`)** punya `.jpg` valid vs **`248` (`11,81%`)** *missing*; **`0` corrupt**, **`97,25% RGB`** vs **`2,75%` grayscale `L`**, resolusi seragam **`100 × 100` piksel** (`5,24 KB`).
  - Skala penuh CLIP+SVM (`feat/preprocessing-svm`): dari `46.229` baris → **`42.000` foto valid (`90,85%`)** → dibersihkan dari duplikat *"No Image Available"* & outlier menjadi **`16.442` data bersih** (`80/10/10`: `13.153` train / `1.644` val / `1.645` test) untuk SVM 512-dim, dan **`3.400` data seimbang** untuk *fine-tuning* CLIP.
- **Slide 8 — Penyesuaian Panjang Teks: CLIP (`77` Token) vs SBERT (`256` Token):**
  - Tunjukkan bukti: **`99,96%`** judul (`title`, rata-rata `8,45` kata) muat penuh di batas `77` token CLIP, sedangkan **`50,85%`** teks gabungan (`combined_words`) akan terpotong.
  - Jelaskan kenapa jalur teks memakai `title + description` (SBERT) sementara jalur multimodal memakai `title` ringkas (CLIP).
- **Visual untuk Slide:**
  - Stacked barplot ketersediaan foto per kategori dari [`01b_image_eda_and_cleaning.ipynb`](file:///c:/Users/farha/OneDrive/Documents/A-PPTI23/CAWU4/ML/ASSIGNMENT/smart_inventory_system/notebooks/01b_image_eda_and_cleaning.ipynb) (**Cell 5**), grafik 2×2 EDA teknis gambar (**Cell 8**), dan grafik *funnel* skala data (**Cell 21**).

---

## 👤 Orang 5 — Pembuktian Penggabungan `21 → 17` Kategori & Penutup Client
- **Sumber di `present.md`:** **Bagian 5 (Poin 4–5)** & **Bagian 4 (*Talking Points*)**
- **Slide 9 — Pembuktian Empiris: Kenapa `21` Kategori Harus Jadi `17`:**
  - Tunjukkan **Bukti Visual** (grid foto berdampingan untuk `Baby vs Baby Products`, `All Beauty vs Beauty vs Health & Personal Care`, `All Electronics vs Electronics`).
  - Tunjukkan **Bukti Kemiripan Leksikal & Heatmap $21 \times 21$**: pasangan dengan kemiripan tertinggi adalah **`All Beauty ↔ Beauty` (`0,4793`, #1)** dan **`All Electronics ↔ Electronics` (`0,3927`, #2)**, diikuti `Baby ↔ Baby Products` (`0,3056`) dan `Beauty ↔ Health & Personal Care` (`0,2975`).
- **Slide 10 — Bukti Error, Dampak Penggabungan & *Talking Points* Penutup:**
  - Tunjukkan **Bukti *Confusion Pairs***: 7 peringkat teratas salah tebak pada uji 5-Fold CV `21` kategori seluruhnya berasal dari kelas kembar (total **`111` kesalahan**).
  - Tunjukkan dampak penggabungan `21 → 17` (`clean_category`): akurasi CV langsung naik **`+5,13%`** (`57,83% → 62,96%`) dan tersimpan ke [`multimodal_catalog_clean.csv`](file:///c:/Users/farha/OneDrive/Documents/A-PPTI23/CAWU4/ML/ASSIGNMENT/smart_inventory_system/data/processed/multimodal_catalog_clean.csv) (`1.852 × 17`).
  - Tutup presentasi dengan **5 *Talking Points* Utama** dari Bagian 4 `present.md`.
- **Visual untuk Slide:**
  - Grid foto berdampingan (**`01b` Cell 12**), Heatmap $21 \times 21$ (**`01b` Cell 13**), dan Barplot distribusi 17 kategori bersih (**`01b` Cell 17**).

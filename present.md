# Materi Presentasi Client: Exploratory Data Analysis (EDA) & Data Preprocessing (Teks + Multimodal)

Dokumen ini merangkum temuan paling menarik dari proses **EDA** dan **Data Preprocessing** untuk kedua jalur model:
- **Stage 1 (Jalur Teks — SBERT + SVM):** [`notebooks/01_eda_and_preprocessing.ipynb`](file:///c:/Users/farha/OneDrive/Documents/A-PPTI23/CAWU4/ML/ASSIGNMENT/smart_inventory_system/notebooks/01_eda_and_preprocessing.ipynb)
- **Stage 2 (Jalur Gambar & Multimodal — CLIP + SVM):** [`notebooks/01b_image_eda_and_cleaning.ipynb`](file:///c:/Users/farha/OneDrive/Documents/A-PPTI23/CAWU4/ML/ASSIGNMENT/smart_inventory_system/notebooks/01b_image_eda_and_cleaning.ipynb)
- **Catatan Keputusan Lengkap:** [`present_integrasi_multimodal.md`](file:///c:/Users/farha/OneDrive/Documents/A-PPTI23/CAWU4/ML/ASSIGNMENT/smart_inventory_system/present_integrasi_multimodal.md)

---

## 1. Gambaran Besar Data (Executive Summary)

- **Dataset Awal:** `46.229` data produk ritel dengan `4` kolom utama (`ImgId`, `title`, `description`, `categories`) yang mencakup **`21` kategori produk** *(Lokasi: **Bagian 2 — Load Dataset Mentah**, Cell 3–4)*.
- **Output Jalur Teks (SBERT):** Setelah pembersihan teks & rekayasa fitur, dihasilkan [`data/retail_products_preprocessed.csv`](file:///c:/Users/farha/OneDrive/Documents/A-PPTI23/CAWU4/ML/ASSIGNMENT/smart_inventory_system/data/retail_products_preprocessed.csv) berdimensi **`46.228 baris × 21 kolom`** *(Bagian 3, Cell 27–28)*, lalu disampling seimbang menjadi **`2.100` barang inventaris** (`100` barang × `21` kategori) di [`data/processed/inventory_catalog.csv`](file:///c:/Users/farha/OneDrive/Documents/A-PPTI23/CAWU4/ML/ASSIGNMENT/smart_inventory_system/data/processed/inventory_catalog.csv).
- **Output Jalur Gambar/Multimodal (CLIP + SVM 512 — `feat/preprocessing-svm`):** Dari `46.229` data mentah, disaring yang memiliki foto `.jpg` valid menjadi **`42.000` produk bergambar (`90,85%`)** di `17` kategori bersih; **`3.400`** data seimbang (`200` × `17` kat) dipakai untuk *fine-tuning* CLIP Projection Head, dan **`16.442`** data bersih (setelah buang duplikat *"No Image Available"* & outlier alignment) dipakai melatih SVM Visual 512-dim (`80/10/10`: `13.153` train / `1.644` val / `1.645` test).

> **Pesan Utama ke Client:**  
> *"Kami tidak langsung memasukkan data mentah ke AI. Kami membedah pola teks, membersihkan noise HTML, dan menemukan hampir 40% deskripsi produk terlalu singkat untuk pencarian kata kunci biasa—itulah alasan utama mengapa pendekatan semantik (SBERT) dibutuhkan."*

---

## 2. Temuan Menarik dari EDA (Untuk Dibahas ke Client)

### A. Distribusi Kategori Sangat Seimbang (Anti-Bias)
*📍 Lokasi di Notebook: **Bagian A.1.1 — Univariat Non-Grafis: Tabulasi Frekuensi (`categories`)** (Cell 6–7)*

- Setiap kategori dari 21 kelas memiliki sekitar **`2.200` sampel** (**`4,76% – 4,81%`** per kategori).
- **Nilai bagi Client:** Model AI tidak akan berat sebelah hanya pintar mengenali kategori populer, melainkan memiliki keakuratan yang merata di seluruh 21 kategori barang (elektronik, perkakas, perlengkapan kantor, olahraga, hingga kebutuhan harian).

### B. Ketimpangan Panjang Teks & Outlier Ekstrem (*Right-Skewed*)
*📍 Lokasi di Notebook: **Bagian A.1.2 — Central Tendency, Spread, Skewness & Kurtosis** (Cell 8–9) & **Bagian A.2 — Univariat Grafis: Histogram & Boxplot** (Cell 10–11)*

Dari analisis statistik univariat pada teks mentah ditemukan perbedaan mencolok antara judul dan deskripsi:

| Fitur Teks | Rata-rata (Mean) | Median | Maksimum | Skewness | Kurtosis |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Judul (`title_words`)** | 8,46 kata | 7 kata | 89 kata | 3,10 | 20,11 |
| **Deskripsi (`desc_words`)** | 73,87 kata | 48 kata | **1.953 kata** | 4,86 | 45,05 |
| **Karakter Deskripsi (`desc_len`)** | 474,06 huruf | 303 huruf | **20.082 huruf** | 6,90 | 117,55 |

- **Insight Bisnis untuk Client:**
  - Mayoritas deskripsi produk sebenarnya cukup ringkas (median **48 kata**), tetapi ada *outlier* ekstrem hingga **1.953 kata** (20.082 karakter).
  - Temuan ini menjadi dasar teknis kami membatasi panjang input model AI (**256 token**) sekaligus menempatkan **kategori + nama barang di bagian depan** agar informasi paling penting tidak terpotong oleh deskripsi yang terlalu panjang.

### C. Hampir 40% Produk Punya Deskripsi Pendek (Bukti Pentingnya AI Semantik)
*📍 Lokasi di Notebook: **Bagian B.5 — Diskretisasi Fitur Kontinu** (Cell 25–26)*

Setelah dilakukan **diskretisasi** panjang deskripsi berdasarkan rata-rata kata bersih (**`73,73 kata`**):
- **Medium** ($0{,}5\times \text{AVG} \le X \le 2\times \text{AVG}$): **`22.409` produk (`48,47%`)**
- **Low / Pendek** ($X < 0{,}5\times \text{AVG}$): **`18.246` produk (`39,47%`)**
- **High / Sangat Panjang** ($X > 2\times \text{AVG}$): **`5.573` produk (`12,06%`)**

- **Nilai bagi Client:** Hampir **4 dari 10 barang** memiliki deskripsi singkat (`Low`). Pada pencarian kata kunci biasa, barang berdeskripsi pendek paling sering gagal ditemukan saat pengguna mengetik fungsi atau sinonim barang. Dengan **Sentence-BERT**, sistem tetap menangkap makna meski deskripsi singkat.

### D. Karakteristik Unik Tiap Kategori & Korelasi Judul vs Deskripsi
*📍 Lokasi di Notebook: **Bagian A.3 — Multivariat Non-Grafis** (Cell 12–13) & **Bagian A.4 — Multivariat Grafis** (Cell 14–15)*

- **Korelasi Lemah Judul vs Deskripsi:** Korelasi Pearson antara jumlah kata judul dan jumlah kata deskripsi hanya **`0,0565`** (sangat rendah). Artinya, barang dengan judul pendek bisa punya deskripsi panjang, dan sebaliknya—sehingga **judul dan deskripsi wajib digabung** agar sinyal informasi tidak hilang.
- **Perbedaan Antar-Kategori (Multivariat):**
  - **`Cell Phones & Accessories`** punya judul terpanjang rata-rata (**`14,14 kata`**) karena penuh kode kompatibilitas/tipe perangkat.
  - **`Electronics`** punya deskripsi terpanjang (**`118,73 kata`**), disusul **`Toys & Games`** (**`101,60 kata`**).
  - **`Baby`** (**`6,66 kata`**), **`Sports & Outdoors`** (**`6,90 kata`**), dan **`Grocery & Gourmet Food`** (**`6,97 kata`**) berjudul sangat pendek, sementara **`Appliances`** berdeskripsi paling singkat (median **`27 kata`**).

---

## 3. Langkah Data Preprocessing & Dampaknya ke Sistem

1. **Data Cleaning (Pembersihan Data Kotor):** *📍 Bagian B.1 (Cell 17–18)*
   - **Missing Values:** Ditemukan **`1` baris tanpa judul** (dieliminasi karena nama barang adalah identitas utama → sisa `46.228` baris) dan **`1.042` deskripsi kosong (~2,25%)** (diisi string kosong `''` agar data produknya tetap bisa dicari lewat judulnya).
   - **Noise Removal (Regex):** Menghapus tag HTML (`<...>`), tautan URL (`http`/`www`), entitas HTML (`&amp;`, `&lt;`, `&gt;`), serta spasi ganda.
   - *Dampak ke Client:* Model tidak "tertipu" oleh kode HTML/link sampah saat membaca deskripsi barang.

2. **Feature Engineering & Penggabungan Teks:** *📍 Bagian B.2 (Cell 19–20)*
   - Menambahkan fitur numerik panjang karakter & jumlah kata (`title_char_len`, `title_word_count`, `desc_char_len`, `desc_word_count`) dan membentuk teks terpadu `combined_text` (serta `doc = category + item_name + description` pada katalog operasional).

3. **Encoding, Normalisasi, Standardisasi, & Diskretisasi:** *📍 Bagian B.3–B.5 (Cell 21–26)*
   - **Label Encoding** *(Bagian B.3, Cell 21–22)*: Mengubah 21 label kategori teks menjadi angka `0–20` (`category_encoded`) untuk model klasifikasi.
   - **Min-Max Scaling `[0, 1]` & Z-Score (`μ=0, σ=1`)** *(Bagian B.4, Cell 23–24)*: Menyamakan skala fitur numerik agar rentang ribuan karakter tidak mendominasi fitur hitungan kata.
   - **Diskretisasi (`Low` / `Medium` / `High`)** *(Bagian B.5, Cell 25–26)*: Memetakan kelengkapan deskripsi tiap produk untuk analisis kualitas katalog.

4. **Konstruksi Katalog Gudang (`2.100` Item Seimbang):**
   - Mengambil sampel **100 item per kategori** di [`inventory_catalog.csv`](file:///c:/Users/farha/OneDrive/Documents/A-PPTI23/CAWU4/ML/ASSIGNMENT/smart_inventory_system/data/processed/inventory_catalog.csv) dan melengkapinya dengan metadata gudang (`quantity`, `location`, `condition`, `availability`, `image_path`) serta `13` aturan paket kegiatan di [`combination_rules.csv`](file:///c:/Users/farha/OneDrive/Documents/A-PPTI23/CAWU4/ML/ASSIGNMENT/smart_inventory_system/data/processed/combination_rules.csv).

---

## 4. Ringkasan Poin Bicara (*Talking Points* untuk Presentasi)

1. **Kualitas Data Terjamin:** *"Dari 46.229 data awal, kami bersihkan tag HTML, URL, dan missing values sehingga tidak ada sampah teks yang mengganggu akurasi AI."*
2. **Alasan Teknis Pemilihan AI Semantik:** *"EDA membuktikan hampir 40% barang punya deskripsi pendek (<37 kata) dan korelasi panjang judul-deskripsi hanya 0,056. Pencarian keyword biasa pasti sering meleset, sehingga penggabungan teks + Sentence-BERT adalah solusi paling tepat."*
3. **Antisipasi Outlier:** *"Ada produk dengan deskripsi hingga 1.953 kata. Karena itu kami menaruh kategori dan nama produk di awal input agar konteks inti barang selalu terbaca dalam batas 256 token."*
4. **Adil di Semua Kategori:** *"Dataset kami berimbang di 21 kategori (~4,76% per kategori, dan tepat 100 item/kategori di katalog operasional), sehingga sistem andal untuk semua jenis barang gudang."*
5. **Validasi Multimodal untuk CLIP (`42.000 → 16.442`):** *"Dari 46.229 data mentah, penyaringan foto valid menghasilkan 42.000 produk (konsisten ~88–91% pada audit lokal `01b`), lalu dibersihkan dari duplikat placeholder & outlier menjadi 16.442 data bersih untuk SVM 512-dim dan 3.400 data seimbang untuk fine-tuning CLIP di 17 kategori bersih."*

---

## 5. Penyesuaian Khusus Jalur Multimodal (CLIP + SVM) — `01b_image_eda_and_cleaning.ipynb`

Untuk mendukung arsitektur multimodal di `noel/model-clip-svm`, dilakukan tahap lanjutan pada [`notebooks/01b_image_eda_and_cleaning.ipynb`](file:///c:/Users/farha/OneDrive/Documents/A-PPTI23/CAWU4/ML/ASSIGNMENT/smart_inventory_system/notebooks/01b_image_eda_and_cleaning.ipynb) dengan temuan terukur sebagai berikut:

1. **Audit Ketersediaan Foto (*Missing Image Check*):** *📍 Bagian 2 (Cell 3–5)*
   - Dari `2.100` item katalog, **`1.852` item (`88,19%`)** memiliki foto `.jpg` fisik valid dan **`248` item (`11,81%`)** belum memiliki file foto.
   - *Dampak ke Sistem:* Jalur teks (SBERT) tetap mencari seluruh `2.100` item (UI memakai *placeholder* SVG untuk yang belum berfoto), sedangkan pelatihan & inferensi gambar CLIP hanya memakai `1.852` item yang benar-benar memiliki foto fisik.
2. **Audit Teknis Gambar (`PIL.Image`):** *📍 Bagian 3 (Cell 6–8)*
   - **Integritas File:** `0` gambar rusak (*corrupt*) dari `1.852` file.
   - **Mode Warna:** **`1.801` gambar (`97,25%`)** sudah `RGB`, sementara **`51` gambar (`2,75%`)** bertipe grayscale (`L`) sehingga wajib dikonversi ke `RGB` sebelum masuk ke `CLIPProcessor`.
   - **Resolusi & Ukuran:** Seluruh `1.852` foto seragam berukuran **`100 × 100` piksel** (rata-rata **`5,24 KB`**, rentang `0,71 – 11,52 KB`), sehingga bebas distorsi aspek rasio saat di-*resize* ke $224 \times 224$ oleh CLIP.
3. **Batas Panjang Teks CLIP (`77` Token vs SBERT `256` Token):** *📍 Bagian 4 (Cell 9–10)*
   - **`99,96%`** judul produk (`title`, rata-rata `8,45` kata) muat utuh dalam batas `77` token CLIP.
   - Sebaliknya, **`50,85%`** teks gabungan (`combined_words`, rata-rata `82,18` kata) akan **terpotong** di CLIP—membuktikan mengapa SBERT memakai `title + description`, sedangkan CLIP memakai `title` ringkas.
4. **Pembuktian Empiris Sebelum Penggabungan Kategori (`21 → 17`):** *📍 Bagian 5 (Cell 11–14)*
   - *Kenapa tidak asal digabung?* Sebelum mereduksi kategori menjadi `17`, notebook `01b` menyajikan **3 bukti empiris**:
     1. **Bukti Visual Berdampingan (Cell 12):** Grid foto produk asli menunjukkan barang di `Baby` vs `Baby Products`, `All Beauty` vs `Beauty` vs `Health & Personal Care`, dan `All Electronics` vs `Electronics` memang objek & tampilannya kembar.
     2. **Bukti Kemiripan Leksikal & Heatmap $21 \times 21$ (Cell 13):** Pasangan kategori dengan kemiripan kosakata tertinggi di seluruh dataset adalah **`All Beauty ↔ Beauty` (`0,4793`, #1)** dan **`All Electronics ↔ Electronics` (`0,3927`, #2)**, diikuti `Baby ↔ Baby Products` (`0,3056`) dan `Beauty ↔ Health & Personal Care` (`0,2975`).
     3. **Bukti Kesalahan Model (*Confusion Pairs*, Cell 14):** Pada uji `LinearSVC` 5-Fold CV di `21` kategori (akurasi baseline `57,83%`), **seluruh peringkat 1–7 pasangan paling sering salah tebak** adalah kategori kembar tersebut (`All Beauty → Beauty`: `25`, `Baby → Baby Products`: `17`, `Beauty → All Beauty`: `16`, `Baby Products → Baby`: `15`, `All Electronics → Electronics`: `14`, `Health & Personal Care → Beauty`: `13`, `Electronics → All Electronics`: `11` — total **`111` kesalahan** hanya akibat label ganda).
5. **Penyeragaman `21 → 17` Kategori Bersih (`clean_category`) & Dampak Akurasi:** *📍 Bagian 6–7 (Cell 15–19)*
   - Kategori tumpang tindih digabung: `Baby + Baby Products` → `Baby Products` (`176` foto), `All Beauty + Beauty + Health & Personal Care` → `Beauty & Personal Care` (`263` foto), `All Electronics + Electronics` → `Electronics & Gadgets` (`179` foto), dan `Appliances` → `Home Appliances` (`88` foto).
   - **Hasil Uji:** Akurasi 5-Fold CV langsung naik **`+5,13%`** (dari **`57,83%`** → **`62,96%`**) hanya dari pembersihan label, sebelum masuk ke tahap fitur visual CLIP.
   - Output audit lokal tersimpan ke [`data/processed/multimodal_catalog_clean.csv`](file:///c:/Users/farha/OneDrive/Documents/A-PPTI23/CAWU4/ML/ASSIGNMENT/smart_inventory_system/data/processed/multimodal_catalog_clean.csv) (**`1.852` baris × `17` kategori bersih**).
6. **Penyelarasan Skala Penuh Pipeline CLIP + SVM Visual 512 (`feat/preprocessing-svm`):** *📍 Bagian 8 (Cell 20–21)*
   - **Filter Foto Penuh (`prepare_full_46k_catalog.py`):** `46.229` data mentah → **`42.000` produk bergambar valid (`90,85%`)** pada `17` kategori bersih (`catalog_visual_embeddings_42000.npy`).
   - **Fine-Tuning CLIP (`train_clip_17cat.py`):** **`3.400` data seimbang** (`200` item × `17` kategori, *freeze* backbone `ViT-B/32`, latih *projection head*, 5 epoch, `lr=5e-5`).
   - **Cleaning Embedding & Training SVM 512 (`train_svm_visual_512.py`):** Dari `42.000` vektor, membuang foto placeholder duplikat (*"No Image Available"*), outlier centroid, dan *low-alignment* (`align_scores <= 0.25`) → **`16.442` data bersih** (`manifest_clean_svm_16k.csv`), split terstratifikasi **80% Train (`13.153`) / 10% Val (`1.644`) / 10% Test (`1.645`)**.

---

## 6. Peta Lokasi Poin di Notebook (`01` & `01b`)

### A. Stage 1 — `01_eda_and_preprocessing.ipynb` (Teks & Fondasi)

| Poin Pembahasan | Bagian di Notebook | Lokasi Cell |
| :--- | :--- | :---: |
| Dimensi data mentah (`46.229 × 4`) | **2. Load Dataset Mentah (Raw Data)** | Cell 3–4 |
| Keseimbangan 21 kategori (`~2.200` / kategori) | **A.1.1 Univariat Non-Grafis: Tabulasi Frekuensi** | Cell 6–7 |
| Mean, Median, Min, Max, Skewness, Kurtosis | **A.1.2 Univariat Non-Grafis: Central Tendency & Spread** | Cell 8–9 |
| Visualisasi Histogram & Boxplot (Deteksi Outlier) | **A.2 Univariat Grafis (Histogram & Boxplot)** | Cell 10–11 |
| Korelasi Pearson (`0,0565`) & rata-rata per kategori | **A.3 Multivariat Non-Grafis** | Cell 12–13 |
| Barplot panjang kata judul per 21 kategori | **A.4 Multivariat Grafis** | Cell 14–15 |
| Drop `1` title kosong, imputasi `1.042` desc, Regex HTML | **B.1 Data Cleaning** | Cell 17–18 |
| Fitur panjang karakter & jumlah kata | **B.2 Feature Engineering** | Cell 19–20 |
| Label Encoding 21 kategori (`0–20`) | **B.3 Encoding Variabel Kategorikal** | Cell 21–22 |
| Min-Max Scaling `[0, 1]` & Z-Score Standardization | **B.4 Normalisasi & Standardisasi** | Cell 23–24 |
| Diskretisasi `Low` (39,47%), `Medium` (48,47%), `High` (12,06%) | **B.5 Diskretisasi Fitur Kontinu** | Cell 25–26 |
| Ekspor `retail_products_preprocessed.csv` (`46.228 × 21`) | **3. Ekspor Dataset Hasil Preprocessing** | Cell 27–28 |

### B. Stage 2 — `01b_image_eda_and_cleaning.ipynb` (Gambar & Multimodal CLIP)

| Poin Pembahasan | Bagian di Notebook | Lokasi Cell |
| :--- | :--- | :---: |
| Cek ketersediaan `.jpg` (`1.852` ada / `248` missing) & plot | **2. Validasi Ketersediaan Gambar** | Cell 3–5 |
| Cek corrupt (`0`), mode warna (`97,25% RGB`, `2,75% L`), resolusi `100×100` | **3. EDA Teknis Gambar** | Cell 6–8 |
| Evaluasi batas `77` token CLIP (`99,96%` judul muat vs `50,85%` gabungan terpotong) | **4. Analisis Panjang Teks Khusus CLIP** | Cell 9–10 |
| Bukti visual grid foto berdampingan + Heatmap kemiripan $21 \times 21$ + Top confusion pairs | **5. Pembuktian Empiris Tumpang Tindih 21 Kategori** | Cell 11–14 |
| Merging `21 → 17` kategori bersih (`clean_category`) & kenaikan CV `+5,13%` | **6. Pembersihan & Penggabungan Kategori** | Cell 15–17 |
| Ekspor `multimodal_catalog_clean.csv` (`1.852 × 17` kategori) | **7. Ekspor Katalog Multimodal Valid** | Cell 18–19 |
| Penyelarasan skala penuh CLIP+SVM (`46.229 → 42.000 → 16.442` & `3.400`) + grafik funnel | **8. Penyelarasan Skala Penuh CLIP+SVM** | Cell 20–21 |

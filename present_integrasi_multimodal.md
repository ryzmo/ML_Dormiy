# Catatan Keputusan Teknis & Integrasi: Jalur Teks (SBERT) vs Jalur Multimodal (CLIP)

Dokumen terpisah ini menjelaskan **alasan setiap keputusan arsitektur, preprocessing, dan pengelompokan kategori** antara modul pencarian teks di repositori ini (**SBERT + Linear SVM**) dan modul pencarian gambar/multimodal di `noel/model-clip-svm` (**CLIP + Multimodal SVM**).

---

## 1. Perbandingan Dua Jalur Model

| Aspek | Jalur Teks (`smart_inventory_system/`) | Jalur Multimodal (`noel/model-clip-svm/yg dipake/`) |
| :--- | :--- | :--- |
| **Feature Extractor (DL)** | Fine-Tuned Sentence-BERT (`all-MiniLM-L6-v2`, **384-dim**) | Fine-Tuned CLIP Projection Head (**512-dim visual + 512-dim teks**) |
| **Decision Maker (ML)** | Linear SVM (`category_classifier_svm.pkl`) & Cosine k-NN | Multimodal SVM 1024-dim (`svm_multimodal_large_17cat.joblib`) & Cosine Retrieval |
| **Input Utama** | `category + item_name + description` (hingga **256 token**) | Foto `.jpg` ($224 \times 224$) + `title` ringkas (maks. **77 token**) |
| **Jumlah Kategori** | **21 Kategori Asli** | **17 Kategori Bersih (`clean_category`)** |
| **Performa Terukur** | Retrieval `Recall@1: 85,71%`, `MRR: 0,9286`; Klasifikasi SVM: **`93,33%`** | Retrieval `Recall@1: 80,15%`, `Recall@5: 96,32%`; Klasifikasi SVM: **`72,29%` (Top-1)**, **`91,88%` (Top-3)** |

---

## 2. Keputusan 1: Mengapa EDA & Preprocessing Tidak Digabung Menjadi Satu Script?

### Keputusan
Mempertahankan [`notebooks/01_eda_and_preprocessing.ipynb`](file:///c:/Users/farha/OneDrive/Documents/A-PPTI23/CAWU4/ML/ASSIGNMENT/smart_inventory_system/notebooks/01_eda_and_preprocessing.ipynb) sebagai **Tahap 1 (Fondasi Data & Jalur Teks)**, dan memisahkan kebutuhan pra-pemrosesan gambar CLIP sebagai **Tahap 2 (Multimodal)**.

### Alasan Keputusan
1. **Perbedaan Modalitas & Validasi Data:**
   - Jalur SBERT hanya membutuhkan teks (`title` dan `description`). Dari `46.229` baris mentah, `1` baris *title* kosong dihapus dan `1.042` deskripsi kosong tetap bisa dipertahankan (`''`) karena judulnya masih valid untuk pencarian teks.
   - Jalur CLIP **wajib memiliki file foto `.jpg` yang valid**. Pada katalog operasional `2.100` item saja, ditemukan `248` item yang tidak memiliki file `.jpg` fisik (sehingga di UI teks tetap aman memakai *fallback* SVG, tetapi untuk training CLIP data tanpa foto valid harus disaring keluar terlebih dahulu).
2. **Perbedaan Batas Panjang Teks Model:**
   - SBERT menerima hingga **256 token**, sehingga penggabungan `category + item_name + description` sangat membantu (terutama karena korelasi panjang judul vs deskripsi hanya **`0,0565`** dan hampir **`39,47%`** produk punya deskripsi pendek).
   - CLIP hanya menerima maksimal **77 token**, sehingga input teks CLIP difokuskan pada **`title`** (rata-rata `8,46` kata) dan *prompt template*, bukan deskripsi panjang yang bisa mencapai `1.953` kata.
3. **Menjaga Stabilitas Eksperimen yang Sudah Tervalidasi:**
   - Mengubah langsung skema output di `01_eda_and_preprocessing.ipynb` berisiko memutus konsistensi dengan notebook eksperimen `02`–`05`, bobot `models/sbert_finetuned`, serta file evaluasi [`ground_truth_queries.csv`](file:///c:/Users/farha/OneDrive/Documents/A-PPTI23/CAWU4/ML/ASSIGNMENT/smart_inventory_system/data/evaluation/ground_truth_queries.csv).

---

## 3. Keputusan 2: Mengapa SBERT Tetap 21 Kategori Sekarang, Sedangkan CLIP Menggunakan 17 Kategori?

### Pemetaan `21 → 17` Kategori pada Jalur CLIP (`manifest_3400.csv`)
Di jalur multimodal `noel/model-clip-svm`, dilakukan penggabungan kelas (*category cleaning*) berikut:
- `Baby` + `Baby Products` → **`Baby Products`**
- `All Beauty` + `Beauty` + `Health & Personal Care` → **`Beauty & Personal Care`**
- `All Electronics` + `Electronics` → **`Electronics & Gadgets`**
- `Appliances` → **`Home Appliances`** *(penyeragaman penamaan)*

### Alasan & Pembuktian Empiris Mengapa CLIP Membutuhkan 17 Kategori (`01b` Bagian 5–6)
Penggabungan ke 17 kategori didukung oleh tiga pembuktian langsung pada [`notebooks/01b_image_eda_and_cleaning.ipynb`](file:///c:/Users/farha/OneDrive/Documents/A-PPTI23/CAWU4/ML/ASSIGNMENT/smart_inventory_system/notebooks/01b_image_eda_and_cleaning.ipynb):
- **Bukti Visual (Cell 12):** Foto produk asli di `All Beauty` vs `Beauty` vs `Health & Personal Care`, `Baby` vs `Baby Products`, serta `All Electronics` vs `Electronics` secara fisik tampak identik.
- **Bukti Kemiripan Leksikal (Cell 13):** Pada matriks kemiripan TF-IDF $21 \times 21$, peringkat teratas pasangan paling mirip adalah **`All Beauty ↔ Beauty` (`0,4793`, #1)** dan **`All Electronics ↔ Electronics` (`0,3927`, #2)**, diikuti `Baby ↔ Baby Products` (`0,3056`) dan `Beauty ↔ Health & Personal Care` (`0,2975`).
- **Bukti Confusion Matrix & Dampak Akurasi (Cell 14–16):** Pada uji `LinearSVC` 5-Fold CV (`21` kelas), **seluruh peringkat 1–7 pasangan paling sering salah tebak** berasal dari kelompok kembar tersebut (total `111` kesalahan klasifikasi). Setelah digabung menjadi `17` kategori bersih, akurasi CV langsung naik **`+5,13%`** (`57,83%` → `62,96%`) pada baseline teks, dan pada model multimodal CLIP+SVM naik dari baseline `36,43%` (21 kat) menjadi **`72,29%` Top-1** dan **`91,88%` Top-3**.

### Alasan Mengapa SBERT Tetap Aman di 21 Kategori Saat Ini
- Berbeda dengan gambar, **teks judul + deskripsi** memiliki sinyal kata dan metadata yang jauh lebih eksplisit sehingga Linear SVM di atas embedding SBERT 384-dim masih mampu memisahkan **21 kategori** dengan akurasi **`93,33%`** (tanpa *overfitting*), dan pencarian semantik mencapai **`Recall@1 = 85,71%`**, **`Recall@3 = 100%`**, dan **`MRR = 0,9286`**.
- Seluruh artefak evaluasi, grafik di `plots/`, dan katalog `2.100` item (`100` item × `21` kategori) sudah sinkron pada 21 kelas.

---

## 4. Keputusan 3: Rencana Integrasi Jika Kedua Model Digabung (*Unified Production*)

Jika pada tahap integrasi penuh kedua model dijalankan dalam **satu aplikasi / satu UI yang sama**, maka keputusannya adalah:

- **SBERT sebaiknya ikut diseragamkan ke `17` kategori bersih (`clean_category`).**
- **Alasannya:**
  1. **Konsistensi Antarmuka Pengguna (UI):** Dropdown filter kategori di halaman aplikasi tidak membingungkan pengguna dengan kategori ganda seperti `Beauty` vs `All Beauty` atau `Electronics` vs `All Electronics`.
  2. **Evaluasi *Apple-to-Apple*:** Perbandingan performa SVM Teks (SBERT) dan SVM Multimodal (CLIP) dapat diukur secara adil pada 17 target label yang persis sama.
  3. **Biaya Retraining Sangat Murah:** Penyeragaman ke 17 kategori tidak mewajibkan pelatihan ulang encoder SBERT dari nol—cukup melatih ulang **Linear SVM (`LinearSVC`)** di atas vektor 384-dim yang sudah ada (waktu latih hanya beberapa detik).

---

## 5. Keputusan 4: Penyesuaian Perilaku Sistem di UI & API (`server.py` + `index.html`)

Untuk menjaga akurasi pengalaman pengguna saat uji coba langsung di [`index.html`](file:///c:/Users/farha/OneDrive/Documents/A-PPTI23/CAWU4/ML/ASSIGNMENT/smart_inventory_system/index.html) dan [`api/server.py`](file:///c:/Users/farha/OneDrive/Documents/A-PPTI23/CAWU4/ML/ASSIGNMENT/smart_inventory_system/api/server.py), diterapkan tiga keputusan operasional tambahan:

1. **Ambang Batas Kemiripan (`min_score = 0,40`):**
   - *Masalah:* Pencarian vektor *cosine similarity* secara default selalu mengembalikan Top-K barang meskipun kueri tidak ada di katalog (contoh pengujian: kueri `"karton"` → `"cardboard box"` hanya menghasilkan skor tertinggi `0,3659` pada item yang tidak relevan, sedangkan kueri barang nyata seperti `"obeng baut"`, `"popok bayi"`, `"kabel audio splitter"`, dan `"casan hp"` berada di rentang `0,4286 – 0,5649`).
   - *Keputusan:* Hasil di bawah `0,40` disaring sehingga sistem jujur menyatakan **"Barangnya tidak ada / tidak ditemukan di gudang"**, bukan memaksakan barang yang tidak nyambung.
2. **Pemisahan Kondisi "Barang Tidak Ada" vs "Stok Habis":**
   - Jika `results` kosong (`not_found: true`), sistem hanya menampilkan pesan bahwa barang tidak ada (tanpa banner SVM/rekomendasi acak).
   - Jika barangnya **ada** tetapi seluruhnya `quantity <= 0`, barulah sistem memicu *Smart Suggestions* (`get_smart_suggestions`: barang substitusi di kategori utama + barang pendukung di kategori terkait).
3. **Terjemahan Otomatis ID → EN & *Image Fallback*:**
   - Menjembatani kueri pengguna berbahasa Indonesia ke katalog berbahasa Inggris melalui `translate_to_english()`, serta menyediakan endpoint `/api/item-image/{item_id}` yang menampilkan `1.852` foto `.jpg` asli dan *placeholder* SVG retro untuk `248` item yang tidak memiliki file foto.

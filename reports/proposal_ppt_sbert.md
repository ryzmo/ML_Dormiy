# Materi Slide PPT Proposal: Smart Inventory System (Fokus Teks Sentence-BERT)

Dokumen ini berisi rancangan konten per slide untuk presentasi proposal **Smart Inventory System** dengan fokus utama pada modul **Pencarian Semantik & Rekomendasi Teks berbasis Sentence-BERT (SBERT)**.

---

## Slide 1: Cover (Judul Proposal)

**Judul Utama:**
**Smart Inventory System Berbasis Pencarian Semantik Teks (Sentence-BERT)**

**Subjudul:**
Optimalisasi Pencarian dan Rekomendasi Substitusi Barang Inventaris Menggunakan Fine-Tuned Sentence-BERT (`all-MiniLM-L6-v2`)

**Info Tambahan:**
- Mata Kuliah: Machine Learning
- Nama Kelompok / Anggota: *[Isi Nama & NIM]*
- Instansi / Kampus: *[Isi Nama Institusi]*

**Saran Visual:**
- Gunakan desain minimalis bertema teknologi/gudang modern dengan ikon pencarian (*magnifying glass*) yang terhubung ke vektor/jaringan saraf (*semantic nodes*).

---

## Slide 2: Latar Belakang & Permasalahan

**Judul Slide:** Mengapa Pencarian Inventaris Konvensional Tidak Cukup?

**Poin Utama (Isi Slide):**
- **Keterbatasan Pencarian Keyword (Exact Match):** Sistem inventaris biasa hanya mencocokkan kata persis. Jika pengguna mengetik *"kabel charger smartphone"*, sistem gagal menemukan *"USB-C Fast Charging Cable"* karena kata yang dipakai berbeda.
- **Variasi Bahasa Pengguna:** Pengguna sering menggunakan bahasa alami, sinonim, atau deskripsi fungsi barang, bukan nama SKU resmi di katalog.
- **Kendala Saat Stok Habis:** Ketika barang yang dicari kosong (*out of stock*), pengguna harus mencari barang pengganti secara manual satu per satu.
- **Skala Katalog Besar:** Dengan ribuan item lintas puluhan kategori (2.100+ barang di 21 kategori), pencarian manual memakan waktu dan rawan kesalahan.

**Saran Visual:**
- Ilustrasi perbandingan: Kotak pencarian lama menghasilkan *"0 results found"* untuk kueri bahasa sehari-hari vs. kotak pencarian cerdas yang langsung memahami maksud pengguna.

**Catatan Presenter:**
> "Masalah utama di manajemen inventaris bukan cuma soal mencatat stok, tapi bagaimana pengguna menemukan barang dengan cepat meskipun tidak tahu nama resmi barangnya di database."

---

## Slide 3: Solusi yang Diusulkan

**Judul Slide:** Solusi: Smart Inventory System Berbasis Sentence-BERT

**Poin Utama (Isi Slide):**
- **Pencarian Semantik (Semantic Search):** Memahami *makna* dan *konteks* kueri bahasa alami pengguna, bukan sekadar mencocokkan huruf/kata.
- **Fine-Tuned Domain Ritel:** Model SBERT dilatih ulang (*fine-tuned*) khusus pada data katalog produk agar peka terhadap istilah dan kategori barang inventaris.
- **Rekomendasi Substitusi Otomatis:** Jika stok barang utama habis, sistem otomatis merekomendasikan barang alternatif paling mirip secara semantik dalam kategori yang sama.
- **Siap Integrasi (REST API):** Dibungkus dalam *microservice* (FastAPI) sehingga mudah dihubungkan ke aplikasi web maupun mobile.

**Saran Visual:**
- 3 kartu fitur utama (ikon + judul singkat): **1. Semantic Search**, **2. Smart Alternatives**, **3. FastAPI Ready**.

---

## Slide 4: Mengapa Memilih Sentence-BERT (SBERT)?

**Judul Slide:** Mengapa Sentence-BERT (SBERT)?

**Poin Utama (Isi Slide):**
| Pendekatan | Cara Kerja | Kelebihan & Kekurangan |
| :--- | :--- | :--- |
| **TF-IDF / Keyword** | Menghitung frekuensi kemunculan kata | Cepat, tapi **buta makna & sinonim** |
| **BERT Standar** | Memproses pasangan teks bersamaan (*cross-encoder*) | Akurat, tapi **sangat lambat** untuk ribuan produk |
| **Sentence-BERT (Pilihan Kami)** | *Siamese Network* yang mengubah teks menjadi vektor tetap (**384 dimensi**) | **Paham konteks semantik** sekaligus **sangat cepat** (cukup hitung *Cosine Similarity*) |

- **Model Dasar:** `all-MiniLM-L6-v2` — ringan, cepat untuk inferensi *real-time*, namun tetap memiliki representasi semantik yang kuat.

**Saran Visual:**
- Tabel perbandingan di atas dengan highlight warna pada baris **Sentence-BERT**.

**Catatan Presenter:**
> "BERT biasa tidak cocok untuk pencarian ribuan barang secara real-time karena harus membandingkan kueri dengan setiap produk satu per satu di dalam transformer. SBERT mengatasi ini dengan menghasilkan vektor embedding yang bisa disimpan lebih dulu."

---

## Slide 5: Arsitektur Sistem (Pemisahan DL & ML)

**Judul Slide:** Arsitektur Sistem: Feature Extractor (DL) + Decision Maker (ML)

**Poin Utama (Isi Slide):**
- **Tahap 1 — Deep Learning (Feature Extractor):**
  - Model **Sentence-BERT (`all-MiniLM-L6-v2`)** hanya berperan mengubah teks mentah (katalog & kueri) menjadi vektor numerik berdimensi **384** (*normalized embeddings*).
  - Katalog 2.100 barang dikonversi menjadi matriks vektor berukuran `2.100 × 384`.
- **Tahap 2 — Machine Learning (Decision Maker):**
  - Menggunakan **Cosine Similarity / Nearest Neighbor (k-NN)** untuk menghitung jarak kemiripan antara vektor kueri dan matriks vektor katalog.
  - Mengambil keputusan *ranking* **Top-K** barang paling relevan serta menyaring barang alternatif saat stok kosong.

**Saran Visual (Diagram Alur):**
```mermaid
flowchart LR
    A["Kueri Pengguna<br/>(Bahasa Alami)"] --> B["SBERT Fine-Tuned<br/>(Feature Extractor)"]
    B --> C["Vektor Kueri<br/>(1 x 384)"]
    D["Katalog 2.100 Barang"] --> E["Precomputed Matrix<br/>(2.100 x 384)"]
    C --> F["Cosine Similarity<br/>& Ranking (ML)"]
    E --> F
    F --> G["Top-K Barang Relevan<br/>& Alternatif Stok"]
```

**Catatan Presenter:**
> "Di sini kami memisahkan peran secara tegas: Deep Learning (SBERT) murni sebagai ekstraktor fitur teks ke vektor, sedangkan pengambilan keputusan ranking dan rekomendasi dijalankan oleh algoritma Machine Learning klasik (Cosine Nearest Neighbor)."

---

## Slide 6: Dataset & Preprocessing Teks

**Judul Slide:** Data Katalog & Tahap Preprocessing

**Poin Utama (Isi Slide):**
- **Sumber & Skala Data:**
  - `inventory_catalog.csv`: **2.100 item produk** yang tersebar merata di **21 kategori** ritel/inventaris, lengkap dengan informasi stok, lokasi gudang, dan kondisi barang.
  - `ground_truth_queries.csv`: Kumpulan kueri uji realistis lintas 21 kategori untuk evaluasi objektif.
- **Konstruksi Dokumen Teks (`doc`):**
  - Menggabungkan atribut teks penting produk (nama produk, kategori, dan deskripsi) menjadi satu representasi teks utuh sebelum di-encode oleh SBERT.
- **Pembersihan Data:**
  - Normalisasi teks, penghapusan *noise*/duplikasi, dan validasi kelengkapan metadata katalog.

**Saran Visual:**
- Masukkan grafik distribusi kategori dari `plots/02_inventory_category_distribution.png` atau grafik alokasi lokasi gudang dari `plots/03_warehouse_location_allocation.png`.

---

## Slide 7: Proses Fine-Tuning Sentence-BERT

**Judul Slide:** Adaptasi Domain: Fine-Tuning SBERT

**Poin Utama (Isi Slide):**
- **Masalah Model Pretrained:** Model SBERT umum (*off-the-shelf*) belum tentu memahami kedekatan makna antar produk spesifik di domain ritel/gudang.
- **Strategi Fine-Tuning:**
  - Base Model: `all-MiniLM-L6-v2`.
  - Loss Function: **`MultipleNegativesRankingLoss`**.
- **Cara Kerja Loss:**
  - Menarik vektor pasangan teks yang relevan (kueri ↔ produk sejenis) agar **semakin dekat** di ruang 384D.
  - Mendorong vektor produk dari kategori berbeda agar **semakin menjauh** (*in-batch negatives*).
- **Hasil:** Ruang vektor (*embedding space*) yang jauh lebih terklaster rapi sesuai kategori dan fungsi barang inventaris.

**Saran Visual:**
- Ilustrasi ruang vektor "Sebelum Fine-Tuning" (titik-titik kategori agak menyebar) vs. "Sesudah Fine-Tuning" (titik-titik produk sejenis berkumpul rapat).
- Bisa juga menyertakan grafik `plots/04_similarity_distribution.png`.

---

## Slide 8: Cara Kerja Fitur Utama Berbasis SBERT

**Judul Slide:** Implementasi Fitur: Pencarian & Rekomendasi Substitusi

**Poin Utama (Isi Slide):**
1. **Pencarian Semantik (`engine.search(query, top_k)`):**
   - Input: `"kabel charger smartphone"`
   - Proses: Encode kueri $\rightarrow$ hitung *Cosine Similarity* ke 2.100 vektor katalog $\rightarrow$ urutkan skor tertinggi.
   - Output: Top-K barang paling relevan beserta skor kemiripan, stok, dan lokasi rak.
2. **Rekomendasi Barang Pengganti (`engine.recommend_alternatives(item, top_n)`):**
   - Input: Barang yang sedang kosong stoknya (misal: `"Stapler"`).
   - Proses: Mengambil *Pairwise Similarity Matrix* antar vektor SBERT katalog, memfilter kategori yang sama, dan mengurutkan barang terdekat (mengecualikan barang itu sendiri).
   - Output: Top-N barang pengganti yang fungsionalitasnya paling mirip dan tersedia stoknya.

**Saran Visual:**
- Mockup UI/API response sederhana (JSON atau tabel hasil pencarian) yang menampilkan input kueri dan 3 hasil teratas beserta skor *similarity*-nya.

---

## Slide 9: Skenario & Hasil Evaluasi (Benchmarking)

**Judul Slide:** Evaluasi Performa: TF-IDF vs Pretrained vs Fine-Tuned SBERT

**Poin Utama (Isi Slide):**
Pengujian dilakukan menggunakan metrik standar *Information Retrieval*: **Recall@1**, **Recall@3**, **Recall@5**, dan **MRR (Mean Reciprocal Rank)**.

| Metrik Evaluasi | E1: TF-IDF Baseline | E2: SBERT Pretrained | E3: SBERT Fine-Tuned (Optimal) | Peningkatan vs TF-IDF |
| :--- | :---: | :---: | :---: | :---: |
| **Recall@1** | 71.43% | 76.19% | **85.71%** | **+14.28%** |
| **Recall@3** | 90.48% | 85.71% | **100.00%** | **+9.52%** |
| **Recall@5** | 90.48% | 95.24% | **100.00%** | **+9.52%** |
| **MRR** | 0.8095 | 0.8310 | **0.9286** | **+0.1191** |

- **Insight Utama:** Fine-tuning SBERT meningkatkan akurasi pencarian peringkat pertama (*Recall@1*) sebesar **+14.28%** dibanding TF-IDF dan mencapai **100% Recall@3 & Recall@5**.

**Saran Visual:**
- Sisipkan grafik perbandingan langsung dari `plots/01_evaluation_comparison_bar.png` di samping tabel.

**Catatan Presenter:**
> "Hasil eksperimen membuktikan bahwa fine-tuning SBERT memberikan lonjakan signifikan. Dari 100% kueri uji, barang yang tepat selalu masuk dalam 3 besar hasil pencarian, dan 85.71% langsung tepat di posisi pertama."

---

## Slide 10: Kesimpulan & Penutup

**Judul Slide:** Kesimpulan & Nilai Tambah Sistem

**Poin Utama (Isi Slide):**
- **Pencarian Lebih Cerdas:** Sentence-BERT Fine-Tuned berhasil menjembatani kesenjangan bahasa alami pengguna dengan katalog inventaris resmi.
- **Terukur & Akurat:** Mencapai **Recall@1 sebesar 85.71%**, **Recall@5 sebesar 100%**, dan **MRR 0.9286** tanpa indikasi *overfitting*.
- **Arsitektur Efisien & Modular:** Pemisahan *Feature Extractor* (SBERT) dan *Decision Maker* (Cosine Nearest Neighbor) membuat sistem ringan, cepat, dan siap diintegrasikan via FastAPI.
- **Pengembangan Selanjutnya:** Integrasi pencarian multimodal (foto produk via CLIP) dan aturan paket kegiatan otomatis.

**Penutup:**
- **Terima Kasih & Sesi Tanya Jawab (Q&A)**

**Saran Visual:**
- Ringkasan 3 angka besar (*Big Numbers*): **85.71% Recall@1** | **100% Recall@5** | **0.9286 MRR**.

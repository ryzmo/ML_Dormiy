# Materi PPT Ringkas (3 Slide): Smart Inventory System — Fokus Sentence-BERT

Versi sangat ringkas untuk kebutuhan presentasi cepat (3 slide) yang mencakup **masalah & solusi**, **arsitektur lengkap SBERT**, dan **hasil evaluasi**.

---

## Slide 1: Masalah & Solusi (Smart Inventory Berbasis SBERT)

**Masalah:**
- Pencarian inventaris konvensional (*keyword exact-match*) gagal memahami sinonim dan bahasa sehari-hari pengguna (misal: *"kabel charger HP"* tidak cocok dengan *"USB-C Fast Charging Cable"*).
- Saat stok barang habis, pengguna harus mencari barang pengganti secara manual di antara ribuan item.

**Solusi yang Diusulkan:**
- **Pencarian Semantik Teks:** Menggunakan **Sentence-BERT (`all-MiniLM-L6-v2`)** yang di-*fine-tune* khusus domain ritel (2.100 produk, 21 kategori) untuk mengekstrak makna teks ke vektor 384 dimensi.
- **Klasifikasi Kategori Otomatis (SVM):** Mengklasifikasikan produk/kueri ke 21 kategori secara otomatis menggunakan **Linear SVM Classifier** berbasis vektor SBERT.
- **Rekomendasi Substitusi Otomatis:** Menyarankan barang pengganti terdekat secara semantik dalam kategori yang sama saat stok utama kosong.

---

## Slide 2: Arsitektur & Cara Kerja (SBERT + SVM & k-NN)

**Prinsip Utama:** Memisahkan **Deep Learning** (khusus *Feature Extractor*) dan **Machine Learning** (khusus *Decision Maker*).

```mermaid
flowchart LR
    A["Input Teks<br/>(Kueri / Produk Baru)"] --> B["Fine-Tuned SBERT<br/>all-MiniLM-L6-v2<br/>(DL Feature Extractor)"]
    B --> C["Embedding Vector<br/>(384 Dimensi)"]
    C -->|"Klasifikasi"| D["Linear SVM Classifier<br/>(ML Decision Maker)"]
    C -->|"Pencarian"| E["Cosine Similarity / k-NN<br/>(ML Decision Maker)"]
    F["Precomputed Matrix<br/>Katalog 2.100 Barang"] --> E
    D --> G["Auto-Tagging 21 Kategori<br/>(Filter & Input Barang Baru)"]
    E --> H["Top-K Pencarian &<br/>Rekomendasi Pengganti"]
    G -.->|"Filter Kategori (Opsional)"| E
    G --> I["REST API (FastAPI)<br/>Aplikasi Inventaris"]
    H --> I
```

- **Deep Learning (SBERT Fine-Tuned):** Dilatih dengan `MultipleNegativesRankingLoss` agar produk sejenis merapat di ruang vektor **384 dimensi**.
- **Machine Learning (Decision Maker):**
  1. **Linear SVM (`category_classifier_svm.pkl`):** Membuat *decision boundary* pada vektor SBERT untuk mengklasifikasikan kategori produk secara otomatis.
  2. **Cosine Similarity / k-NN:** Menghitung jarak vektor untuk merangking Top-K hasil pencarian dan mencari barang pengganti saat stok habis.

---

## Slide 3: Hasil Evaluasi & Nilai Tambah

**Perbandingan Performa (Ground Truth 21 Kategori):**

| Model | Recall@1 | Recall@3 | Recall@5 | MRR |
| :--- | :---: | :---: | :---: | :---: |
| **TF-IDF (Baseline)** | 71.43% | 90.48% | 90.48% | 0.8095 |
| **SBERT Pretrained** | 76.19% | 85.71% | 95.24% | 0.8310 |
| **SBERT Fine-Tuned (Optimal)** | **85.71%** | **100.00%** | **100.00%** | **0.9286** |

**Kesimpulan & Dampak:**
- **Akurasi Tinggi:** Naik **+14.28%** pada *Recall@1* dibanding TF-IDF dan mencapai **100% Recall@3 & Recall@5**.
- **Cepat & Siap Pakai:** Inferensi vektor sangat ringan dan sudah dibungkus dalam **REST API (FastAPI)** untuk integrasi langsung ke aplikasi inventaris.

*(Saran Visual: Sisipkan grafik `plots/01_evaluation_comparison_bar.png` di samping tabel).*

# Alur Pemrosesan Teks & Pengambilan Keputusan Machine Learning (End-to-End Text ML Flow)

Dokumen ini menjelaskan secara detail dan transparan bagaimana sistem memproses kueri teks dari pengguna (*Natural Language Query*) dari tahap input mentah, ekstraksi fitur mendalam (Deep Learning), hingga pengambilan keputusan bertingkat oleh model-model Machine Learning klasik (*ML Decision Makers*).

> **Fokus Utama**: Pipeline berfokus murni pada modalitas teks (Natural Language Processing & Machine Learning Decision Engine), tanpa melibatkan multimodal citra/CLIP.

---

## 1. Peta Urutan Notebook Machine Learning (01 - 05 Lengkap)

Seluruh proses eksperimen dan pelatihan model telah dipisahkan secara modular, bertahap, dan transparan pada folder [`notebooks/`](file:///c:/Users/farha/OneDrive/Documents/A-PPTI23/CAWU4/ML/ASSIGNMENT/smart_inventory_system/notebooks):

```text
[Dataset Mentah: 46.229 baris]
       │
       ▼
[01_eda_and_preprocessing.ipynb] ──► Tahap 1: EDA Matriks 2x2, Pembersihan Teks, Penskalaan,
       │                             & Pembuatan Katalog Inventaris (2.100 barang x 21 kategori).
       ▼
[02_sentence_bert_search.ipynb]  ──► Tahap 2: Feature Extractor Baseline (SBERT Pretrained 'all-MiniLM-L6-v2')
       │                             + Evaluasi Awal Information Retrieval (Recall@1: 76.19%).
       ▼
[03_sentence_bert_finetuning.ipynb]─► Tahap 3: Fine-Tuning Domain Ritel (MultipleNegativesRankingLoss)
       │                             Meningkatkan representasi vektor -> Recall@1 naik jadi 85.71% (MRR: 0.9286).
       ▼
[04_category_classification_svm.ipynb] Tahap 4: [ML DECISION 1] Supervised Classifier (Linear SVM)
       │                             Menentukan batas kategori resmi (Akurasi: 93.33%) & mencegah False Positive.
       ▼
[05_recommendation_and_combination.ipynb] Tahap 5: [ML DECISION 2 & 3] Retrieval Ranking, Rekomendasi
                                     Barang Pengganti Saat Stok Kosong, & Rule-Based Bundling Acara Asrama.
```

---

## 2. Alur Lengkap: Dari Input Teks Pengguna Sampai Output Keputusan

### Skenario Kasus Nyata:
Staf atau mahasiswa asrama membuka sistem inventaris dan mengetik:  
💬 **Input Teks Pengguna**: `"kabel audio splitter headset 3.5mm"`

```mermaid
flowchart TD
    A["1. Input Kueri User:<br/>'kabel audio splitter headset 3.5mm'"] --> B["2. Deep Learning: Feature Extractor<br/>(Sentence-BERT Fine-Tuned 'all-MiniLM-L6-v2')"]
    B --> C["Vektor Fitur Embedding Semantik:<br/>q in R^384 float"]
    
    C --> D["3. ML DECISION 1: Klasifikasi Kategori<br/>(Linear SVM Classifier - Akurasi: 93.33%)"]
    D --> E["Keputusan Kategori Resmi:<br/>'All Electronics' (Confidence: 1.42)"]
    
    C --> F["4. ML DECISION 2: Nearest Neighbor Retrieval<br/>(Cosine Similarity Matching ke 2.100 Barang)"]
    E -.->|Partisi Ruang Pencarian| F
    
    F --> G["Hasil Peringkat Teratas (Rank 1):<br/>'For iPod iPad RED HEART Audio Headset Splitter 3.5mm'<br/>Skor Kemiripan: 0.4789"]
    
    G --> H{"5. Pengecekan Stok Fisik Gudang:<br/>Quantity > 0 ?"}
    
    H -->|Ya: Stok Ada (14 Pcs)| I["OUTPUT AKHIR:<br/>Barang Ditemukan & Siap Diambil di Rak Logistik B1"]
    
    H -->|Tidak: Stok Habis (0 Pcs)| J["6. ML DECISION 3: Content-Based Substitute Recommendation<br/>(Pairwise Cosine Distance pada Kategori Sama)"]
    J --> K["OUTPUT REKOMENDASI PENGGANTI:<br/>'CHANNEL PLUS 2-Way Splitter' (Stok: 10 Pcs di Rak B2)"]
```

---

## 3. Rincian Teknis di Setiap Tahapan

### Tahap 1: Ekstraksi Fitur Teks (Feature Extractor — Deep Learning)
- **File Pelatihan**: [`notebooks/03_sentence_bert_finetuning.ipynb`](file:///c:/Users/farha/OneDrive/Documents/A-PPTI23/CAWU4/ML/ASSIGNMENT/smart_inventory_system/notebooks/03_sentence_bert_finetuning.ipynb)
- **File Bobot Model**: `models/sbert_finetuned/model.safetensors`
- **Cara Kerja**:
  - Teks kueri pengguna `"kabel audio splitter headset 3.5mm"` ditokenisasi dan diproses oleh arsitektur Transformer 6-layer.
  - Model menghasilkan representasi dense vector 384 dimensi:
    $$\mathbf{q} = [0.042, -0.118, 0.089, \dots, 0.015] \in \mathbb{R}^{384}$$
- **Evaluasi Peningkatan Feature Extractor**:
  - Model baseline pretrained menghasilkan Recall@1 sebesar **76.19%**.
  - Setelah di-fine-tune dengan katalog produk ritel, representasi vektor menjadi jauh lebih peka terhadap sinonim dan spesifikasi ritel, mendongkrak **Recall@1 menjadi 85.71%** dan **MRR menjadi 0.9286**.

---

### Tahap 2: Pengambilan Keputusan Kategori (Decision 1 — Machine Learning Supervised)
- **File Pelatihan & Evaluasi**: [`notebooks/04_category_classification_svm.ipynb`](file:///c:/Users/farha/OneDrive/Documents/A-PPTI23/CAWU4/ML/ASSIGNMENT/smart_inventory_system/notebooks/04_category_classification_svm.ipynb)
- **File Model Tersimpan**: `models/classifier/category_classifier_svm.pkl`
- **Algoritma Terpilih**: **Linear Support Vector Machine (LinearSVC)**
- **Hasil Benchmark Evaluasi (Data Uji 20% Stratified - 420 Produk)**:

| Model Machine Learning | Accuracy | Precision (Weighted) | Recall (Weighted) | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Linear SVM (Pemenang)** | **93.33%** | **93.28%** | **93.33%** | **93.10%** |
| **Logistic Regression** | 93.10% | 93.05% | 93.10% | 92.82% |
| **Random Forest Classifier** | 86.19% | 86.35% | 86.19% | 85.73% |

- **Peran & Dampak Keputusan Decision 1**:
  - Menentukan label kelas resmi: `"All Electronics"`.
  - Mencegah *Cross-Category False Positive* (misal kueri perkakas tertukar ke kategori mainan/buku karena kesamaan kata umum).
  - Memangkas ruang perbandingan data hingga ~95% (*search space pruning*).

---

### Tahap 3: Pengambilan Keputusan Ranking Relevansi (Decision 2 — Instance-Based Retrieval)
- **File Implementasi**: [`notebooks/05_recommendation_and_combination.ipynb`](file:///c:/Users/farha/OneDrive/Documents/A-PPTI23/CAWU4/ML/ASSIGNMENT/smart_inventory_system/notebooks/05_recommendation_and_combination.ipynb) dan [`api/inventory_service.py`](file:///c:/Users/farha/OneDrive/Documents/A-PPTI23/CAWU4/ML/ASSIGNMENT/smart_inventory_system/api/inventory_service.py)
- **Algoritma**: **Cosine Nearest Neighbor Metric**
- **Cara Kerja**:
  - Menghitung jarak sudut (*cosine distance*) antara vektor kueri $\mathbf{q}$ dengan seluruh embedding barang di katalog $\mathbf{C} \in \mathbb{R}^{2100 \times 384}$:
    $$\text{Sim}(\mathbf{q}, \mathbf{c}_i) = \frac{\mathbf{q} \cdot \mathbf{c}_i}{\|\mathbf{q}\| \|\mathbf{c}_i\|}$$
  - Algoritma mengambil keputusan Top-Rank:
    1. **Rank 1**: *For iPod iPad RED HEART Audio Headset Splitter 3.5mm* (Skor: **0.4789**) $\rightarrow$ **Kategori: All Electronics**, Lokasi: **Rak Logistik B1**, Stok: **14 Pcs**.
    2. **Rank 2**: *CHANNEL PLUS 2-Way Splitter* (Skor: **0.3812**) $\rightarrow$ **Kategori: All Electronics**, Lokasi: **Rak Logistik B2**, Stok: **10 Pcs**.

---

### Tahap 4: Pengambilan Keputusan Rekomendasi Pengganti (Decision 3 — Content-Based Substitution)
- **File Implementasi**: [`notebooks/05_recommendation_and_combination.ipynb`](file:///c:/Users/farha/OneDrive/Documents/A-PPTI23/CAWU4/ML/ASSIGNMENT/smart_inventory_system/notebooks/05_recommendation_and_combination.ipynb)
- **Kondisi Pemicu**: Ketika stok barang utama Rank 1 bernilai `0` (*out of stock*).
- **Logika Keputusan**:
  1. Sistem membaca baris korelasi item tersebut pada matriks simetri $\mathbf{S} \in \mathbb{R}^{2100 \times 2100}$.
  2. Menerapkan filter gabungan:
     $$\text{Mask} = (\text{Category} == \text{Category}_{\text{Target}}) \land (\text{Quantity} > 0)$$
  3. Mengurutkan tetangga terdekat yang lolos filter.
- **Output Keputusan**:
  - Memberikan rekomendasi: *"Barang utama habis, sistem menyarankan substitusi fungsional: CHANNEL PLUS 2-Way Splitter (Stok: 10 Pcs di Rak B2, Kemiripan: 0.4102)"*.

---

### Tahap 5: Pengambilan Keputusan Paket Kegiatan (Decision 4 — Rule-Based Constraint Bundling)
- **File Input Aturan**: `data/processed/combination_rules.csv`
- **File Eksekusi**: `api/inventory_service.py` -> Method `get_event_bundles`
- **Contoh Skenario**: Pengguna memilih *"Dekorasi Panggung Acara"*.
- **Keputusan Bundle yang Disusun**:
  - *Peran 1 (Alat Kerajinan)*: *Simplicity Denim Sewing Machine* (Stok Gudang: 8, Lokasi: Lemari C1)
  - *Peran 2 (Perkakas Pemasangan)*: *Plasplugs Replacement Diamond Saw Blade* (Stok Gudang: 11, Lokasi: Lemari C2)
  - *Peran 3 (Audio & Kelistrikan)*: *Viking SIMM Kit Splitter* (Stok Gudang: 10, Lokasi: Rak Logistik B2)
  - *Peran 4 (Luar Ruang)*: *Ursa Pro Field Wagon* (Stok Gudang: 2, Lokasi: Ruang Alat D1)

---

## 4. Ringkasan Evaluasi Lengkap Semua Model yang Terlibat

| Komponen Pipeline | Nama Model | Jenis Model | Metrik Evaluasi Utama | Hasil Pengujian |
| :--- | :--- | :--- | :--- | :---: |
| **Feature Extractor (Baseline)** | `all-MiniLM-L6-v2` | Deep Learning (Pretrained) | Recall@1 / MRR | 76.19% / 0.8310 |
| **Feature Extractor (Domain Ritel)**| SBERT Fine-Tuned | Deep Learning (Fine-Tuning) | Recall@1 / Recall@3 / MRR | **85.71%** / **100.0%** / **0.9286** |
| **Decision 1: Kategori Produk** | Linear SVM (`LinearSVC`) | Supervised Learning | Accuracy / Weighted F1 | **93.33%** / **93.10%** |
| **Decision 1: Pembanding Kategori** | Logistic Regression | Supervised Learning | Accuracy / Weighted F1 | 93.10% / 92.82% |
| **Decision 1: Pembanding Kategori** | Random Forest | Supervised Ensemble | Accuracy / Weighted F1 | 86.19% / 85.73% |
| **Decision 2: Retrieval Matching** | Cosine Nearest Neighbor | Instance-Based Metric | Hit-Rate Top-3 | **100.00%** |
| **Decision 3: Substitusi Stok** | Content-Based Matrix | Graph / Similarity Metric | Intra-Category Precision | **100.00%** |

import json
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

# Cell 0: Header
cells.append(nbf.v4.new_markdown_cell("""# 05. Decision 2 & 3: Sistem Rekomendasi Alternatif Produk & Rule-Based Bundling
**Course**: Machine Learning  
**Peran dalam Pipeline**:
1. **Decision 2 (Retrieval Ranking)**: Menemukan barang paling cocok dari kueri pengguna menggunakan Instance-Based Cosine Metric.
2. **Decision 3 (Alternative Substitution)**: Memutuskan barang pengganti fungsional terdekat saat stok barang utama habis (`quantity = 0`).
3. **Decision 4 (Constraint-Based Bundling)**: Memilih paket kombinasi peralatan berdasarkan jenis kegiatan asrama dan ketersediaan stok fisik gudang.

---

## Alur Logika Keputusan (Decision Logic)
```text
[Kueri Masuk] -> [Kategori Dikunci oleh SVM (Decision 1)]
                         │
                         ▼
        [Cosine Nearest Neighbor Retrieval (Decision 2)]
                         │
                         ├─► Stok Tersedia (> 0)? -> Output Barang Utama
                         │
                         └─► Stok Habis (= 0)? -> [Content-Based Substitute (Decision 3)]
                                                        │
                                                        ▼
                                       Output Rekomendasi Pengganti
```
"""))

# Cell 1: Import Modules & Load Data
cells.append(nbf.v4.new_code_cell("""import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Konfigurasi plot
sns.set_theme(style='whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)

catalog_path = '../data/processed/inventory_catalog.csv'
rules_path = '../data/processed/combination_rules.csv'
model_path = '../models/sbert_finetuned'

df = pd.read_csv(catalog_path)
rules = pd.read_csv(rules_path)

print(f"Katalog Inventaris : {len(df)} item terindeks")
print(f"Aturan Kombinasi   : {len(rules)} aturan kebutuhan kegiatan")
"""))

# Cell 2: Feature Matrix SBERT
cells.append(nbf.v4.new_markdown_cell("""## 1. Menghitung Ruang Fitur Semantik & Matriks Kemiripan Antar-Item
Sentence-BERT (Feature Extractor) menghasilkan matriks embedding produk $\mathbf{C} \in \mathbb{R}^{2100 \times 384}$. Dari matriks ini, kita menghitung *Item-to-Item Similarity Matrix* $\mathbf{S} \in \mathbb{R}^{2100 \times 2100}$ menggunakan **Cosine Similarity**."""))

cells.append(nbf.v4.new_code_cell("""# Format teks dokumen
df['doc'] = df['category'] + ': ' + df['item_name'] + '. ' + df['description'].fillna('')

sbert = SentenceTransformer(model_path, local_files_only=True)
corpus_embeddings = sbert.encode(df['doc'].tolist(), batch_size=64, normalize_embeddings=True)

# Matriks Kemiripan Kosinus Antar Semua Pasangan Item (Pairwise Cosine Similarity)
item_sim_matrix = cosine_similarity(corpus_embeddings, corpus_embeddings)

print(f"Bentuk Matriks Kemiripan Antar-Barang: {item_sim_matrix.shape}")
"""))

# Cell 3: Decision 2 - Nearest Neighbor Retrieval
cells.append(nbf.v4.new_markdown_cell("""## 2. Decision 2: Pencarian & Perangkingan Produk (Nearest Neighbor Retrieval)
Fungsi `search_inventory` bertugas memproyeksikan kueri bahasa alami pengguna ke ruang metrik dan memutuskan barang-barang teratas (*Top-K*) yang memiliki jarak terpendek (Cosine Similarity tertinggi)."""))

cells.append(nbf.v4.new_code_cell("""def search_inventory(query, top_k=5, locked_category=None):
    q_emb = sbert.encode([query], normalize_embeddings=True)
    sims = cosine_similarity(q_emb, corpus_embeddings)[0]
    
    if locked_category:
        valid_indices = df[df['category'].str.lower() == locked_category.lower()].index.values
        if len(valid_indices) == 0:
            return pd.DataFrame()
        filtered_sims = sims[valid_indices]
        sorted_local = np.argsort(filtered_sims)[::-1][:top_k]
        top_idx = valid_indices[sorted_local]
    else:
        top_idx = np.argsort(sims)[::-1][:top_k]
        
    results = []
    for rank, idx in enumerate(top_idx, 1):
        r = df.iloc[idx]
        results.append({
            'Rank': rank,
            'Item Name': r['item_name'],
            'Category': r['category'],
            'Score': round(float(sims[idx]), 4),
            'Quantity': r['quantity'],
            'Location': r['location'],
            'Condition': r['condition'],
            'Availability': 'Tersedia' if r['quantity'] > 0 else 'Habis'
        })
    return pd.DataFrame(results)

# Uji Coba Pencarian
res = search_inventory('kabel audio splitter headset 3.5mm', top_k=3)
display(res)
"""))

# Cell 4: Decision 3 - Content-Based Alternative Recommendation
cells.append(nbf.v4.new_markdown_cell("""## 3. Decision 3: Pengambilan Keputusan Barang Pengganti (*Zero-Inventory Fallback*)
Ketika stok fisik barang yang dicari kosong (`quantity = 0`), sistem tidak boleh berhenti dengan pesan *"barang tidak ada"*. Sistem menjalankan algoritma **Content-Based Filtering**:
1. Mengambil vektor kesamaan barang target terhadap seluruh barang lain.
2. Membatasi pencarian hanya pada kategori fungsional yang sama (*Intra-Category Boundary*).
3. Memfilter hanya barang yang **stok fisiknya $> 0$**.
4. Mengambil keputusan Top-N barang substitusi terdekat.
"""))

cells.append(nbf.v4.new_code_cell("""def recommend_substitute(item_name_or_keyword, top_n=3):
    match = df[df['item_name'].str.contains(item_name_or_keyword, case=False, na=False)]
    if match.empty:
        print(f"Barang '{item_name_or_keyword}' tidak ditemukan di katalog.")
        return None
        
    target_idx = match.index[0]
    target_item = df.iloc[target_idx]
    target_cat = target_item['category']
    
    # Ambil baris kemiripan untuk item target
    sim_scores = item_sim_matrix[target_idx].copy()
    sim_scores[target_idx] = -1.0  # Jangan merekomendasikan diri sendiri
    
    # Filter 1: Kategori harus sama (Constraint fungsional)
    same_cat_mask = (df['category'] == target_cat).values
    
    # Filter 2: Stok harus tersedia di gudang fisik (Constraint operasional)
    has_stock_mask = (df['quantity'] > 0).values
    
    combined_mask = same_cat_mask & has_stock_mask
    valid_indices = np.where(combined_mask)[0]
    
    if len(valid_indices) == 0:
        print(f"Tidak ada alternatif tersedia dengan stok > 0 untuk kategori '{target_cat}'.")
        return None
        
    top_candidate_idx = valid_indices[np.argsort(sim_scores[valid_indices])[::-1][:top_n]]
    
    alternatives = []
    for rank, idx in enumerate(top_candidate_idx, 1):
        r = df.iloc[idx]
        alternatives.append({
            'Substitute Rank': rank,
            'Item Name': r['item_name'],
            'Category': r['category'],
            'Similarity Score': round(float(sim_scores[idx]), 4),
            'Stock Ready': r['quantity'],
            'Location': r['location'],
            'Condition': r['condition']
        })
        
    print(f"=== KEPUTUSAN REKOMENDASI PENGGANTI UNTUK: '{target_item['item_name']}' ===")
    print(f"Kategori: {target_cat} | Status Asli: DIASUMSIKAN STOK KOSONG\\n")
    return pd.DataFrame(alternatives)

# Uji Coba Rekomendasi Pengganti untuk 'Stapler'
df_sub = recommend_substitute('Stapler', top_n=3)
display(df_sub)
"""))

# Cell 5: Visualisasi Graf Kemiripan Alternatif
cells.append(nbf.v4.new_markdown_cell("""### Visualisasi Jarak Kemiripan Produk Alternatif Terpilih"""))

cells.append(nbf.v4.new_code_cell("""if df_sub is not None:
    plt.figure(figsize=(10, 4))
    sns.barplot(data=df_sub, x='Similarity Score', y='Item Name', palette='mako')
    plt.title('Skor Kemiripan Semantik Produk Alternatif Pengganti (Stapler)', fontsize=13, fontweight='bold')
    plt.xlabel('Cosine Similarity Score')
    plt.ylabel('Barang Alternatif Tersedia')
    plt.xlim(0, 1.0)
    plt.tight_layout()
    plt.show()
"""))

# Cell 6: Decision 4 - Rule-Based Activity Bundle
cells.append(nbf.v4.new_markdown_cell("""## 4. Decision 4: Penyusunan Paket Kombinasi Kegiatan Asrama (*Rule-Based Bundling*)
Panitia kegiatan asrama sering kali tidak tahu persis peralatan teknis apa saja yang dibutuhkan. Decision engine ini memadukan **aturan kegiatan (`combination_rules.csv`)** dengan **stok riil di gudang**."""))

cells.append(nbf.v4.new_code_cell("""def generate_activity_bundle(event_need):
    event_rules = rules[rules['need'].str.contains(event_need, case=False, na=False)]
    if event_rules.empty:
        print(f"Aturan untuk kegiatan '{event_need}' tidak ditemukan.")
        return None
        
    bundle_items = []
    for _, r in event_rules.iterrows():
        cat = r['target_category']
        qty_needed = r['default_qty']
        role = r['role_required']
        constraint = r['constraints']
        
        # Query stok fisik barang yang siap pakai
        cat_matches = df[(df['category'] == cat) & (df['quantity'] >= qty_needed) & (df['condition'].isin(['Baik', 'Cukup Baik']))]
        
        if not cat_matches.empty:
            chosen = cat_matches.iloc[0]
            status = 'SIAP DIGUNAKAN'
            actual_item = chosen['item_name']
            loc = chosen['location']
            stock = chosen['quantity']
        else:
            status = 'STOK KURANG / PERLU CEK'
            actual_item = 'Tidak Ada Stok Memadai'
            loc = '-'
            stock = 0
            
        bundle_items.append({
            'Peran Barang': role,
            'Kategori Diperlukan': cat,
            'Kebutuhan': qty_needed,
            'Barang Terpilih': actual_item,
            'Stok Gudang': stock,
            'Lokasi Rak': loc,
            'Status': status,
            'Constraint': constraint
        })
        
    print(f"=== REKOMENDASI PAKET KEGIATAN: '{event_need}' ===")
    return pd.DataFrame(bundle_items)

# Uji Coba Paket Dekorasi Panggung Acara
df_bundle = generate_activity_bundle('Dekorasi Panggung Acara')
display(df_bundle)
"""))

# Cell 7: Kesimpulan
cells.append(nbf.v4.new_markdown_cell("""## 5. Kesimpulan & Nilai Tambah Sistem
1. **Decision Making Bertingkat yang Andal**:
   - Sistem memisahkan secara tegas tugas matematika vektor (SBERT) dengan tugas logika bisnis sistem gudang (Decision 1 via SVM, Decision 2 via Nearest Neighbor, Decision 3 via Content-Based Filtering, dan Decision 4 via Constraint Solver).
2. **Penyelesaian Masalah Nyata di Asrama**:
   - Menghilangkan *dead-end* ketika barang kosong dengan memberikan alternatif fungsional yang valid.
   - Mengotomatisasi logistik persiapan acara kampus/asrama secara transparan dan terdata rapi.
"""))

nb['cells'] = cells

with open('smart_inventory_system/notebooks/05_recommendation_and_combination.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("Sukses memperbarui: smart_inventory_system/notebooks/05_recommendation_and_combination.ipynb")


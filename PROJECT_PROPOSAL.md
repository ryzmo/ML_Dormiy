# Project Proposal (Checkpoint): Smart Inventory System

**Submission:** Week 6 (1–2 Pages)  
**Project Title:** Smart Inventory System Using Fine-Tuned Sentence-BERT and Machine Learning Decision Models  

---

## 1. Project Title and Problem Statement

### Project Title
**Smart Inventory System: Semantic Product Search, Automatic Category Classification, and Substitute Recommendation**

### Problem Statement
Conventional dormitory and office inventory management systems rely on exact keyword matching (e.g., SQL `LIKE` queries or basic lexical overlap). In practice, this creates three operational bottlenecks:

1. **Vocabulary Mismatch in Natural-Language Search:** Staff and residents frequently search using everyday descriptions, synonyms, or functional intent (e.g., *"kabel charger smartphone"* or *"audio splitter headset 3.5mm"*) rather than exact SKU titles in the database, causing zero-result or irrelevant responses.
2. **Manual Overhead Across Large Multi-Category Catalogs:** Across thousands of inventory items spanning dozens of categories, manually browsing catalogs or tagging newly added items is time-consuming and prone to cross-category misplacement.
3. **Lack of Automated Out-of-Stock Substitution and Event Bundling:** When a requested item has zero remaining stock (`quantity = 0`), users must manually locate functionally equivalent alternatives, and event organizers lack an automated way to assemble standard equipment packages under stock constraints.

To address these issues, this project proposes an AI-assisted inventory engine that strictly separates **Deep Learning as a Feature Extractor** (converting text into dense semantic embeddings) from **Classical Machine Learning as the Decision Maker** (performing category classification, nearest-neighbor ranking, substitute filtering, and rule-based bundling).

---

## 2. Dataset Source and Description

- **Primary Source:** Kaggle [*Retail Products Classification*](https://www.kaggle.com/competitions/retail-products-classification) competition dataset (`data/retail_products_preprocessed.csv`, containing 46,229 preprocessed retail product records).
- **Curated Inventory Catalog (`data/processed/inventory_catalog.csv`):** A balanced subset of **2,100 inventory items** distributed evenly across **21 categories** (100 items per category), enriched with operational warehouse attributes across 14 columns:
  - *Textual attributes:* `item_name`, `category`, `description`, `function`, `tags`
  - *Operational metadata:* `item_id`, `condition`, `quantity`, `unit`, `location`, `dimensions`, `availability`, `image_path`, `last_updated`
  - For text encoding, a unified document field is constructed as: `doc = category + ": " + item_name + ". " + description`.
- **Fine-Tuning & Evaluation Data:**
  - **Contrastive Training Pairs:** 499 `(anchor, positive)` query-to-product text pairs constructed from the retail catalog (max sequence length: 256 tokens).
  - **Evaluation Ground Truth (`data/evaluation/ground_truth_queries.csv`):** 21 realistic test queries (1 representative query per category) paired with target `positive_item` labels.
  - **Event Bundling Rules (`data/processed/combination_rules.csv`):** 13 constraint rules covering 4 recurring operational/dormitory needs (*Dekorasi Panggung Acara*, *Operasional Kantor & Kesekretariatan*, *Kegiatan Olahraga & Outdoor Asrama*, and *Perbaikan & Maintenance Fasilitas*).

---

## 3. Selected ML Methods and Baseline

The system adopts a modular two-stage pipeline separating feature representation from decision logic:

### Baselines
1. **Search / Retrieval Baseline (TF-IDF + Cosine Similarity):** Sparse bag-of-words TF-IDF vectorization paired with cosine nearest-neighbor ranking to benchmark the limitations of lexical keyword matching.
2. **Classification Baseline (Logistic Regression):** A Logistic Regression classifier trained on 384-dimensional SBERT embeddings using an 80/20 stratified split (420 test items across 21 categories) as a benchmark for category prediction.

### Selected Proposed Methods
1. **Domain-Adapted Feature Extractor (Fine-Tuned Sentence-BERT):**  
   `all-MiniLM-L6-v2` fine-tuned on the 499 retail `(anchor, positive)` pairs using `MultipleNegativesRankingLoss` (in-batch negatives, cosine similarity scale = 20.0, 2 epochs, batch size = 16, AdamW with learning rate `2e-5` and 10% warmup) to pull semantically equivalent queries and products closer in 384D space.
2. **ML Decision Maker 1 — Automatic Category Classifier (`LinearSVC`):**  
   A **Linear Support Vector Machine (SVM)** trained on SBERT embeddings to classify queries and newly registered items into the 21 official inventory categories, enabling search-space pruning and preventing cross-category false positives.
3. **ML Decision Maker 2 — Semantic Retrieval & Substitute Recommendation:**  
   **Cosine Nearest Neighbor (`cosine_similarity`)** over the precomputed $2{,}100 \times 384$ catalog matrix for Top-$K$ semantic search, combined with a **pairwise similarity matrix ($2{,}100 \times 2{,}100$)** filtered by matching category and positive stock (`quantity > 0`) to recommend substitutes when a target item is out of stock.
4. **ML Decision Maker 3 — Rule-Based Event Bundle Solver:**  
   A constraint-aware rule engine matching event needs from `combination_rules.csv` against available warehouse inventory.

---

## 4. Planned Evaluation Metrics

- **Search & Ranking (21 test queries):**
  - **Recall@K (K = 1, 3, 5):** Checks whether the right item appears in the top 1, 3, or 5 search results.
  - **Mean Reciprocal Rank (MRR):** Measures how high the right item ranks on average (closer to 1.0 means better ranking).
- **Category Classification (420 test items):**
  - **Accuracy:** Percentage of items predicted into the correct category.
  - **F1-Score (with Precision & Recall):** Measures overall prediction balance across all 21 categories.

---

## 5. Deployment and User Testing Plan

### Deployment Architecture
- **Core Python Engine (`api/inventory_service.py`):** Encapsulates `InventoryEngine`, loading the offline fine-tuned SBERT model (`models/sbert_finetuned/`), precomputing catalog embeddings, and exposing `search()`, `recommend_alternatives()`, and `get_event_bundles()`.
- **REST API Microservice (`api/server.py`):** Built with **FastAPI** and **Uvicorn** (`http://localhost:8000/docs` Swagger UI) providing four endpoints:
  - `GET /api/health` — service health, catalog size, and loaded model verification.
  - `POST /api/search` — semantic search with optional category filtering (`query`, `top_k`, `category`).
  - `POST /api/recommend` — substitute item recommendation (`item_name_or_id`, `top_n`).
  - `GET /api/bundles` — event-based equipment bundle lookup (`event_type`).
- **Interactive CLI Prototype (`demo_system.py`):** Standalone terminal demo for rapid offline verification prior to frontend/backend integration.

### User Testing Plan
1. **Functional & API Integration Testing:** Validate response latency, edge cases (empty queries, unknown item IDs returning HTTP 400/404), and schema consistency via FastAPI Swagger UI and automated test requests.
2. **Task-Based User Acceptance Testing (UAT):** Recruit target end-users (dormitory/office staff and student committee members) to complete realistic scenarios: (a) locating items using free-form natural-language descriptions, (b) selecting a substitute when an item has zero stock, and (c) generating an event bundle.
3. **Usability & Relevance Feedback:** Measure task completion time and top-3 perceived relevance compared against manual keyword lookup, and collect qualitative feedback via a short post-test Likert questionnaire to guide post-checkpoint refinements.

---

## 6. References

1. Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 3982–3992. https://arxiv.org/abs/1908.10084
2. Wang, W., Wei, F., Dong, L., Bao, H., Yang, N., & Zhou, M. (2020). MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers. *Advances in Neural Information Processing Systems (NeurIPS)*, 33, 5776–5788. https://arxiv.org/abs/2002.10957
3. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html
4. Kaggle. (2021). *Retail Products Classification* [Dataset]. https://www.kaggle.com/competitions/retail-products-classification

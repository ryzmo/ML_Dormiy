"""
FastAPI Server Wrapper - Siap Diintegrasikan ke Backend / Microservice
Endpoint:
- GET  /            (UI Retro Dormiy untuk Uji Coba Model)
- GET  /api/health
- GET  /api/categories
- POST /api/search
- POST /api/classify
- POST /api/recommend
- POST /api/suggestions
- GET  /api/bundles
"""

import html
import json
import os
import re
import urllib.parse
import urllib.request
from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional

try:
    from inventory_service import InventoryEngine
except ImportError:
    from api.inventory_service import InventoryEngine

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
UI_PATH = os.path.join(ROOT_DIR, "index.html")
ASSETS_DIR = os.path.join(ROOT_DIR, "assets")

ID_TO_EN_DICTIONARY = {
    "kabel": "cable",
    "colokan": "plug",
    "stopkontak": "power strip",
    "kabel rol": "extension cord",
    "kabel perpanjangan": "extension cord",
    "proyektor": "projector",
    "layar": "screen",
    "mikrofon": "microphone",
    "speaker": "speaker",
    "headset": "headset",
    "earphone": "earbuds",
    "headphone": "headphones",
    "splitter audio": "audio splitter",
    "pembagi audio": "audio splitter",
    "mouse": "mouse",
    "keyboard": "keyboard",
    "cas": "charger",
    "casan": "charger",
    "adaptor": "adapter",
    "baterai": "battery",
    "lampu": "lamp",
    "lampu tidur": "night light",
    "bohlam": "light bulb",
    "kipas": "fan",
    "kipas angin": "electric fan",
    "sapu": "broom",
    "pel": "mop",
    "ember": "bucket",
    "tempat sampah": "trash can",
    "deterjen": "detergent",
    "sabun": "soap",
    "spons": "sponge",
    "wajan": "frying pan",
    "panci": "pot",
    "kompor": "stove",
    "penanak nasi": "rice cooker",
    "sendok": "spoon",
    "garpu": "fork",
    "piring": "plate",
    "gelas": "glass",
    "kulkas": "refrigerator",
    "kasur": "mattress",
    "bantal": "pillow",
    "sprei": "bed sheet",
    "selimut": "blanket",
    "gantungan baju": "clothes hanger",
    "setrika": "clothes iron",
    "bola": "ball",
    "raket": "racket",
    "buku": "book",
    "pulpen": "pen",
    "pensil": "pencil",
    "kertas": "paper",
    "gunting": "scissors",
    "lakban": "tape",
    "lem": "glue",
    "obeng": "screwdriver",
    "baut": "screw",
    "palu": "hammer",
    "bor": "drill",
    "popok": "diapers",
    "bayi": "baby",
    "karton": "cardboard box",
    "kardus": "cardboard box",
}

def translate_to_english(text: str) -> str:
    clean_text = text.strip()
    if not clean_text:
        return clean_text

    try:
        url = (
            "https://translate.googleapis.com/translate_a/single"
            f"?client=gtx&sl=id&tl=en&dt=t&q={urllib.parse.quote(clean_text)}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, list) and data and isinstance(data[0], list):
                translated = "".join(seg[0] for seg in data[0] if seg and seg[0]).strip()
                if translated:
                    return translated
    except Exception:
        pass

    fallback = clean_text.lower()
    for id_word, en_word in sorted(ID_TO_EN_DICTIONARY.items(), key=lambda x: -len(x[0])):
        fallback = re.sub(rf"\b{re.escape(id_word)}\b", en_word, fallback, flags=re.IGNORECASE)
    return fallback

app = FastAPI(
    title="AI Smart Inventory Service API",
    description="Microservice untuk Pencarian Semantik, Klasifikasi Kategori, Rekomendasi Barang, dan Bundling Kegiatan Asrama.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if os.path.isdir(ASSETS_DIR):
    app.mount("/assets", StaticFiles(directory=ASSETS_DIR), name="assets")

# Inisialisasi engine singleton
engine = InventoryEngine()

class SearchRequest(BaseModel):
    query: str
    top_k: Optional[int] = 5
    category: Optional[str] = None
    auto_filter_svm: Optional[bool] = False
    simulate_out_of_stock: Optional[bool] = False
    include_suggestions: Optional[bool] = False
    min_score: Optional[float] = 0.40

class ClassifyRequest(BaseModel):
    text: str
    top_k: Optional[int] = 3

class RecommendRequest(BaseModel):
    item_name_or_id: str
    top_n: Optional[int] = 3

class SuggestionRequest(BaseModel):
    query: str
    top_n: Optional[int] = 3

@app.get("/", include_in_schema=False)
def serve_ui():
    if os.path.exists(UI_PATH):
        return FileResponse(UI_PATH)
    raise HTTPException(status_code=404, detail="index.html tidak ditemukan")

@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "service": "AI Smart Inventory Service",
        "catalog_size": len(engine.df),
        "categories_count": len(engine.get_categories()),
        "model_loaded": engine.model_path,
        "classifier_loaded": engine.classifier is not None
    }

@app.get("/api/categories")
def list_categories():
    return {"categories": engine.get_categories()}

@app.post("/api/classify")
def classify_text(req: ClassifyRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Teks input tidak boleh kosong")
    if engine.classifier is None:
        raise HTTPException(status_code=503, detail="Model classifier SVM belum tersedia")
    return engine.classify_category(text=req.text, top_k=req.top_k or 3)

@app.post("/api/search")
def search_items(req: SearchRequest):
    original_query = req.query.strip()
    if not original_query:
        raise HTTPException(status_code=400, detail="Query pencarian tidak boleh kosong")

    english_query = translate_to_english(original_query)
    selected_category = req.category
    predicted_category = None
    if engine.classifier is not None:
        cls_res = engine.classify_category(english_query)
        predicted_category = cls_res["predicted_category"]
        if req.auto_filter_svm and (not selected_category or selected_category.lower() == "all"):
            selected_category = predicted_category

    min_score = req.min_score if req.min_score is not None else 0.40
    results = engine.search(
        query=english_query,
        top_k=req.top_k or 5,
        category=selected_category,
        min_score=min_score
    )

    if req.simulate_out_of_stock:
        results = [{**r, "quantity": 0, "availability": False} for r in results]

    all_out_of_stock = len(results) > 0 and all(r["quantity"] <= 0 for r in results)

    suggestions = None
    if all_out_of_stock or req.include_suggestions:
        suggestions = engine.get_smart_suggestions(query=english_query, top_n=3)

    return {
        "query": english_query,
        "original_query": original_query,
        "translated_query": english_query,
        "applied_category": selected_category,
        "predicted_category": predicted_category,
        "not_found": len(results) == 0,
        "total_results": len(results),
        "results": results,
        "suggestions": suggestions
    }

@app.post("/api/suggestions")
def get_suggestions(req: SuggestionRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query tidak boleh kosong")
    english_query = translate_to_english(req.query.strip())
    return engine.get_smart_suggestions(query=english_query, top_n=req.top_n or 3)

@app.post("/api/recommend")
def get_recommendations(req: RecommendRequest):
    rec = engine.recommend_alternatives(item_name_or_id=req.item_name_or_id, top_n=req.top_n)
    if not rec["target_item"]:
        raise HTTPException(status_code=404, detail=f"Item '{req.item_name_or_id}' tidak ditemukan di katalog")
    return rec

@app.get("/api/bundles")
def get_bundles(event_type: Optional[str] = Query(None, description="Jenis kegiatan, misal: Dekorasi Panggung")):
    bundles = engine.get_event_bundles(event_type=event_type)
    return {
        "total_bundles": len(bundles),
        "bundles": bundles
    }

@app.get("/api/item-image/{item_id}", include_in_schema=False)
def get_item_image(item_id: str):
    safe_id = re.sub(r"[^A-Za-z0-9_-]", "", item_id)
    jpg_path = os.path.join(ASSETS_DIR, "inventory", "products", f"{safe_id}.jpg")
    if os.path.exists(jpg_path):
        return FileResponse(jpg_path, media_type="image/jpeg")

    match = engine.df[engine.df["item_id"] == item_id]
    category = str(match.iloc[0]["category"]) if not match.empty else "Inventory"
    short_cat = html.escape((category[:14] + "..") if len(category) > 16 else category)
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="128" height="128" viewBox="0 0 128 128">
  <rect width="128" height="128" fill="#F1FAFB"/>
  <rect x="4" y="4" width="120" height="120" fill="#EFF6FF" stroke="#1B2D51" stroke-width="4"/>
  <rect x="34" y="28" width="60" height="50" fill="#7EA6F4" stroke="#1B2D51" stroke-width="4"/>
  <path d="M34 42 L94 42 M64 28 L64 78" stroke="#1B2D51" stroke-width="4"/>
  <rect x="12" y="88" width="104" height="24" fill="#4A4DE7" stroke="#1B2D51" stroke-width="3"/>
  <text x="64" y="104" text-anchor="middle" font-family="monospace" font-size="10" font-weight="bold" fill="#FFFFFF">{short_cat}</text>
</svg>"""
    return Response(content=svg, media_type="image/svg+xml")

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)


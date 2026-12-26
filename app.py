import io
import requests
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import torch
import open_clip

BASE_URL = "https://huggingface.co/spaces/alaa-scarpella/scarpella-visual-search/resolve/main"
ITEMS_URL = f"{BASE_URL}/scarpella_items.json"
EMB_URL = f"{BASE_URL}/scarpella_embeddings.npy"

app = FastAPI(title="Scarpella CLIP Visual Search")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://scarpella.com.co", "https://scarpella.net", "*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

device = "cuda" if torch.cuda.is_available() else "cpu"
model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai", device=device)
model.eval()

items = []
embeddings = None

def load_index():
    global items, embeddings
    items_resp = requests.get(ITEMS_URL, timeout=60)
    items_resp.raise_for_status()
    raw_items = items_resp.json()
    items = raw_items if isinstance(raw_items, list) else raw_items.get("items", [])

    emb_resp = requests.get(EMB_URL, timeout=120)
    emb_resp.raise_for_status()
    arr = np.load(io.BytesIO(emb_resp.content)).astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-8
    embeddings = arr / norms

@app.on_event("startup")
def startup_event():
    load_index()

@app.post("/reload")
def reload_index():
    load_index()
    return {"status": "ok", "count": len(items)}

@app.post("/search")
async def search_by_image(file: UploadFile = File(...), top_k: int = 12):
    content = await file.read()
    img = Image.open(io.BytesIO(content)).convert("RGB")
    tensor = preprocess(img).unsqueeze(0).to(device)

    with torch.no_grad():
        feat = model.encode_image(tensor)
        feat = feat / (feat.norm(dim=-1, keepdim=True) + 1e-8)
        q = feat.cpu().numpy()[0].astype(np.float32)

    scores = embeddings @ q
    order = np.argsort(-scores)

    seen_urls = set()
    results = []
    for idx in order:
        it = items[int(idx)]
        url = it.get("url") or it.get("link") or "#"
        if url in seen_urls:
            continue
        seen_urls.add(url)
        results.append({
            "title": it.get("title") or it.get("name") or "Scarpella",
            "image": it.get("image") or it.get("img") or it.get("src") or "",
            "url": url,
            "score": float(scores[int(idx)]),
        })
        if len(results) >= top_k:
            break

    return {"results": results}

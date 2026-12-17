"""
API deteksi karat daun kopi robusta (lokal).
Jalankan:  uvicorn main:app --host 0.0.0.0 --port 8000
Taruh rust_model.keras, class_names.json, model_meta.json di folder ini.
"""
import io
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps

BASE = Path(__file__).parent
MODEL_PATH = BASE / "model/rust_model.keras"
print(f"Loading model dari {MODEL_PATH} ...")

if not MODEL_PATH.exists():
    raise SystemExit("rust_model.keras tidak ditemukan. Salin hasil training ke folder backend/.")

model = tf.keras.models.load_model(MODEL_PATH)
CLASSES = json.loads((BASE / "model/class_names.json").read_text())
meta_file = BASE / "model/model_meta.json"
IMG_SIZE = tuple(json.loads(meta_file.read_text())["img_size"]) if meta_file.exists() else (224, 224)

MAX_BYTES = 10 * 1024 * 1024        # 10 MB
LOW_CONFIDENCE = 0.60               # di bawah ini hasil dianggap kurang yakin

app = FastAPI(title="Coffee Leaf Rust API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
def health():
    return {"status": "ok", "classes": CLASSES, "img_size": IMG_SIZE}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    raw = await file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Ukuran gambar maksimal 10 MB")
    try:
        img = Image.open(io.BytesIO(raw))
        img = ImageOps.exif_transpose(img)          # perbaiki rotasi foto HP
        img = img.convert("RGB").resize(IMG_SIZE)
    except Exception:
        raise HTTPException(400, "File bukan gambar yang valid")

    # Piksel mentah 0-255; normalisasi sudah ada di dalam model
    x = np.expand_dims(np.asarray(img, dtype=np.float32), 0)
    probs = model(x, training=False).numpy()[0]
    i = int(np.argmax(probs))

    return {
        "label": CLASSES[i],
        "confidence": float(probs[i]),
        "uncertain": bool(probs[i] < LOW_CONFIDENCE),
        "probabilities": {c: float(p) for c, p in zip(CLASSES, probs)},
    }

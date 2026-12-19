"""
API deteksi karat daun kopi robusta (2-tahap: validasi daun kopi + klasifikasi penyakit).
Jalankan: uvicorn main:app --host 0.0.0.0 --port 8000
Taruh rust_model.keras, class_names.json, model_meta.json,
coffee_validator.keras, dan validator_meta.json di folder backend/model/.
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
MODEL_DIR = BASE / "model"

RUST_MODEL_PATH = MODEL_DIR / "rust_model.keras"
VALIDATOR_MODEL_PATH = MODEL_DIR / "coffee_validator.keras"

if not RUST_MODEL_PATH.exists():
    raise SystemExit("rust_model.keras tidak ditemukan di folder backend/model/.")
if not VALIDATOR_MODEL_PATH.exists():
    raise SystemExit("coffee_validator.keras tidak ditemukan di folder backend/model/.")

print(f"Loading validator model dari {VALIDATOR_MODEL_PATH} ...")
validator_model = tf.keras.models.load_model(VALIDATOR_MODEL_PATH)
val_meta_file = MODEL_DIR / "validator_meta.json"
val_meta = json.loads(val_meta_file.read_text()) if val_meta_file.exists() else {}
VAL_IMG_SIZE = tuple(val_meta.get("img_size", [224, 224]))
COFFEE_THRESHOLD = float(val_meta.get("threshold", 0.75))

print(f"Loading rust model dari {RUST_MODEL_PATH} ...")
rust_model = tf.keras.models.load_model(RUST_MODEL_PATH)
CLASSES = json.loads((MODEL_DIR / "class_names.json").read_text())
meta_file = MODEL_DIR / "model_meta.json"
IMG_SIZE = tuple(json.loads(meta_file.read_text())["img_size"]) if meta_file.exists() else (224, 224)

MAX_BYTES = 10 * 1024 * 1024        # 10 MB
LOW_CONFIDENCE = 0.60               # di bawah ini hasil dianggap kurang yakin

app = FastAPI(title="Coffee Leaf Rust API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
def health():
    return {
        "status": "ok",
        "classes": CLASSES,
        "img_size": IMG_SIZE,
        "validator_loaded": True,
        "coffee_threshold": COFFEE_THRESHOLD,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    raw = await file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Ukuran gambar maksimal 10 MB")
    try:
        img_rgb = Image.open(io.BytesIO(raw))
        img_rgb = ImageOps.exif_transpose(img_rgb).convert("RGB")
    except Exception:
        raise HTTPException(400, "File bukan gambar yang valid")

    # --- TAHAP 1: Validasi apakah gambar benar-benar daun kopi ---
    img_val = img_rgb.resize(VAL_IMG_SIZE)
    x_val = np.expand_dims(np.asarray(img_val, dtype=np.float32), 0)
    coffee_score = float(validator_model(x_val, training=False).numpy()[0][0])

    if coffee_score < COFFEE_THRESHOLD:
        return {
            "is_coffee_leaf": False,
            "coffee_confidence": coffee_score,
            "label": "not_coffee_leaf",
            "confidence": float(1.0 - coffee_score),
            "uncertain": False,
            "message": "Gambar tidak terdeteksi sebagai daun kopi Robusta. Mohon foto daun kopi dengan jelas.",
            "probabilities": {},
        }

    # --- TAHAP 2: Deteksi penyakit daun kopi (RoCoLe) ---
    img_rust = img_rgb.resize(IMG_SIZE)
    x_rust = np.expand_dims(np.asarray(img_rust, dtype=np.float32), 0)
    probs = rust_model(x_rust, training=False).numpy()[0]
    i = int(np.argmax(probs))

    return {
        "is_coffee_leaf": True,
        "coffee_confidence": coffee_score,
        "label": CLASSES[i],
        "confidence": float(probs[i]),
        "uncertain": bool(probs[i] < LOW_CONFIDENCE),
        "message": None,
        "probabilities": {c: float(p) for c, p in zip(CLASSES, probs)},
    }
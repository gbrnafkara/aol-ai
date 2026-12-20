"""
API deteksi karat daun kopi robusta.
"""
import io
import json
import threading
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter

BASE = Path(__file__).parent
MODEL_DIR = BASE / "model"

RUST_MODEL_PATH = MODEL_DIR / "rust_model.tflite"
VALIDATOR_MODEL_PATH = MODEL_DIR / "coffee_validator.tflite"

if not RUST_MODEL_PATH.exists():
    raise SystemExit("rust_model.tflite tidak ditemukan di backend/model/.")
if not VALIDATOR_MODEL_PATH.exists():
    raise SystemExit("coffee_validator.tflite tidak ditemukan di backend/model/.")


def load_tflite(path: Path):
    interp = Interpreter(model_path=str(path))
    interp.allocate_tensors()
    return interp, interp.get_input_details()[0], interp.get_output_details()[0]


print(f"Loading validator TFLite dari {VALIDATOR_MODEL_PATH} ...")
val_interp, val_in, val_out = load_tflite(VALIDATOR_MODEL_PATH)
val_meta_file = MODEL_DIR / "validator_meta.json"
val_meta = json.loads(val_meta_file.read_text()) if val_meta_file.exists() else {}
VAL_IMG_SIZE = tuple(val_meta.get("img_size", [224, 224]))
COFFEE_THRESHOLD = float(val_meta.get("threshold", 0.75))

print(f"Loading rust TFLite dari {RUST_MODEL_PATH} ...")
rust_interp, rust_in, rust_out = load_tflite(RUST_MODEL_PATH)
CLASSES = json.loads((MODEL_DIR / "class_names.json").read_text())
meta_file = MODEL_DIR / "model_meta.json"
IMG_SIZE = tuple(json.loads(meta_file.read_text())["img_size"]) if meta_file.exists() else (224, 224)

infer_lock = threading.Lock()
MAX_BYTES = 10 * 1024 * 1024
LOW_CONFIDENCE = 0.60

app = FastAPI(title="Coffee Leaf Rust API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def run_tflite(interp, in_detail, out_detail, x: np.ndarray) -> np.ndarray:
    with infer_lock:
        interp.set_tensor(in_detail["index"], x)
        interp.invoke()
        return interp.get_tensor(out_detail["index"]).copy()


@app.get("/")
def root():
    return {"status": "ok", "message": "Coffee Leaf Rust API aktif. Buka /docs untuk dokumentasi."}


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

    # --- TAHAP 1: Validasi daun kopi ---
    img_val = img_rgb.resize(VAL_IMG_SIZE)
    x_val = np.expand_dims(np.asarray(img_val, dtype=np.float32), 0)
    coffee_score = float(run_tflite(val_interp, val_in, val_out, x_val)[0][0])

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

    # --- TAHAP 2: Deteksi penyakit daun kopi ---
    img_rust = img_rgb.resize(IMG_SIZE)
    x_rust = np.expand_dims(np.asarray(img_rust, dtype=np.float32), 0)
    probs = run_tflite(rust_interp, rust_in, rust_out, x_rust)[0]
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
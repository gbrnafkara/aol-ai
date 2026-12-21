"""
API deteksi karat daun kopi robusta (Hybrid 2-Tahap):
- Tahap 1: Validasi daun kopi via Gemini Vision API (fallback: coffee_validator.tflite)
- Tahap 2: Klasifikasi penyakit daun kopi via model RoCoLe (rust_model.tflite)
"""
import base64
import io
import json
import os
import threading
import urllib.error
import urllib.request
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
COFFEE_THRESHOLD = float(val_meta.get("threshold", 0.85))

print(f"Loading rust TFLite dari {RUST_MODEL_PATH} ...")
rust_interp, rust_in, rust_out = load_tflite(RUST_MODEL_PATH)
CLASSES = json.loads((MODEL_DIR / "class_names.json").read_text())
meta_file = MODEL_DIR / "model_meta.json"
IMG_SIZE = tuple(json.loads(meta_file.read_text())["img_size"]) if meta_file.exists() else (224, 224)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-3.1-flash-lite",
    "gemini-flash-latest",
]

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


def validate_with_gemini(img_rgb: Image.Image):
    """Kembalikan (is_coffee_leaf, confidence, detected_object) atau None jika gagal."""
    if not GEMINI_API_KEY:
        return None

    # Perkecil foto agar pengiriman ke Gemini cepat (<1 detik)
    small = img_rgb.copy()
    small.thumbnail((512, 512))
    buf = io.BytesIO()
    small.save(buf, format="JPEG", quality=85)
    img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    prompt = (
        "Kamu adalah ahli botani khusus tanaman kopi (Coffea canephora / Robusta & Coffea arabica). "
        "Periksa foto ini dengan teliti: apakah objek utama pada foto ini benar-benar DAUN KOPI "
        "(termasuk daun kopi sehat, berkarat daun, atau terkena hama)? "
        "Bedakan dengan cermat antara daun kopi asli vs daun tanaman lain yang mirip "
        "(seperti daun jambu, mangga, jeruk, melati, pisang, salam, sirih, kakao, dll.) "
        "atau objek bukan daun. Jika bukan daun kopi atau kamu ragu, jawab is_coffee_leaf: false. "
        "Jawab HANYA dalam format JSON: "
        '{"is_coffee_leaf": true/false, "confidence": 0.0-1.0, "detected_object": "nama singkat objek dalam bahasa Indonesia"}'
    )

    payload = json.dumps({
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}},
            ]
        }],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
        },
    }).encode("utf-8")

    for model_name in GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": GEMINI_API_KEY,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            text = body["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(text)
            is_coffee = bool(parsed.get("is_coffee_leaf", False))
            conf = float(parsed.get("confidence", 0.9 if is_coffee else 0.1))
            detected = str(parsed.get("detected_object", "")).strip()
            return is_coffee, conf, detected
        except Exception as e:
            print(f"Gemini ({model_name}) gagal, mencoba fallback: {e}")
            continue

    return None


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
        "gemini_validator_enabled": bool(GEMINI_API_KEY),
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

    # --- TAHAP 1: Validasi daun kopi (Gemini Vision -> fallback TFLite) ---
    gemini_res = validate_with_gemini(img_rgb)
    if gemini_res is not None:
        is_coffee, coffee_score, detected_obj = gemini_res
        validator_used = "gemini"
    else:
        img_val = img_rgb.resize(VAL_IMG_SIZE)
        x_val = np.expand_dims(np.asarray(img_val, dtype=np.float32), 0)
        coffee_score = float(run_tflite(val_interp, val_in, val_out, x_val)[0][0])
        is_coffee = coffee_score >= COFFEE_THRESHOLD
        detected_obj = ""
        validator_used = "tflite_fallback"

    if not is_coffee:
        detail_obj = f" (terdeteksi sebagai {detected_obj})" if detected_obj else ""
        return {
            "is_coffee_leaf": False,
            "coffee_confidence": coffee_score,
            "validator": validator_used,
            "label": "not_coffee_leaf",
            "confidence": float(1.0 - coffee_score) if validator_used == "tflite_fallback" else coffee_score,
            "uncertain": False,
            "message": f"Gambar bukan daun kopi Robusta{detail_obj}. Mohon foto daun kopi dengan jelas.",
            "probabilities": {},
        }

    # --- TAHAP 2: Deteksi penyakit daun kopi (Model RoCoLe TFLite) ---
    img_rust = img_rgb.resize(IMG_SIZE)
    x_rust = np.expand_dims(np.asarray(img_rust, dtype=np.float32), 0)
    probs = run_tflite(rust_interp, rust_in, rust_out, x_rust)[0]
    i = int(np.argmax(probs))

    return {
        "is_coffee_leaf": True,
        "coffee_confidence": coffee_score,
        "validator": validator_used,
        "label": CLASSES[i],
        "confidence": float(probs[i]),
        "uncertain": bool(probs[i] < LOW_CONFIDENCE),
        "message": None,
        "probabilities": {c: float(p) for c, p in zip(CLASSES, probs)},
    }
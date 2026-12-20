import inspect
import json
import shutil
import tempfile
from pathlib import Path
import numpy as np
import tensorflow as tf

MODEL_DIR = Path(__file__).parent / "model"


def is_augmentation_layer(layer) -> bool:
    cls_name = layer.__class__.__name__.lower()
    lname = layer.name.lower()
    if cls_name.startswith("random") or "aug" in lname:
        return True
    if isinstance(layer, tf.keras.Sequential) and len(layer.layers) > 0:
        if all(sub.__class__.__name__.lower().startswith("random") for sub in layer.layers):
            return True
    return False


def build_clean_inference_model(orig_model, img_size):
    inputs = tf.keras.Input(shape=(img_size[0], img_size[1], 3), dtype=tf.float32)
    x = inputs
    for layer in orig_model.layers:
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
        if is_augmentation_layer(layer):
            print(f"  Melewati layer augmentasi: {layer.name} ({layer.__class__.__name__})")
            continue
        sig = inspect.signature(layer.call)
        if "training" in sig.parameters:
            x = layer(x, training=False)
        else:
            x = layer(x)
    return tf.keras.Model(inputs, x)


def convert_model(keras_name: str, tflite_name: str, img_size=(224, 224)):
    src = MODEL_DIR / keras_name
    dst = MODEL_DIR / tflite_name
    print(f"\nMemuat {src.name} ...")
    orig_model = tf.keras.models.load_model(src)
    clean_model = build_clean_inference_model(orig_model, img_size)

    # Verifikasi output model bersih identik dengan model asli
    dummy = np.random.uniform(0, 255, size=(1, img_size[0], img_size[1], 3)).astype(np.float32)
    orig_out = orig_model(dummy, training=False).numpy()
    clean_out = clean_model(dummy, training=False).numpy()
    max_diff = float(np.max(np.abs(orig_out - clean_out)))
    print(f"  Verifikasi selisih output: {max_diff:.6f}")

    tmp_dir = Path(tempfile.mkdtemp())
    try:
        clean_model.export(str(tmp_dir))
        converter = tf.lite.TFLiteConverter.from_saved_model(str(tmp_dir))
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_bytes = converter.convert()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    dst.write_bytes(tflite_bytes)
    print(f"Berhasil -> {dst.name} ({len(tflite_bytes) / (1024 * 1024):.2f} MB)")


meta_file = MODEL_DIR / "model_meta.json"
rust_size = tuple(json.loads(meta_file.read_text())["img_size"]) if meta_file.exists() else (224, 224)

val_meta_file = MODEL_DIR / "validator_meta.json"
val_size = tuple(json.loads(val_meta_file.read_text())["img_size"]) if val_meta_file.exists() else (224, 224)

convert_model("rust_model.keras", "rust_model.tflite", rust_size)
convert_model("coffee_validator.keras", "coffee_validator.tflite", val_size)
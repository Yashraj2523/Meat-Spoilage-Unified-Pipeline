"""
MeatScan Unified Pipeline
=========================
Step 1 → CNN model (meat_freshness_model.h5)   → Spoilage classification
Step 2 → MobileNetV2 model (mobilenet_v2_meat_freshness_new.h5) → GradCAM localization

Both steps run sequentially on a single image upload.
"""

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import tensorflow as tf
import numpy as np
import cv2
import base64
import os

# ─────────────────────────────────────────────
#  App setup
# ─────────────────────────────────────────────
app = FastAPI(title="MeatScan Unified API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "..", "models")

CNN_MODEL_PATH       = os.path.join(MODEL_DIR, "meat_freshness_model.h5")
MOBILENET_MODEL_PATH = os.path.join(MODEL_DIR, "mobilenet_v2_meat_freshness_new.h5")

CLASSES = ["Fresh", "Half Spoiled", "Spoiled"]

# ─────────────────────────────────────────────
#  Load CNN model
# ─────────────────────────────────────────────
print("Loading CNN model …")
cnn_model = tf.keras.models.load_model(CNN_MODEL_PATH)
print("✅ CNN model loaded")

# ─────────────────────────────────────────────
#  Load MobileNetV2 model (with Dense fix)
# ─────────────────────────────────────────────
from tensorflow.keras.layers import Dense as _BaseDense

class FixedDense(_BaseDense):
    """Drop unknown 'quantization_config' kwarg that some saved models include."""
    def __init__(self, *args, **kwargs):
        kwargs.pop("quantization_config", None)
        super().__init__(*args, **kwargs)

print("Loading MobileNetV2 model …")
mobilenet_model = tf.keras.models.load_model(
    MOBILENET_MODEL_PATH,
    compile=False,
    custom_objects={"Dense": FixedDense},
)
print("✅ MobileNetV2 model loaded")

# Auto-detect last Conv2D layer for GradCAM
last_conv_layer = None
for layer in reversed(mobilenet_model.layers):
    if isinstance(layer, tf.keras.layers.Conv2D):
        last_conv_layer = layer.name
        break

if last_conv_layer is None:
    raise RuntimeError("❌ No Conv2D layer found in MobileNetV2 model")

print(f"🔥 GradCAM target layer: {last_conv_layer}")


# ─────────────────────────────────────────────
#  Helper functions
# ─────────────────────────────────────────────
def decode_image(image_bytes: bytes):
    """Decode raw bytes → (H×W×3 RGB ndarray, original shape)"""
    npimg = np.frombuffer(image_bytes, np.uint8)
    img   = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image. Please upload a valid JPG/PNG/WEBP file.")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def preprocess(img_rgb: np.ndarray) -> np.ndarray:
    """Resize + normalise → (1, 224, 224, 3) float32"""
    resized = cv2.resize(img_rgb, (224, 224))
    normed  = resized.astype("float32") / 255.0
    return np.expand_dims(normed, axis=0)


def run_cnn(img_input: np.ndarray) -> dict:
    """Run CNN model and return prediction dict."""
    preds      = cnn_model.predict(img_input, verbose=0)
    idx        = int(np.argmax(preds[0]))
    confidence = float(np.max(preds[0])) * 100
    label      = CLASSES[idx]

    # Non-meat heuristic: model extremely confident → likely not meat
    is_valid = not (confidence > 98)

    return {
        "prediction": "Non-Meat Image" if not is_valid else label,
        "confidence": round(confidence, 2),
        "is_valid":   is_valid,
        "all_scores": {
            CLASSES[i]: round(float(preds[0][i]) * 100, 2)
            for i in range(len(CLASSES))
        },
    }


def run_gradcam(img_rgb: np.ndarray, img_input: np.ndarray, cnn_label: str) -> dict:
    """
    Run MobileNetV2 GradCAM for spoilage localisation only.
    Prediction is NOT taken from MobileNetV2 — cnn_label (from the CNN model)
    is used to colour the bounding boxes so everything stays consistent.
    Returns only visual outputs (no prediction fields).
    """
    # ── GradCAM ──────────────────────────────
    grad_model = tf.keras.models.Model(
        inputs=mobilenet_model.input,
        outputs=[
            mobilenet_model.get_layer(last_conv_layer).output,
            mobilenet_model.output,
        ],
    )

    with tf.GradientTape() as tape:
        conv_outputs, pred_out = grad_model(img_input)
        # Use the CNN's predicted class index to focus the heatmap on the
        # same class that the CNN identified — keeps visualisation consistent.
        cnn_class_idx = CLASSES.index(cnn_label) if cnn_label in CLASSES else int(tf.argmax(pred_out[0]))
        loss = pred_out[:, cnn_class_idx]

    grads        = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_out     = conv_outputs[0]
    heatmap      = tf.reduce_sum(conv_out * pooled_grads, axis=-1)
    heatmap      = tf.maximum(heatmap, 0)
    heatmap      = heatmap / (tf.reduce_max(heatmap) + 1e-8)
    heatmap      = heatmap.numpy()

    h, w = img_rgb.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))

    heatmap_color = cv2.applyColorMap(
        np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET
    )

    overlay = cv2.addWeighted(img_rgb, 0.6, heatmap_color, 0.4, 0)

    # ── Bounding-box localisation ─────────────
    # Box colour is driven by the CNN prediction, not MobileNetV2
    binary      = np.uint8(heatmap_resized > 0.6) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxed_img   = img_rgb.copy()

    color_map = {
        "Fresh":        (0, 255, 0),
        "Half Spoiled": (255, 165, 0),
        "Spoiled":      (255, 0, 0),
    }
    box_color = color_map.get(cnn_label, (200, 200, 200))

    box_count = 0
    for c in contours:
        x, y, wc, hc = cv2.boundingRect(c)
        if wc * hc > 500:
            cv2.rectangle(boxed_img, (x, y), (x + wc, y + hc), box_color, 2)
            box_count += 1

    # ── Encode individual panels ──────────────
    def to_b64(arr: np.ndarray) -> str:
        _, buf = cv2.imencode(".jpg", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
        return base64.b64encode(buf).decode()

    # Combined horizontal strip (original | heatmap | overlay | boxed)
    combined = np.hstack([img_rgb, heatmap_color, overlay, boxed_img])

    return {
        "spoilage_regions_found": box_count,
        "images": {
            "original":       to_b64(img_rgb),
            "heatmap":        to_b64(heatmap_color),
            "overlay":        to_b64(overlay),
            "localized":      to_b64(boxed_img),
            "combined_strip": to_b64(combined),
        },
    }


# ─────────────────────────────────────────────
#  Routes
# ─────────────────────────────────────────────
@app.get("/")
async def root():
    return {"status": "MeatScan Unified API is running", "version": "1.0.0"}


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    """
    Full pipeline:
      1. CNN  → classification + confidence + validity flag
      2. MobileNetV2 → GradCAM heatmap + spoilage region bounding boxes
    """
    raw_bytes = await image.read()

    try:
        img_rgb   = decode_image(raw_bytes)
        img_input = preprocess(img_rgb)

        # ── Step 1: CNN prediction ───────────
        cnn_result = run_cnn(img_input)

        # ── Step 2: GradCAM localisation ─────
        cnn_label_for_gradcam = cnn_result["prediction"] if cnn_result["is_valid"] else "Spoiled"
        gradcam_result = run_gradcam(img_rgb, img_input, cnn_label_for_gradcam)

        return {
            "pipeline": "unified",
            "filename": image.filename,
            "step1_cnn":     cnn_result,
            "step2_gradcam": gradcam_result,
        }

    except ValueError as ve:
        return {"error": str(ve)}, 400
    except Exception as e:
        import traceback; traceback.print_exc()
        return {"error": str(e)}, 500

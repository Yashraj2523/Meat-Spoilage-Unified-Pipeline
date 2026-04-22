# MeatScan Unified Pipeline

## What this project does

| Step | Model | What it does |
|------|-------|-------------|
| 1 | `meat_freshness_model.h5` (CNN) | Classifies the meat as **Fresh / Half Spoiled / Spoiled / Non-Meat** with a confidence score and per-class breakdown |
| 2 | `mobilenet_v2_meat_freshness_new.h5` (MobileNetV2) | Runs **GradCAM** to produce a heatmap, overlay, and bounding boxes that localise where the spoilage is on the meat |

Both models run back-to-back on a single image upload. The frontend shows both results in sequence with full score breakdowns and four visualisation panels (original → heatmap → overlay → localised bounding boxes).

---

## Required directory structure

After you set everything up, the project folder must look exactly like this:

```
MeatScan_Unified/
│
├── models/                          ← PASTE BOTH MODEL FILES HERE
│   ├── meat_freshness_model.h5
│   └── mobilenet_v2_meat_freshness_new.h5
│
├── backend/
│   ├── main.py                      ← Unified FastAPI backend
│   └── requirements.txt
│
├── frontend/
│   └── index.html                   ← Unified frontend UI
│
└── start_meatscan.bat               ← One-click launcher (Windows)
```

---

## Step-by-step setup

### 1. Copy the model files

From the **CNN project** (`Meat Spoilage Detection - Copy`):
```
backend/meat_freshness_model.h5
```
→ paste into `MeatScan_Unified/models/`

From the **MobileNetV2 project** (`MobilenetV2 Meat Spoilage`):
```
mobilenet_v2_meat_freshness_new.h5
```
→ paste into `MeatScan_Unified/models/`

### 2. Install Python dependencies (one-time)

Open a terminal in the `backend/` folder and run:

```bash
pip install -r requirements.txt
```

Or if you use a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac / Linux
pip install -r requirements.txt
```

### 3. Start the backend

From the `backend/` folder:

```bash
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

Wait until you see both messages:
```
✅ CNN model loaded
✅ MobileNetV2 model loaded
🔥 GradCAM target layer: Conv_1
```

### 4. Open the frontend

Open `frontend/index.html` in any browser (double-click the file, or open with Chrome/Edge).

---

## One-click launch (Windows)

Simply double-click **`start_meatscan.bat`**.

It will:
1. Check Python and install missing packages automatically
2. Verify both model files are present
3. Start the FastAPI backend in a separate window
4. Wait until the backend is fully ready
5. Open the frontend in your default browser

---

## API reference

### `GET /`
Health check — returns `{"status": "MeatScan Unified API is running"}`

### `POST /predict`
Upload an image and receive the full pipeline result.

**Request:** multipart form, field name `image`

**Response:**
```json
{
  "pipeline": "unified",
  "filename": "meat.jpg",
  "step1_cnn": {
    "prediction": "Fresh",
    "confidence": 94.3,
    "is_valid": true,
    "all_scores": {"Fresh": 94.3, "Half Spoiled": 3.1, "Spoiled": 2.6}
  },
  "step2_gradcam": {
    "gradcam_prediction": "Fresh",
    "gradcam_confidence": 91.7,
    "gradcam_all_scores": {"Fresh": 91.7, "Half Spoiled": 5.2, "Spoiled": 3.1},
    "spoilage_regions_found": 0,
    "images": {
      "original": "<base64>",
      "heatmap": "<base64>",
      "overlay": "<base64>",
      "localized": "<base64>",
      "combined_strip": "<base64>"
    }
  }
}
```

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `Backend offline` in UI | Make sure `uvicorn` is running and no other app is using port 8000 |
| `Could not decode image` | Upload a valid JPG, PNG, or WEBP file |
| `No Conv2D layer found` | The MobileNetV2 model file may be corrupt — re-copy it |
| TensorFlow version warning | This project targets TF 2.15. Use `pip install tensorflow==2.15.0` |
| Port 8000 already in use | Change the port: `uvicorn main:app --port 8080` and update `const API` in `index.html` |

---

## Python version
Tested with Python 3.9+. Python 3.11 is recommended.

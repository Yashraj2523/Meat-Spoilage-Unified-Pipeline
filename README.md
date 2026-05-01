# 🥩 Meat Spoilage Detection System (Unified Pipeline)

## 📌 Project Overview

The **Meat Spoilage Detection System** is an AI-based application designed to classify meat as **Fresh** or **Spoiled** using deep learning techniques. The project combines a **custom CNN model** for prediction and **MobileNetV2-based Grad-CAM** for visual explainability.

This system provides both:

* Accurate classification
* Visual interpretation of model decisions

---

## 🚀 Key Features

* ✅ Custom CNN model for meat classification
* 🔍 Grad-CAM visualization using MobileNetV2
* ⚡ FastAPI backend for serving predictions
* 🌐 Interactive frontend (HTML, CSS, JavaScript)
* 🎨 Animated UI with glowing verdict display
* 🔄 Unified pipeline execution using `.bat` script

---

## 🧠 Tech Stack

### 🔹 Machine Learning

* TensorFlow / Keras
* CNN (Custom Architecture)
* MobileNetV2 (Transfer Learning for Grad-CAM)

### 🔹 Backend

* FastAPI
* Uvicorn

### 🔹 Frontend

* HTML
* CSS
* JavaScript

### 🔹 Tools & Libraries

* NumPy
* OpenCV
* PIL (Python Imaging Library)

---

## 📂 Project Structure

```
Meat-Spoilage-Unified-Pipeline/
│
├── backend/
│   ├── main.py                # FastAPI app
│   ├── model/                # CNN model files
│   └── gradcam.py            # Grad-CAM implementation
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── static/                   # Images & assets
├── requirements.txt          # Dependencies
├── start_meatscan.bat          # Unified execution script
└── README.md
```

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/yashraj2523/meat-spoilage-detection.git
cd meat-spoilage-detection
```

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### ⚠️ Important Note

Ensure you are using a compatible Python version (recommended: **Python 3.10–3.11**) since newer versions like 3.14 may cause compatibility issues with TensorFlow.

---

## ▶️ Running the Application

### Option 1: Using Batch File (Recommended)

```bash
start_meatscan.bat
```

### Option 2: Manual Run

#### Start Backend

```bash
uvicorn backend.main:app --reload
```

#### Open Frontend

* Open `index.html` in your browser

---

## 📸 How It Works

1. User uploads a meat image
2. Image is sent to backend API
3. CNN model predicts:

   * Fresh ✅
   * Spoiled ❌
4. Grad-CAM generates heatmap visualization
5. Results are displayed with animated UI

---

## 📊 Model Details

### 🔹 Custom CNN

* Designed specifically for meat texture classification
* Trained on labeled dataset (Fresh vs Spoiled)
* Lightweight and efficient

### 🔹 MobileNetV2 (Grad-CAM)

* Used only for visualization
* Highlights important regions influencing prediction

---

## 🧪 Example Output

* Prediction: **Fresh / Spoiled**
* Confidence Score
* Heatmap Overlay (Grad-CAM)

---

## ⚠️ Known Issues

* TensorFlow may not support Python 3.14
* Ensure correct dependency versions
* GPU support requires CUDA setup

---

## 📈 Future Improvements

* Mobile app integration
* Real-time camera detection
* Cloud deployment (AWS / Firebase)
* Dataset expansion for higher accuracy

---

## 👨‍💻 Author

**Yashwanth R**
M.Tech Software Engineering
Full Stack Developer | AI/ML Enthusiast

---

## 📄 License

This project is for academic and research purposes.

---

## ⭐ Acknowledgment

Special thanks to research papers and open-source libraries that contributed to model development and system design.

---

💡 *This project demonstrates the practical application of AI in food safety and quality assessment.*

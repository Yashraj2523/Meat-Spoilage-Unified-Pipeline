# 🥩 Meat Spoilage Detection System

### *AI-Driven Food Quality Assessment using Deep Learning & Explainable AI*

---

## 📌 Abstract

Food spoilage detection is a critical challenge in ensuring **public health, food safety, and supply chain efficiency**. Traditional methods rely on manual inspection, which is subjective, time-consuming, and error-prone.

This project presents an **AI-powered Meat Spoilage Detection System** that leverages a **Custom Convolutional Neural Network (CNN)** for classification and **Grad-CAM with MobileNetV2** for explainability. The system is deployed using a **FastAPI backend** and an **interactive frontend**, forming a complete end-to-end intelligent application.

---

## 🎯 Objectives

* Develop an automated system to classify meat as **Fresh or Spoiled**
* Improve decision reliability using **Explainable AI (XAI)**
* Provide a **real-time, user-friendly interface**
* Enable **scalable deployment** for industrial and commercial use

---

## 🌍 Real-World Applications

* 🏭 **Food Processing Industries** – Automated quality inspection
* 🛒 **Retail & Supermarkets** – Shelf-life monitoring
* 🚚 **Cold Chain Logistics** – Spoilage detection during transport
* 🍽️ **Restaurants & Hotels** – Food safety compliance
* 🧪 **Food Research Labs** – Dataset-driven analysis

---

## 🧠 System Architecture

### 🔹 High-Level Workflow

1. Image Acquisition (User Upload)
2. Preprocessing (Resizing, Normalization)
3. CNN-Based Classification
4. Grad-CAM Heatmap Generation
5. API Response Delivery
6. Frontend Visualization

---

### 🔹 Architecture Diagram (Conceptual)

```
User → Frontend (HTML/CSS/JS)
      ↓
FastAPI Backend (Uvicorn)
      ↓
Custom CNN Model → Prediction
      ↓
MobileNetV2 → Grad-CAM Heatmap
      ↓
Response → UI Display
```

---

## 🧪 Methodology

### 🔹 Dataset

* Labeled dataset containing:

  * Fresh Meat Images
  * Spoiled Meat Images
* Preprocessing:

  * Image resizing
  * Normalization
  * Data augmentation (if applied)

---

### 🔹 Model 1: Custom CNN (Primary Classifier)

* Designed specifically for **texture and color-based classification**
* Architecture includes:

  * Convolutional layers
  * ReLU activation
  * MaxPooling
  * Fully Connected layers
* Optimized for:

  * Lightweight inference
  * High accuracy on domain-specific data

---

### 🔹 Model 2: MobileNetV2 + Grad-CAM (Explainability)

* Pre-trained **MobileNetV2** used for feature extraction
* Grad-CAM generates:

  * Visual heatmaps
  * Region-of-interest highlighting
* Purpose:

  * Improve model transparency
  * Assist in debugging and trust-building

---

## ⚙️ Tech Stack

| Layer      | Technology Used       |
| ---------- | --------------------- |
| ML/DL      | TensorFlow, Keras     |
| Backend    | FastAPI, Uvicorn      |
| Frontend   | HTML, CSS, JavaScript |
| Libraries  | NumPy, OpenCV, PIL    |
| Deployment | Local / Cloud-ready   |

---

## 📂 Project Structure

```
Meat-Spoilage-Unified-Pipeline/
│
├── backend/
│   ├── main.py                # API endpoints
│   ├── model/                # Trained CNN model
│   └── gradcam.py            # Explainability module
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── static/                   # Assets
├── requirements.txt
├── start_meatscan.bat
└── README.md
```

---

## ⚙️ Installation & Setup

### 🔹 Prerequisites

* Python **3.10–3.11**
* pip
* Git

---

### 🔹 Setup Instructions

```bash
git clone https://github.com/yashraj2523/meat-spoilage-detection.git
cd meat-spoilage-detection
```

---

### 🔹 Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate
```

---

### 🔹 Install Dependencies

```bash
pip install -r requirements.txt
```

Or manually:

```bash
pip install fastapi uvicorn tensorflow keras numpy opencv-python pillow python-multipart
```

---

## ▶️ Execution

### 🔹 Automated Run

```bash
start_meatscan.bat
```

### 🔹 Manual Execution

```bash
uvicorn backend.main:app --reload
```

Open:

```
frontend/index.html
```

---

## 📊 Results & Output

* Classification Output:

  * Fresh / Spoiled
* Confidence Score
* Grad-CAM Heatmap Overlay

---

## 📈 Performance Considerations

* CNN optimized for:

  * Low latency inference
  * Reduced computational overhead
* Grad-CAM executed only during visualization phase
* Suitable for:

  * Edge deployment (with optimization)
  * Cloud APIs

---

## 🔒 Security & Reliability

* Input validation handled via FastAPI
* Modular architecture ensures maintainability
* Supports scaling with API-based deployment

---

## ⚠️ Limitations

* Performance depends on dataset quality
* Environmental variations (lighting, angle) affect accuracy
* Requires GPU for faster processing (optional)

---

## 🔮 Future Enhancements

* 📱 Mobile Application Integration
* ☁️ Cloud Deployment (AWS / Azure / GCP)
* 🎥 Real-time Video Detection
* 🧠 Advanced Models (EfficientNet, Vision Transformers)
* 📊 Dashboard Analytics

---

## 🧾 Academic Contribution

This project demonstrates:

* Practical implementation of **Deep Learning in Food Safety**
* Integration of **Explainable AI (Grad-CAM)**
* End-to-end system development using **ML + Web Technologies**
* Real-world applicability in **industrial automation**

---

## 👨‍💻 Author

**Yashwanth R**
M.Tech Software Engineering
AI/ML | Full Stack | Cloud

---

## 📄 License

For academic and research purposes only.

---

## ⭐ Conclusion

This system bridges the gap between **AI research and real-world deployment**, offering a scalable and intelligent solution for **automated meat quality assessment**.

---

💡 *“From raw data to real-world impact — AI ensuring safer food systems.”*

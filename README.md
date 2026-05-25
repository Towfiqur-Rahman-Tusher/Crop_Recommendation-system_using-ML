# 🌾 Crop Recommendation System
**Machine Learning Laboratory (CSE 4312) — Premier University**

## 📋 Project Info
| Field | Details |
|---|---|
| Course | Machine Learning Laboratory |
| Code | CSE 4312 |
| Supervisor | Ms. Tanni Dhoom, Assistant Professor |
| Students | Nokibul Hasan (0222220005101141), Towfiqur Rahman Tusher (0222220005101146) |
| Section | C, Semester 7, Fall 2025 |

---

## 📁 Project Structure
```
crop_recommendation/
├── app.py                      # Flask web application
├── train_model.py              # ML model training script
├── requirements.txt            # Python dependencies
├── README.md                   # This file
│
├── dataset/
│   ├── generate_dataset.py     # Dataset generation script
│   └── bangladesh_crop_data.csv# Main dataset (2200 rows, 22 crops)
│
├── models/
│   ├── best_model.pkl          # Trained Random Forest model
│   ├── scaler.pkl              # StandardScaler
│   ├── label_encoder.pkl       # Label encoder
│   └── results_summary.json    # Model evaluation results
│
├── templates/
│   ├── index.html              # Home / prediction page
│   ├── analytics.html          # Analytics & charts page
│   └── about.html              # About / project info page
│
├── static/
│   ├── css/style.css           # Stylesheet
│   ├── js/main.js              # Frontend logic
│   └── images/                 # Generated EDA/model charts
│
└── notebooks/
    └── (Jupyter Notebook for EDA — optional)
```

---

## 🚀 Setup & Run

### Step 1 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Generate Dataset
```bash
python dataset/generate_dataset.py
```

### Step 3 — Train Models
```bash
python train_model.py
```

### Step 4 — Start Web Application
```bash
python app.py
```

### Step 5 — Open in Browser
```
http://127.0.0.1:5000
```

---

## 🌿 Dataset Features

| Feature | Description | Range |
|---|---|---|
| N | Nitrogen content in soil (mg/kg) | 8 – 155 |
| P | Phosphorus content in soil (mg/kg) | 17 – 72 |
| K | Potassium content in soil (mg/kg) | 13 – 145 |
| temperature | Air temperature (°C) | 10 – 38 |
| humidity | Relative humidity (%) | 40 – 95 |
| ph | Soil pH value | 4.5 – 8.0 |
| rainfall | Monthly rainfall (mm) | 30 – 450 |
| **crop** | **Target variable (22 classes)** | — |

---

## 🌾 Covered Crops (22)
Rice (Boro), Rice (Aman), Rice (Aus), Jute, Wheat, Mustard, Potato,  
Sugarcane, Maize, Lentil, Chickpea, Mungbean, Banana, Mango, Jackfruit,  
Tomato, Onion, Garlic, Chili, Tea, Groundnut, Sweet Potato

---

## 🤖 ML Models & Results

| Model | Accuracy | Precision | Recall | CV Score |
|---|---|---|---|---|
| **Random Forest** ✅ | **75.7%** | **76.1%** | **75.7%** | **75.8%** |
| KNN (k=7) | 71.4% | 73.1% | 71.4% | 69.4% |
| Decision Tree | 59.8% | 61.2% | 59.8% | 64.5% |

**Best Model: Random Forest (200 estimators, max_depth=20)**

---

## 🔮 Future Enhancements
- Real-time weather API integration
- Mobile app with Bangla UI
- Fertilizer recommendation module
- IoT sensor integration
- AI chatbot for farmer assistance

---

## 📚 References
- BRRI (Bangladesh Rice Research Institute) — Crop Data Guidelines
- DAE (Department of Agricultural Extension) — Soil Nutrient Reports
- Bangladesh Bureau of Statistics — Agricultural Census 2019
- Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32.

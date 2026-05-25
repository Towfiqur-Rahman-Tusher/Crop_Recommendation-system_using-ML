"""
Crop Recommendation System - Flask Backend
Premier University, Department of CSE
"""

from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import json
import os

app = Flask(__name__)

# Load model artifacts
BASE = os.path.dirname(os.path.abspath(__file__))
model   = joblib.load(os.path.join(BASE, "models/best_model.pkl"))
scaler  = joblib.load(os.path.join(BASE, "models/scaler.pkl"))
le      = joblib.load(os.path.join(BASE, "models/label_encoder.pkl"))

with open(os.path.join(BASE, "models/results_summary.json")) as f:
    model_summary = json.load(f)

# Crop information (Bangladesh-specific)
CROP_INFO = {
    "Rice (Boro)": {
        "season": "Rabi (November – April)",
        "regions": "Sylhet, Mymensingh, Rangpur, Rajshahi",
        "description": "Winter rice cultivated under irrigated conditions. The most productive rice season in Bangladesh.",
        "tips": "Requires controlled irrigation. Transplant seedlings 25–30 days after sowing.",
        "emoji": "🌾"
    },
    "Rice (Aman)": {
        "season": "Kharif-2 (July – November)",
        "regions": "All districts of Bangladesh",
        "description": "Main monsoon rice season. Covers the largest area among all rice seasons.",
        "tips": "Depends on monsoon rainfall. Direct seeding or transplanting are both practiced.",
        "emoji": "🌾"
    },
    "Rice (Aus)": {
        "season": "Kharif-1 (March – July)",
        "regions": "Khulna, Barisal, Chittagong",
        "description": "Pre-monsoon rice cultivated in lowland areas with early rainfall.",
        "tips": "Short-duration varieties are preferred. Harvest before heavy monsoon begins.",
        "emoji": "🌾"
    },
    "Jute": {
        "season": "Kharif-1 (March – June)",
        "regions": "Faridpur, Rajshahi, Rangpur, Dhaka",
        "description": "Bangladesh's golden fiber. Thrives in warm humid climate with well-drained loamy soil.",
        "tips": "Sow seeds in rows 25–30 cm apart. Retting in clean water gives better fiber quality.",
        "emoji": "🌿"
    },
    "Wheat": {
        "season": "Rabi (November – March)",
        "regions": "Rajshahi, Rangpur, Dinajpur, Pabna",
        "description": "Cool-season grain crop. Grown primarily in northwestern Bangladesh.",
        "tips": "Sow in well-prepared seedbed. Requires 2–3 irrigations during critical growth stages.",
        "emoji": "🌾"
    },
    "Mustard": {
        "season": "Rabi (October – February)",
        "regions": "Rajshahi, Bogura, Sirajganj",
        "description": "Major oilseed crop in Bangladesh. Grows well in cooler winter months.",
        "tips": "Thin sowing and good drainage are critical. Harvest when 75% pods turn yellowish.",
        "emoji": "🌼"
    },
    "Potato": {
        "season": "Rabi (October – February)",
        "regions": "Munshiganj, Bogura, Rangpur",
        "description": "Major vegetable and cash crop. Bangladesh is a top potato producer in South Asia.",
        "tips": "Use certified seed potatoes. Hilling and earthing-up improve yield significantly.",
        "emoji": "🥔"
    },
    "Sugarcane": {
        "season": "Year-round (harvested after 12 months)",
        "regions": "Rajshahi, Rangpur, Natore, Pabna",
        "description": "Long-duration cash crop supplying sugar mills across northwestern Bangladesh.",
        "tips": "Plant setts at 75 cm row spacing. Trash mulching conserves moisture and controls weeds.",
        "emoji": "🎋"
    },
    "Maize": {
        "season": "Rabi & Kharif",
        "regions": "Chittagong Hill Tracts, Rangpur, Dinajpur",
        "description": "High-yielding cereal gaining popularity in Bangladesh for food and feed.",
        "tips": "Hybrid varieties give best yield. Apply nitrogen in splits for efficient uptake.",
        "emoji": "🌽"
    },
    "Lentil": {
        "season": "Rabi (October – March)",
        "regions": "Rajshahi, Kushtia, Jessore",
        "description": "Important pulse crop providing protein to rural households.",
        "tips": "Inoculate seeds with Rhizobium bacteria to enhance nitrogen fixation.",
        "emoji": "🫘"
    },
    "Chickpea": {
        "season": "Rabi (October – February)",
        "regions": "Rajshahi, Comilla, Faridpur",
        "description": "Drought-tolerant pulse crop suited to residual moisture conditions.",
        "tips": "Avoid waterlogging. Cultivate in lighter soils for better root development.",
        "emoji": "🫘"
    },
    "Mungbean": {
        "season": "Kharif-1 & Rabi",
        "regions": "Rajshahi, Dhaka, Khulna",
        "description": "Fast-maturing pulse crop that fits well in rice-based cropping systems.",
        "tips": "Matures in 60–70 days. Harvest pods when they turn black for maximum yield.",
        "emoji": "🫘"
    },
    "Banana": {
        "season": "Year-round",
        "regions": "Narail, Munshiganj, Jashore, Natore",
        "description": "Most widely consumed fruit in Bangladesh. Sabri and Amritasagar are popular varieties.",
        "tips": "Remove suckers regularly. Support bunches with bamboo poles to prevent wind damage.",
        "emoji": "🍌"
    },
    "Mango": {
        "season": "Rabi/Pre-Kharif (harvested May–July)",
        "regions": "Rajshahi, Chapai Nawabganj, Satkhira",
        "description": "King of fruits. Rajshahi and Chapai Nawabganj are the mango capitals of Bangladesh.",
        "tips": "Prune trees after harvest. Apply potash before flowering to improve fruit quality.",
        "emoji": "🥭"
    },
    "Jackfruit": {
        "season": "Year-round (harvested Apr–Jun)",
        "regions": "Dhaka, Gazipur, Mymensingh",
        "description": "National fruit of Bangladesh. Kathal is widely grown in homestead gardens.",
        "tips": "Young trees need shade protection. Bag fruits to prevent insect damage.",
        "emoji": "🍈"
    },
    "Tomato": {
        "season": "Rabi (October – February)",
        "regions": "Rajshahi, Bogura, Jessore, Comilla",
        "description": "High-value vegetable with growing demand in urban markets.",
        "tips": "Use stakes or trellis for climbing varieties. Regular watering prevents blossom-end rot.",
        "emoji": "🍅"
    },
    "Onion": {
        "season": "Rabi (November – March)",
        "regions": "Faridpur, Pabna, Rajshahi",
        "description": "Essential cooking ingredient. Bangladesh imports significant quantities to meet demand.",
        "tips": "Cure bulbs before storage to extend shelf life. Avoid irrigation 2 weeks before harvest.",
        "emoji": "🧅"
    },
    "Garlic": {
        "season": "Rabi (October – February)",
        "regions": "Faridpur, Rajshahi, Magura",
        "description": "High-demand spice crop with good market price for farmers.",
        "tips": "Plant individual cloves pointed side up. Mulching with straw improves yield.",
        "emoji": "🧄"
    },
    "Chili": {
        "season": "Kharif-1 & Rabi",
        "regions": "Bogura, Rajshahi, Jessore",
        "description": "Important spice crop grown both for fresh use and drying.",
        "tips": "Stake plants for support. Spray calcium to prevent fruit cracking.",
        "emoji": "🌶️"
    },
    "Tea": {
        "season": "Year-round (harvested March – November)",
        "regions": "Sylhet, Moulvibazar, Habiganj",
        "description": "Plantation crop thriving in the hilly acidic soils of greater Sylhet division.",
        "tips": "Pluck two leaves and a bud every 7–14 days. Shade trees help maintain microclimate.",
        "emoji": "🍵"
    },
    "Groundnut": {
        "season": "Kharif-1 & Rabi",
        "regions": "Faridpur, Jessore, Rangpur",
        "description": "Oilseed and snack crop well-suited to sandy loam soils.",
        "tips": "Peg the flowering branches into the soil. Harvest before excessive rain to prevent rot.",
        "emoji": "🥜"
    },
    "Sweet Potato": {
        "season": "Rabi & Kharif",
        "regions": "Munshiganj, Comilla, Faridpur",
        "description": "Nutritious root vegetable popular as a food-security crop.",
        "tips": "Ridge planting improves drainage. Harvest when leaves start turning yellow.",
        "emoji": "🍠"
    },
}


@app.route("/")
def index():
    return render_template("index.html",
                           best_model=model_summary["best_model"],
                           results=model_summary["results"])


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        features = np.array([[
            float(data["N"]),
            float(data["P"]),
            float(data["K"]),
            float(data["temperature"]),
            float(data["humidity"]),
            float(data["ph"]),
            float(data["rainfall"]),
        ]])

        features_sc = scaler.transform(features)
        prediction  = model.predict(features_sc)[0]
        probas      = model.predict_proba(features_sc)[0]

        crop_name = le.inverse_transform([prediction])[0]
        confidence = round(float(probas[prediction]) * 100, 2)

        # Top 3 alternatives
        top3_idx = np.argsort(probas)[::-1][:3]
        alternatives = [
            {"crop": le.inverse_transform([i])[0],
             "confidence": round(float(probas[i]) * 100, 2),
             "emoji": CROP_INFO.get(le.inverse_transform([i])[0], {}).get("emoji", "🌱")}
            for i in top3_idx
        ]

        info = CROP_INFO.get(crop_name, {
            "season": "N/A", "regions": "N/A",
            "description": "A crop suitable for your conditions.",
            "tips": "Follow standard agricultural practices.",
            "emoji": "🌱"
        })

        return jsonify({
            "success": True,
            "crop": crop_name,
            "confidence": confidence,
            "emoji": info.get("emoji", "🌱"),
            "season": info["season"],
            "regions": info["regions"],
            "description": info["description"],
            "tips": info["tips"],
            "alternatives": alternatives,
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@app.route("/about")
def about():
    return render_template("about.html",
                           best_model=model_summary["best_model"],
                           results=model_summary["results"])


@app.route("/analytics")
def analytics():
    return render_template("analytics.html")


if __name__ == "__main__":
    print("Starting Crop Recommendation System...")
    print("Open http://127.0.0.1:5000 in your browser")
    app.run(debug=True, host="0.0.0.0", port=5000)

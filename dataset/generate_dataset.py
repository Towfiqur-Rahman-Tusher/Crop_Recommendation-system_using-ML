import pandas as pd
import numpy as np

np.random.seed(42)

# Bangladesh-specific crop data with realistic environmental ranges
# Based on BRRI and DAE (Department of Agricultural Extension) data

crop_profiles = {
    "Rice (Boro)": {
        "N": (80, 120), "P": (30, 60), "K": (40, 70),
        "temperature": (15, 28), "humidity": (75, 95),
        "ph": (5.5, 7.0), "rainfall": (150, 300),
    },
    "Rice (Aman)": {
        "N": (70, 110), "P": (25, 50), "K": (35, 65),
        "temperature": (25, 35), "humidity": (80, 95),
        "ph": (5.5, 7.0), "rainfall": (200, 400),
    },
    "Rice (Aus)": {
        "N": (60, 100), "P": (20, 45), "K": (30, 60),
        "temperature": (28, 38), "humidity": (75, 90),
        "ph": (5.5, 6.8), "rainfall": (180, 350),
    },
    "Jute": {
        "N": (60, 100), "P": (20, 40), "K": (30, 60),
        "temperature": (25, 37), "humidity": (70, 90),
        "ph": (6.0, 7.5), "rainfall": (150, 300),
    },
    "Wheat": {
        "N": (80, 130), "P": (35, 65), "K": (40, 75),
        "temperature": (10, 25), "humidity": (50, 75),
        "ph": (6.0, 7.5), "rainfall": (60, 150),
    },
    "Mustard": {
        "N": (60, 100), "P": (30, 60), "K": (30, 55),
        "temperature": (12, 22), "humidity": (50, 70),
        "ph": (5.5, 7.0), "rainfall": (40, 100),
    },
    "Potato": {
        "N": (90, 140), "P": (40, 70), "K": (80, 120),
        "temperature": (10, 22), "humidity": (55, 75),
        "ph": (5.5, 6.5), "rainfall": (50, 120),
    },
    "Sugarcane": {
        "N": (100, 150), "P": (40, 70), "K": (60, 100),
        "temperature": (24, 35), "humidity": (65, 85),
        "ph": (6.0, 7.5), "rainfall": (150, 280),
    },
    "Maize": {
        "N": (80, 130), "P": (35, 65), "K": (40, 80),
        "temperature": (20, 32), "humidity": (55, 80),
        "ph": (5.8, 7.0), "rainfall": (100, 200),
    },
    "Lentil": {
        "N": (15, 40), "P": (30, 55), "K": (25, 50),
        "temperature": (10, 22), "humidity": (40, 65),
        "ph": (6.0, 7.5), "rainfall": (30, 80),
    },
    "Chickpea": {
        "N": (15, 35), "P": (30, 60), "K": (25, 50),
        "temperature": (10, 25), "humidity": (40, 65),
        "ph": (6.0, 8.0), "rainfall": (30, 80),
    },
    "Mungbean": {
        "N": (10, 30), "P": (20, 45), "K": (20, 45),
        "temperature": (25, 35), "humidity": (60, 80),
        "ph": (5.8, 7.0), "rainfall": (80, 150),
    },
    "Banana": {
        "N": (100, 150), "P": (40, 70), "K": (90, 140),
        "temperature": (26, 36), "humidity": (75, 90),
        "ph": (5.5, 7.0), "rainfall": (200, 400),
    },
    "Mango": {
        "N": (60, 100), "P": (30, 60), "K": (50, 90),
        "temperature": (25, 38), "humidity": (60, 80),
        "ph": (5.5, 7.5), "rainfall": (100, 250),
    },
    "Jackfruit": {
        "N": (50, 90), "P": (25, 55), "K": (40, 80),
        "temperature": (25, 38), "humidity": (70, 90),
        "ph": (6.0, 7.5), "rainfall": (150, 300),
    },
    "Tomato": {
        "N": (80, 120), "P": (40, 70), "K": (60, 100),
        "temperature": (18, 28), "humidity": (55, 75),
        "ph": (6.0, 7.0), "rainfall": (60, 130),
    },
    "Onion": {
        "N": (60, 100), "P": (35, 60), "K": (40, 75),
        "temperature": (12, 25), "humidity": (50, 70),
        "ph": (6.0, 7.5), "rainfall": (40, 100),
    },
    "Garlic": {
        "N": (55, 95), "P": (30, 55), "K": (35, 65),
        "temperature": (10, 22), "humidity": (45, 65),
        "ph": (6.0, 7.5), "rainfall": (30, 80),
    },
    "Chili": {
        "N": (70, 110), "P": (30, 60), "K": (40, 70),
        "temperature": (22, 32), "humidity": (60, 80),
        "ph": (6.0, 7.0), "rainfall": (80, 180),
    },
    "Tea": {
        "N": (80, 130), "P": (20, 45), "K": (40, 75),
        "temperature": (18, 30), "humidity": (80, 95),
        "ph": (4.5, 6.0), "rainfall": (250, 450),
    },
    "Groundnut": {
        "N": (15, 35), "P": (30, 60), "K": (35, 65),
        "temperature": (25, 35), "humidity": (55, 75),
        "ph": (5.8, 7.0), "rainfall": (80, 160),
    },
    "Sweet Potato": {
        "N": (40, 80), "P": (30, 55), "K": (70, 110),
        "temperature": (22, 32), "humidity": (65, 85),
        "ph": (5.5, 6.8), "rainfall": (100, 200),
    },
}

records = []
samples_per_crop = 100

for crop, params in crop_profiles.items():
    for _ in range(samples_per_crop):
        N = np.random.uniform(*params["N"]) + np.random.normal(0, 3)
        P = np.random.uniform(*params["P"]) + np.random.normal(0, 2)
        K = np.random.uniform(*params["K"]) + np.random.normal(0, 3)
        temp = np.random.uniform(*params["temperature"]) + np.random.normal(0, 0.5)
        humidity = np.random.uniform(*params["humidity"]) + np.random.normal(0, 1.5)
        ph = np.random.uniform(*params["ph"]) + np.random.normal(0, 0.1)
        rainfall = np.random.uniform(*params["rainfall"]) + np.random.normal(0, 10)

        records.append({
            "N": round(max(0, N), 2),
            "P": round(max(0, P), 2),
            "K": round(max(0, K), 2),
            "temperature": round(temp, 2),
            "humidity": round(min(100, max(0, humidity)), 2),
            "ph": round(max(3.5, min(9.0, ph)), 2),
            "rainfall": round(max(0, rainfall), 2),
            "crop": crop
        })

df = pd.DataFrame(records)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv("dataset/bangladesh_crop_data.csv", index=False)
print(f"Dataset created: {len(df)} rows, {df['crop'].nunique()} crops")
print(df['crop'].value_counts())

"""
Crop Recommendation System - Model Training
Course: Machine Learning Laboratory (CSE 4312)
Premier University, Department of CSE
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_score, recall_score)
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# 1. Load Dataset
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("CROP RECOMMENDATION SYSTEM - MODEL TRAINING")
print("Premier University | CSE 4312")
print("=" * 60)

df = pd.read_csv("dataset/bangladesh_crop_data.csv")
print(f"\n[1] Dataset Loaded: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"    Crops: {df['crop'].nunique()} unique crops")
print(f"\nFeature Statistics:\n{df.describe().round(2)}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. Exploratory Data Analysis (EDA) - Save plots
# ─────────────────────────────────────────────────────────────────────────────
os.makedirs("static/images", exist_ok=True)

# Correlation heatmap
plt.figure(figsize=(9, 6))
corr = df.drop("crop", axis=1).corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="YlGn",
            linewidths=0.5, cbar_kws={"shrink": 0.8})
plt.title("Feature Correlation Heatmap", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("static/images/correlation_heatmap.png", dpi=100, bbox_inches='tight')
plt.close()
print("\n[2] EDA - Correlation heatmap saved.")

# Crop distribution bar chart
plt.figure(figsize=(12, 6))
crop_counts = df['crop'].value_counts()
colors = plt.cm.Set3(np.linspace(0, 1, len(crop_counts)))
plt.bar(crop_counts.index, crop_counts.values, color=colors, edgecolor='black', linewidth=0.5)
plt.xticks(rotation=45, ha='right', fontsize=9)
plt.xlabel("Crop", fontsize=12)
plt.ylabel("Number of Samples", fontsize=12)
plt.title("Crop Distribution in Bangladesh Dataset", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("static/images/crop_distribution.png", dpi=100, bbox_inches='tight')
plt.close()
print("    Crop distribution chart saved.")

# Feature boxplots
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
features = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
colors_box = ['#2196F3','#4CAF50','#FF9800','#E91E63','#9C27B0','#00BCD4','#8BC34A']
for i, (feat, color) in enumerate(zip(features, colors_box)):
    r, c = divmod(i, 4)
    axes[r][c].boxplot(df[feat], patch_artist=True,
                       boxprops=dict(facecolor=color, alpha=0.7))
    axes[r][c].set_title(feat, fontweight='bold')
    axes[r][c].set_xlabel('')
axes[1][3].axis('off')
plt.suptitle("Feature Distribution Boxplots", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("static/images/feature_boxplots.png", dpi=100, bbox_inches='tight')
plt.close()
print("    Feature boxplots saved.")

# ─────────────────────────────────────────────────────────────────────────────
# 3. Preprocessing
# ─────────────────────────────────────────────────────────────────────────────
feature_cols = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
X = df[feature_cols].values
y = df['crop'].values

le = LabelEncoder()
y_enc = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"\n[3] Preprocessing complete.")
print(f"    Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# ─────────────────────────────────────────────────────────────────────────────
# 4. Train Models
# ─────────────────────────────────────────────────────────────────────────────
models = {
    "Decision Tree":  DecisionTreeClassifier(max_depth=15, random_state=42),
    "Random Forest":  RandomForestClassifier(n_estimators=200, max_depth=20,
                                             random_state=42, n_jobs=-1),
    "KNN":            KNeighborsClassifier(n_neighbors=7, metric='euclidean'),
}

results = {}
print("\n[4] Training Models...\n")

for name, model in models.items():
    model.fit(X_train_sc, y_train)
    y_pred = model.predict(X_test_sc)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec  = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    cv   = cross_val_score(model, X_train_sc, y_train, cv=5).mean()

    results[name] = {"accuracy": acc, "precision": prec,
                     "recall": rec, "cv_score": cv, "model": model}
    print(f"  {name:<18} | Acc: {acc:.4f} | Prec: {prec:.4f} | "
          f"Recall: {rec:.4f} | CV: {cv:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# 5. Model Comparison Plot
# ─────────────────────────────────────────────────────────────────────────────
model_names = list(results.keys())
metrics = ['accuracy', 'precision', 'recall', 'cv_score']
metric_labels = ['Accuracy', 'Precision', 'Recall', 'CV Score']
colors_m = ['#1976D2','#388E3C','#F57C00']

x = np.arange(len(metrics))
width = 0.25

fig, ax = plt.subplots(figsize=(10, 6))
for i, (name, color) in enumerate(zip(model_names, colors_m)):
    vals = [results[name][m] for m in metrics]
    bars = ax.bar(x + i*width, vals, width, label=name,
                  color=color, alpha=0.85, edgecolor='black', linewidth=0.5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{v:.3f}', ha='center', va='bottom', fontsize=8)

ax.set_xlabel('Metric', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
ax.set_xticks(x + width)
ax.set_xticklabels(metric_labels)
ax.set_ylim(0, 1.12)
ax.legend()
ax.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig("static/images/model_comparison.png", dpi=100, bbox_inches='tight')
plt.close()
print("\n[5] Model comparison chart saved.")

# ─────────────────────────────────────────────────────────────────────────────
# 6. Best Model — Confusion Matrix
# ─────────────────────────────────────────────────────────────────────────────
best_name = max(results, key=lambda k: results[k]['accuracy'])
best_model = results[best_name]['model']
y_pred_best = best_model.predict(X_test_sc)

cm = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(18, 14))
class_names = le.classes_
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
            xticklabels=class_names, yticklabels=class_names,
            linewidths=0.5)
plt.title(f'Confusion Matrix — {best_name}', fontsize=14, fontweight='bold')
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)
plt.xticks(rotation=45, ha='right', fontsize=8)
plt.yticks(rotation=0, fontsize=8)
plt.tight_layout()
plt.savefig("static/images/confusion_matrix.png", dpi=100, bbox_inches='tight')
plt.close()
print(f"    Confusion matrix saved for best model: {best_name}")

# Feature importance (Random Forest)
if "Random Forest" in results:
    rf = results["Random Forest"]["model"]
    importances = rf.feature_importances_
    fi_df = pd.DataFrame({'Feature': feature_cols, 'Importance': importances})
    fi_df = fi_df.sort_values('Importance', ascending=True)

    plt.figure(figsize=(8, 5))
    colors_fi = ['#4CAF50' if v > 0.15 else '#81C784' for v in fi_df['Importance']]
    plt.barh(fi_df['Feature'], fi_df['Importance'], color=colors_fi,
             edgecolor='black', linewidth=0.5)
    plt.xlabel('Feature Importance', fontsize=12)
    plt.title('Feature Importance — Random Forest', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig("static/images/feature_importance.png", dpi=100, bbox_inches='tight')
    plt.close()
    print("    Feature importance chart saved.")

# ─────────────────────────────────────────────────────────────────────────────
# 7. Save Best Model + Scaler + Encoder
# ─────────────────────────────────────────────────────────────────────────────
os.makedirs("models", exist_ok=True)
joblib.dump(best_model, "models/best_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(le, "models/label_encoder.pkl")

# Save results summary
summary = {name: {k: v for k, v in info.items() if k != 'model'}
           for name, info in results.items()}
import json
with open("models/results_summary.json", "w") as f:
    json.dump({"best_model": best_name, "results": {
        k: {m: round(v, 4) for m, v in vals.items()}
        for k, vals in summary.items()
    }}, f, indent=2)

print(f"\n[6] Best model '{best_name}' saved to models/")
print(f"    Accuracy: {results[best_name]['accuracy']:.4f}")
print("\n" + "=" * 60)
print("Training complete! Run 'python app.py' to start the web app.")
print("=" * 60)

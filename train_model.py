# ============================================================
# Customer Segmentation — Train & Save Model
# Run this ONCE before launching app.py
# ============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import kagglehub, os, pickle, json

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ── Download ──────────────────────────────────────────────────
print("Downloading dataset...")
path = kagglehub.dataset_download("hanaksoy/customer-purchasing-behaviors")
csv_file = None
for root, dirs, files in os.walk(path):
    for f in files:
        if f.endswith(".csv"):
            csv_file = os.path.join(root, f)
            break

print(f"CSV: {csv_file}")
df = pd.read_csv(csv_file)
print(df.shape, "\n", df.dtypes, "\n", df.head())

# ── Basic checks ──────────────────────────────────────────────
print(f"\nMissing: {df.isnull().sum().sum()}")
print(f"Duplicates: {df.duplicated().sum()}")
df.drop_duplicates(inplace=True)
df.dropna(inplace=True)

# ── EDA plots ─────────────────────────────────────────────────
os.makedirs("static", exist_ok=True)

num_cols = df.select_dtypes(include=np.number).columns.tolist()
fig, axes = plt.subplots(1, min(4, len(num_cols)), figsize=(16, 4))
for i, col in enumerate(num_cols[:4]):
    axes[i].hist(df[col], bins=30, color="#00bcd4", edgecolor="black", alpha=0.8)
    axes[i].set_title(col, fontsize=11)
    axes[i].set_xlabel(col)
plt.suptitle("Feature Distributions", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("static/distributions.png", dpi=120, bbox_inches="tight")
plt.close()
print("Saved: static/distributions.png")

# ── Preprocessing ─────────────────────────────────────────────
cat_cols = df.select_dtypes(include="object").columns.tolist()
le_dict = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col + "_enc"] = le.fit_transform(df[col].astype(str))
    le_dict[col] = list(le.classes_)

# Feature selection
FEATURES = []
preferred = ["annual_income","purchase_amount","purchase_frequency","loyalty_score",
             "age","purchase_amount_enc","annual_income_enc"]
for f in preferred:
    if f in df.columns:
        FEATURES.append(f)
if not FEATURES:
    FEATURES = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])][:5]

print(f"\nFeatures used: {FEATURES}")
X = df[FEATURES].copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── Elbow Method ──────────────────────────────────────────────
inertias, silhouettes = [], []
K_range = range(2, 11)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X_scaled, km.labels_))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
ax1.plot(K_range, inertias, "bo-", linewidth=2, markersize=6)
ax1.set_title("Elbow Method", fontsize=13, fontweight="bold")
ax1.set_xlabel("Number of Clusters (K)"); ax1.set_ylabel("Inertia"); ax1.grid(alpha=0.3)

ax2.plot(K_range, silhouettes, "rs-", linewidth=2, markersize=6)
ax2.set_title("Silhouette Score", fontsize=13, fontweight="bold")
ax2.set_xlabel("K"); ax2.set_ylabel("Silhouette Score"); ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("static/elbow.png", dpi=120, bbox_inches="tight")
plt.close()
print("Saved: static/elbow.png")

# Best K = highest silhouette
best_k = list(K_range)[silhouettes.index(max(silhouettes))]
print(f"\nBest K = {best_k} (silhouette={max(silhouettes):.4f})")

# ── Final Model ───────────────────────────────────────────────
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)

# ── Cluster scatter (first 2 features) ───────────────────────
colors = plt.cm.tab10(np.linspace(0, 1, best_k))
plt.figure(figsize=(9, 6))
for c in range(best_k):
    mask = df["Cluster"] == c
    plt.scatter(X_scaled[mask, 0], X_scaled[mask, 1],
                label=f"Cluster {c}", alpha=0.7, s=40, color=colors[c])
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
            c="black", marker="X", s=200, zorder=5, label="Centroids")
plt.title(f"Customer Segments (K={best_k})", fontsize=14, fontweight="bold")
plt.xlabel(FEATURES[0]); plt.ylabel(FEATURES[1] if len(FEATURES)>1 else "")
plt.legend(); plt.grid(alpha=0.2); plt.tight_layout()
plt.savefig("static/clusters.png", dpi=120, bbox_inches="tight")
plt.close()
print("Saved: static/clusters.png")

# ── Cluster summary heatmap ───────────────────────────────────
summary = df.groupby("Cluster")[FEATURES].mean()
plt.figure(figsize=(10, max(4, best_k)))
sns.heatmap(summary.T, annot=True, fmt=".1f", cmap="YlOrRd",
            linewidths=0.5, cbar_kws={"label": "Mean Value"})
plt.title("Cluster Feature Means", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("static/heatmap.png", dpi=120, bbox_inches="tight")
plt.close()
print("Saved: static/heatmap.png")

# ── Save artifacts ────────────────────────────────────────────
with open("kmeans_model.pkl",  "wb") as f: pickle.dump(kmeans,  f)
with open("scaler.pkl",        "wb") as f: pickle.dump(scaler,  f)

meta = {
    "features": FEATURES,
    "best_k":   best_k,
    "silhouette": round(max(silhouettes), 4),
    "cluster_summary": summary.round(2).to_dict(),
    "cat_encodings": le_dict
}
with open("model_meta.json", "w") as f:
    json.dump(meta, f)

print("\nSaved: kmeans_model.pkl | scaler.pkl | model_meta.json")
print(f"\nDone. Best K={best_k}, Silhouette={max(silhouettes):.4f}")
print(summary)
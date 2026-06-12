"""
Customer Segmentation - Model Training (Improved Version)
-----------------------------------------------------------
Improvements over the original version:
1. Uses Age + Annual Income + Spending Score (3 features instead of 2)
   for a richer, more realistic segmentation.
2. Features are standardized with StandardScaler before clustering
   (K-Means is distance based, so scaling matters a lot).
3. Optimal number of clusters is chosen using BOTH the Elbow Method
   (WCSS) and Silhouette Score, instead of an arbitrary fixed value.
4. Bonus model: Agglomerative (Hierarchical) Clustering is trained and
   compared with K-Means using the Silhouette Score.
5. Cluster "business labels" (Premium, Budget, etc.) are generated
   DYNAMICALLY from the cluster centers (income/spending levels)
   instead of being hardcoded to specific cluster numbers - this was
   a major bug in the original app (Cluster 1 / 0 / 2 / 3 / 4 labels
   were hardcoded and would break if the model was retrained).
6. The saved artifact bundles the scaler + model + feature list +
   cluster label mapping together, so the dashboard never has to
   guess which cluster number means what.
"""

import warnings
warnings.filterwarnings("ignore")

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage

sns.set_style("whitegrid")

# ---------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------
df = pd.read_csv("dataset/Mall_Customers.csv")
print("Dataset shape:", df.shape)
print(df.head())
print(df.isnull().sum())

# ---------------------------------------------------------------
# 2. Feature selection + scaling
# ---------------------------------------------------------------
FEATURES = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
X = df[FEATURES].copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------------------------------------------
# 3. Determine optimal number of clusters
#    - Elbow method (WCSS)
#    - Silhouette score
# ---------------------------------------------------------------
wcss = []
sil_scores = {}
K_RANGE = range(2, 11)

for k in K_RANGE:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    wcss.append(km.inertia_)
    sil_scores[k] = silhouette_score(X_scaled, labels)

# Elbow plot
plt.figure(figsize=(8, 5))
plt.plot(list(K_RANGE), wcss, marker="o")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("WCSS")
plt.title("Elbow Method")
plt.tight_layout()
plt.savefig("outputs/elbow_method.png", dpi=120)
plt.close()

# Silhouette score plot
plt.figure(figsize=(8, 5))
plt.plot(list(sil_scores.keys()), list(sil_scores.values()), marker="o", color="green")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Score vs k")
plt.tight_layout()
plt.savefig("outputs/silhouette_scores.png", dpi=120)
plt.close()

best_k = max(sil_scores, key=sil_scores.get)
print("\nSilhouette scores per k:", {k: round(v, 4) for k, v in sil_scores.items()})
print("Best k (by silhouette score):", best_k)

# ---------------------------------------------------------------
# 4. Train final K-Means model with the optimal k
# ---------------------------------------------------------------
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df["Cluster_KMeans"] = kmeans.fit_predict(X_scaled)
kmeans_sil = silhouette_score(X_scaled, df["Cluster_KMeans"])
print(f"\nK-Means (k={best_k}) Silhouette Score: {kmeans_sil:.4f}")

# ---------------------------------------------------------------
# 5. Bonus: Hierarchical (Agglomerative) Clustering for comparison
# ---------------------------------------------------------------
agglo = AgglomerativeClustering(n_clusters=best_k, linkage="ward")
df["Cluster_Hierarchical"] = agglo.fit_predict(X_scaled)
agglo_sil = silhouette_score(X_scaled, df["Cluster_Hierarchical"])
print(f"Hierarchical (k={best_k}) Silhouette Score: {agglo_sil:.4f}")

print("\nComparison:")
print(f"  K-Means       -> Silhouette: {kmeans_sil:.4f}")
print(f"  Hierarchical  -> Silhouette: {agglo_sil:.4f}")
better_model_name = "K-Means" if kmeans_sil >= agglo_sil else "Hierarchical"
print(f"  -> {better_model_name} performs (slightly) better on this dataset.")

# Dendrogram (sample for readability)
plt.figure(figsize=(10, 6))
linked = linkage(X_scaled, method="ward")
dendrogram(linked, truncate_mode="lastp", p=30, show_leaf_counts=True)
plt.title("Hierarchical Clustering Dendrogram (truncated)")
plt.xlabel("Cluster size")
plt.ylabel("Distance")
plt.tight_layout()
plt.savefig("outputs/dendrogram.png", dpi=120)
plt.close()

# ---------------------------------------------------------------
# 6. Cluster visualization (Income vs Spending, colored by cluster)
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.scatterplot(
    data=df, x="Annual Income (k$)", y="Spending Score (1-100)",
    hue="Cluster_KMeans", palette="tab10", ax=axes[0]
)
axes[0].set_title(f"K-Means Clusters (k={best_k})")

sns.scatterplot(
    data=df, x="Annual Income (k$)", y="Spending Score (1-100)",
    hue="Cluster_Hierarchical", palette="tab10", ax=axes[1]
)
axes[1].set_title(f"Hierarchical Clusters (k={best_k})")

plt.tight_layout()
plt.savefig("outputs/cluster_comparison.png", dpi=120)
plt.close()

# ---------------------------------------------------------------
# 7. Build dynamic, human-readable cluster labels (final KMeans model)
#    Based on whether a cluster's average income/spending is
#    above or below the OVERALL dataset average.
# ---------------------------------------------------------------
cluster_summary = df.groupby("Cluster_KMeans")[FEATURES].mean()
print("\nCluster summary (K-Means):\n", cluster_summary)

overall_income_mean = df["Annual Income (k$)"].mean()
overall_spending_mean = df["Spending Score (1-100)"].mean()
overall_age_mean = df["Age"].mean()

cluster_labels = {}
for cluster_id, row in cluster_summary.iterrows():
    income_level = "High" if row["Annual Income (k$)"] >= overall_income_mean else "Low"
    spending_level = "High" if row["Spending Score (1-100)"] >= overall_spending_mean else "Low"
    age_level = "Older" if row["Age"] >= overall_age_mean else "Younger"

    if income_level == "High" and spending_level == "High":
        label = "Premium Customers (High Income, High Spending)"
    elif income_level == "High" and spending_level == "Low":
        label = "Cautious High Earners (High Income, Low Spending)"
    elif income_level == "Low" and spending_level == "High":
        label = "Aspirational Spenders (Low Income, High Spending)"
    else:
        label = "Budget Customers (Low Income, Low Spending)"

    # Refine the "average" middle segment - use Age to differentiate
    if (abs(row["Annual Income (k$)"] - overall_income_mean) / overall_income_mean < 0.15
            and abs(row["Spending Score (1-100)"] - overall_spending_mean) / overall_spending_mean < 0.15):
        label = f"Average / Standard Customers ({age_level})"

    cluster_labels[int(cluster_id)] = label

print("\nDynamic cluster labels:")
for cid, lbl in cluster_labels.items():
    print(f"  Cluster {cid}: {lbl}")

# ---------------------------------------------------------------
# 8. Save the bundled model artifact
# ---------------------------------------------------------------
model_bundle = {
    "model": kmeans,
    "scaler": scaler,
    "features": FEATURES,
    "best_k": best_k,
    "cluster_labels": cluster_labels,
    "comparison": {
        "kmeans_silhouette": float(kmeans_sil),
        "hierarchical_silhouette": float(agglo_sil),
    },
}

joblib.dump(model_bundle, "models/kmeans_model.pkl")
print("\nModel bundle saved to models/kmeans_model.pkl")

# Save a small metadata json too (handy for the report)
with open("outputs/model_metadata.json", "w") as f:
    json.dump(
        {
            "best_k": best_k,
            "features": FEATURES,
            "cluster_labels": cluster_labels,
            "kmeans_silhouette": float(kmeans_sil),
            "hierarchical_silhouette": float(agglo_sil),
            "silhouette_scores_per_k": {int(k): float(v) for k, v in sil_scores.items()},
        },
        f,
        indent=2,
    )

print("\nDone.")

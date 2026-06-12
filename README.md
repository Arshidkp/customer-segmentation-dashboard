# Customer Segmentation Dashboard — Improved Version

This is an upgraded version of the original Mall Customer Segmentation project.

## Folder structure
```
Customer_Segmentation_Improved/
├── Customer_Segmentation_Improved.ipynb   # Full analysis notebook (run this first)
├── train_model.py                         # Same logic as a plain script
├── app.py                                  # Streamlit dashboard
├── dataset/Mall_Customers.csv              # Training dataset
├── models/kmeans_model.pkl                 # Saved model bundle (model+scaler+labels)
└── outputs/                                # Elbow/silhouette/dendrogram plots + metadata
```

## What changed vs. the original project

1. **Three features instead of two** — Age, Annual Income, and Spending Score are all used
   for clustering (the original used only Income & Spending).
2. **Feature scaling** — `StandardScaler` is applied before clustering. K-Means relies on
   Euclidean distance, so unscaled income (15–140) would dominate over spending score (1–100)
   and age (18–70).
3. **Data-driven choice of k** — instead of hardcoding `n_clusters=5`, the notebook computes
   the Elbow curve **and** Silhouette Score for k = 2 to 10 and picks the best (k = 6 on this
   dataset, silhouette ≈ 0.43).
4. **Bonus model implemented** — Agglomerative (Hierarchical) Clustering is trained with the
   same k and compared to K-Means via silhouette score and a dendrogram, satisfying the
   "Bonus Model" requirement in the assignment brief.
5. **Dynamic, robust business labels** — the original `app.py` had hardcoded lines like
   `"Cluster 1 : High Income, High Spending"`. If the model is ever retrained, cluster *numbers*
   can shuffle and these labels would become wrong. The new version computes each cluster's
   average income/spending/age relative to the dataset average and assigns a label
   (e.g. "Premium Customers", "Budget Customers") **automatically**.
6. **Bundled model artifact** — `kmeans_model.pkl` now stores a dictionary containing the
   trained model, the scaler, the feature list, the chosen k, and the cluster→label mapping,
   so the dashboard is self-contained and doesn't need to guess anything.
7. **Better dashboard** — two scatter plots (Income vs Spending, Age vs Spending), a segment
   profile table with customer counts, validation of uploaded CSV columns, and an expandable
   "Bonus: Hierarchical Clustering" section that re-runs and compares the bonus model live on
   whatever data you upload.

## How to run

1. (Optional) Re-train the model:
   ```bash
   python train_model.py
   ```
   This regenerates `models/kmeans_model.pkl` and the plots in `outputs/`.

2. Run the dashboard:
   ```bash
   pip install streamlit pandas numpy scikit-learn joblib matplotlib seaborn scipy
   streamlit run app.py
   ```

3. Upload `dataset/Mall_Customers.csv` (or any CSV with `Age`, `Annual Income (k$)`,
   `Spending Score (1-100)` columns) in the dashboard.

## Model comparison (on the training data)
| Model | Silhouette Score |
|---|---|
| K-Means (k=6) | ~0.428 |
| Hierarchical / Agglomerative (k=6) | ~0.420 |

K-Means performs marginally better on this dataset, but both are close — which is expected
since both rely on similar distance-based logic and `k` was chosen for K-Means.

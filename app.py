import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

st.set_page_config(page_title="Customer Segmentation Dashboard", layout="wide")

st.title("Customer Segmentation Dashboard")
st.caption(
    "K-Means clustering on Age, Annual Income & Spending Score "
    "(scaled features, optimal-k selection, dynamic segment labels)"
)

# ---------------------------------------------------------------
# Load the model bundle (model + scaler + features + cluster labels)
# ---------------------------------------------------------------
@st.cache_resource
def load_model_bundle():
    return joblib.load("models/kmeans_model.pkl")

bundle = load_model_bundle()
model = bundle["model"]
scaler = bundle["scaler"]
FEATURES = bundle["features"]
cluster_labels = bundle["cluster_labels"]
best_k = bundle["best_k"]
comparison = bundle.get("comparison", {})

uploaded_file = st.file_uploader("Upload Customer CSV", type=["csv"])

if uploaded_file:

    # -----------------------------------------------------------
    # Read & validate dataset
    # -----------------------------------------------------------
    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    missing_cols = [c for c in FEATURES if c not in df.columns]
    if missing_cols:
        st.error(
            f"The uploaded file is missing required column(s): {missing_cols}. "
            f"This model expects: {FEATURES}"
        )
        st.stop()

    if df[FEATURES].isnull().any().any():
        st.warning("Missing values detected in the feature columns — rows with NaNs will be dropped.")
        df = df.dropna(subset=FEATURES).reset_index(drop=True)

    # -----------------------------------------------------------
    # Scale features (same scaler used during training) & predict
    # -----------------------------------------------------------
    X = df[FEATURES]
    X_scaled = scaler.transform(X)

    df["Cluster"] = model.predict(X_scaled)
    df["Segment"] = df["Cluster"].map(cluster_labels)

    st.subheader("Clustered Customers")
    st.dataframe(df.head())

    # -----------------------------------------------------------
    # Cluster visualization
    # -----------------------------------------------------------
    st.subheader("Customer Segments")

    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.scatterplot(
            data=df, x="Annual Income (k$)", y="Spending Score (1-100)",
            hue="Segment", palette="tab10", ax=ax
        )
        ax.set_title("Customer Segments (Income vs Spending)")
        ax.legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
        st.pyplot(fig)

    with col2:
        fig2, ax2 = plt.subplots(figsize=(7, 5))
        sns.scatterplot(
            data=df, x="Age", y="Spending Score (1-100)",
            hue="Segment", palette="tab10", ax=ax2
        )
        ax2.set_title("Customer Segments (Age vs Spending)")
        ax2.legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
        st.pyplot(fig2)

    # -----------------------------------------------------------
    # Cluster counts
    # -----------------------------------------------------------
    st.subheader("Cluster Count")
    st.bar_chart(df["Segment"].value_counts())

    # -----------------------------------------------------------
    # Cluster summary table
    # -----------------------------------------------------------
    st.subheader("Segment Profile (Average Values)")

    cluster_summary = df.groupby("Segment")[FEATURES].mean().round(1)
    cluster_summary["Customer Count"] = df["Segment"].value_counts()
    st.dataframe(cluster_summary)

    # -----------------------------------------------------------
    # Business Insights (generated dynamically from the segment names)
    # -----------------------------------------------------------
    st.subheader("Business Insights")

    insight_style = {
        "Premium Customers (High Income, High Spending)": st.success,
        "Cautious High Earners (High Income, Low Spending)": st.warning,
        "Aspirational Spenders (Low Income, High Spending)": st.info,
        "Budget Customers (Low Income, Low Spending)": st.error,
    }

    insight_text = {
        "Premium Customers (High Income, High Spending)":
            "High income & high spending — ideal for premium products, loyalty programs, and VIP offers.",
        "Cautious High Earners (High Income, Low Spending)":
            "High income but low spending — target with personalized offers and trust-building campaigns.",
        "Aspirational Spenders (Low Income, High Spending)":
            "Lower income but high spending — engage with budget-friendly bundles and installment options.",
        "Budget Customers (Low Income, Low Spending)":
            "Low income & low spending — focus on discounts, value deals, and essential products.",
    }

    for segment_name in sorted(df["Segment"].unique()):
        count = (df["Segment"] == segment_name).sum()
        if segment_name in insight_style:
            insight_style[segment_name](
                f"**{segment_name}** ({count} customers): {insight_text[segment_name]}"
            )
        else:
            st.info(f"**{segment_name}** ({count} customers): A moderate-value segment — "
                    f"general marketing and retention campaigns are most effective here.")

    # -----------------------------------------------------------
    # Bonus: Hierarchical Clustering comparison (on this dataset)
    # -----------------------------------------------------------
    with st.expander("Bonus: Compare with Hierarchical (Agglomerative) Clustering"):
        st.write(
            "This refits Agglomerative Clustering on the *uploaded* data with the same "
            f"number of clusters (k={best_k}) used for K-Means, and compares silhouette scores."
        )

        agglo = AgglomerativeClustering(n_clusters=best_k, linkage="ward")
        df["Cluster_Hierarchical"] = agglo.fit_predict(X_scaled)

        kmeans_sil = silhouette_score(X_scaled, df["Cluster"])
        agglo_sil = silhouette_score(X_scaled, df["Cluster_Hierarchical"])

        m1, m2 = st.columns(2)
        m1.metric("K-Means Silhouette Score", f"{kmeans_sil:.3f}")
        m2.metric("Hierarchical Silhouette Score", f"{agglo_sil:.3f}")

        if comparison:
            st.caption(
                f"On the original training data: K-Means = {comparison.get('kmeans_silhouette', 0):.3f}, "
                f"Hierarchical = {comparison.get('hierarchical_silhouette', 0):.3f}."
            )

        fig3, ax3 = plt.subplots(figsize=(7, 5))
        sns.scatterplot(
            data=df, x="Annual Income (k$)", y="Spending Score (1-100)",
            hue="Cluster_Hierarchical", palette="tab10", ax=ax3
        )
        ax3.set_title(f"Hierarchical Clusters (k={best_k})")
        st.pyplot(fig3)

else:
    st.info("Upload a CSV with columns: " + ", ".join(FEATURES) + " (plus any other columns you like).")

import streamlit as st
import numpy as np
import pickle
import json
import pandas as pd

# ── Load artifacts ─────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open("model/kmeans_model.pkl", "rb") as f:
        kmeans = pickle.load(f)
    with open("model/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("model/model_meta.json") as f:
        meta = json.load(f)
    return kmeans, scaler, meta

kmeans, scaler, meta = load_artifacts()

# ── Cluster Labels (K=6) ───────────────────────────────────
cluster_labels = {
    0: ("💎 VIP Customers", "High income, highly loyal, frequent buyers"),
    1: ("🌱 Emerging Customers", "Young customers with moderate spending and low loyalty"),
    2: ("📈 Growth Customers", "Increasing engagement and spending"),
    3: ("🔄 Regular Customers", "Consistent moderate behavior"),
    4: ("⭐ Premium Customers", "High spenders with good loyalty"),
    5: ("💸 Budget Customers", "Low income, low spending, low engagement")
}

# ── UI Setup ───────────────────────────────────────────────
st.set_page_config(page_title="Customer Segmentation", page_icon="📊")

st.title("📊 Customer Segmentation (K-Means)")
st.markdown("Predict customer segment based on purchasing behavior")

features = meta.get("features", [])

st.subheader("Enter Customer Details")

# ── Input Layout ───────────────────────────────────────────
col1, col2 = st.columns(2)
inputs = []

for i, f in enumerate(features):
    with (col1 if i % 2 == 0 else col2):
        val = st.number_input(
            f.replace("_", " ").title(),
            value=100.0,
            step=10.0
        )
        inputs.append(val)

st.divider()

# ── Prediction ─────────────────────────────────────────────
if st.button("🔍 Predict Segment", use_container_width=True):
    try:
        row = np.array([inputs])
        row_scaled = scaler.transform(row)
        cluster = int(kmeans.predict(row_scaled)[0])

        label, desc = cluster_labels.get(cluster, ("Customer Segment", ""))

        # 🎯 Result Section
        st.markdown("## 🎯 Prediction Result")
        st.success(label)
        st.markdown(f"👉 Assigned to **Cluster {cluster}**")
        st.info(desc)

        st.info("📌 Tip: Customers in this segment can be targeted with personalized strategies.")

        # 📌 Input Summary (table format)
        st.markdown("## 📌 Input Summary")
        summary = dict(zip(features, inputs))
        summary_df = pd.DataFrame(summary.items(), columns=["Feature", "Value"])
        st.dataframe(summary_df, hide_index=True)

        # 📊 Cluster Insights
        st.markdown("## 📊 Cluster Insights")

        summary_data = meta.get("cluster_summary", {})

        if summary_data:
            df = pd.DataFrame(summary_data)

            # FIXED highlight (int comparison)
            def highlight_cluster(row):
                return [
                    'background-color: #90ee90; font-weight: bold'
                    if int(row.name) == cluster else ''
                    for _ in row
                ]

            st.dataframe(df.style.apply(highlight_cluster, axis=1))

    except Exception as e:
        st.error(f"Error: {e}")

# ── VISUALIZATION SECTION ──────────────────────────────────
st.markdown("---")
st.markdown("## 📊 Data Visualizations")

st.info("📍 These plots show how customers are grouped and how features influence segmentation.")

tab1, tab2, tab3, tab4 = st.tabs([
    "📍 Cluster Plot",
    "📉 Elbow Method",
    "🔥 Heatmap",
    "📊 Distributions"
])

with tab1:
    st.success("You can locate your cluster in this plot.")
    st.image("static/clusters.png", caption="Customer Segments (K-Means)", use_container_width=True)

with tab2:
    st.image("static/elbow.png", caption="Elbow Method for Optimal K", use_container_width=True)

with tab3:
    st.image("static/heatmap.png", caption="Cluster Feature Heatmap", use_container_width=True)

with tab4:
    st.image("static/distributions.png", caption="Feature Distributions", use_container_width=True)
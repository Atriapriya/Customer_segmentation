import streamlit as st
import numpy as np
import pickle
import json

# Load artifacts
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

st.title("📊 Customer Segmentation (K-Means)")

features = meta.get("features", [])

inputs = []

st.subheader("Enter Customer Details")

for f in features:
    val = st.number_input(f.replace("_", " ").title(), value=0.0)
    inputs.append(val)

if st.button("Predict Segment"):
    try:
        row = np.array([inputs])
        row_scaled = scaler.transform(row)
        cluster = int(kmeans.predict(row_scaled)[0])

        st.success(f"🎯 Customer belongs to Cluster: {cluster}")

    except Exception as e:
        st.error(f"Error: {e}")
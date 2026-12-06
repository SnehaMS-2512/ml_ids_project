import sys
import os
import json
import joblib
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st

# Allow importing from src/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from preprocess import load_and_preprocess
from feature_select import transform_features

st.set_page_config(page_title="ML-IDS Threat Dashboard", layout="wide")
st.title("Intrusion Detection System & Attack Classification Dashboard")


@st.cache_resource
def load_artifacts():
    model = joblib.load("models/best_model.joblib")
    prep = joblib.load("models/preprocess_objects.joblib")
    sel = joblib.load("models/feature_selector.joblib")
    with open("models/metrics.json", "r") as f:
        metrics = json.load(f)
    return model, prep, sel, metrics


model, prep_objects, selector_bundle, summary = load_artifacts()
classes = summary["classes"]

# --- Section 1: Model Performance Overview ---
st.header("1. Classifier Comparison & Evaluation Metrics")
metrics_df = pd.DataFrame(summary["metrics"]).T
st.dataframe(metrics_df, use_container_width=True)

col1, col2 = st.columns(2)
with col1:
    st.subheader(f"Best Model: {summary['best_model']}")
    st.bar_chart(metrics_df[["Accuracy", "Precision", "Recall", "F1-Score"]])

with col2:
    st.subheader("Confusion Matrix (Best Model)")
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(
        summary["best_confusion_matrix"],
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)

# --- Section 2: Real-Time Traffic Detection ---
st.header("2. Live Traffic Analysis & Threat Alerts")
uploaded_file = st.file_uploader(
    "Upload NSL-KDD formatted traffic file (e.g., KDDTest+.txt or CSV)", type=["txt", "csv"]
)

if uploaded_file is not None:
    temp_path = "data/temp_upload.txt"
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    X_scaled, _, _ = load_and_preprocess(temp_path, fit_objects=prep_objects)
    X_sel = transform_features(X_scaled, selector_bundle)
    preds = model.predict(X_sel)
    pred_labels = prep_objects["label_encoder"].inverse_transform(preds)

    results_df = pd.DataFrame({"Predicted Class": pred_labels})
    attack_counts = results_df["Predicted Class"].value_counts()

    total_flows = len(pred_labels)
    total_attacks = int((pred_labels != "Normal").sum())

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Flows Analyzed", total_flows)
    m2.metric("Normal Traffic", total_flows - total_attacks)
    m3.metric("Malicious Alerts", total_attacks)

    if total_attacks > 0:
        st.error(f"ALERT: {total_attacks} malicious network flows detected!")
    else:
        st.success("All analyzed network traffic appears normal.")

    st.subheader("Detected Attack Distribution")
    st.bar_chart(attack_counts)
    st.dataframe(results_df.head(100), use_container_width=True)
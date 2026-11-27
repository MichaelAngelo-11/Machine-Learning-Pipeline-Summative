"""Streamlit dashboard. Run:  streamlit run dashboard/app.py"""
import os
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import plotly.express as px
import requests
import soundfile as sf
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
TRAIN = Path(__file__).resolve().parent.parent / "data" / "train"

st.set_page_config(page_title="Audio Classifier", layout="wide")
st.title("Audio Classification and Intelligent Monitoring System")
tab_mon, tab_viz, tab_pred, tab_re = st.tabs(
    ["Monitoring", "Data visualizations", "Prediction", "Retraining"])


def api_get(path):
    try:
        r = requests.get(f"{API}{path}", timeout=10)
        return r.json() if r.ok else None
    except requests.RequestException:
        return None


@st.cache_data(show_spinner="Analysing audio files...")
def dataset_features():
    rows = []
    for wav in TRAIN.rglob("*.wav"):
        y, sr = librosa.load(wav, sr=None)
        rows.append({"class": wav.parent.name, "duration": len(y) / sr,
                     "rms": float(np.sqrt(np.mean(y ** 2)))})
    return pd.DataFrame(rows)


with tab_mon:
    health, metrics = api_get("/health"), api_get("/metrics")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("API status", "Online" if health else "Offline")
    seconds = int(health.get("uptime_seconds", 0)) if health else 0
    uptime_text = (f"{seconds // 3600}h {seconds % 3600 // 60}m" if seconds >= 3600
                   else f"{seconds // 60}m {seconds % 60}s")
    c2.metric("API uptime", uptime_text)
    if metrics:
        c3.metric("Model version", metrics.get("version"))
        c4.metric("Last trained", metrics.get("trained_at"))
        validation_accuracy = metrics.get("validation_accuracy", metrics["accuracy"])
        c5.metric("Validation accuracy", f"{validation_accuracy:.2%}")
        st.write({k: round(metrics[k], 3) for k in ("precision", "recall", "f1")})
        cm = pd.DataFrame(metrics["confusion_matrix"], index=metrics["classes"],
                          columns=metrics["classes"])
        st.plotly_chart(px.imshow(cm, text_auto=True, title="Confusion matrix",
                                  labels=dict(x="Predicted", y="Actual")))

with tab_viz:
    df = dataset_features()
    if df.empty:
        st.info("No training data found in data/train.")
    else:
        counts = df["class"].value_counts().reset_index()
        st.plotly_chart(px.bar(counts, x="class", y="count", title="Recordings per class"))
        st.caption("Shows class balance; large imbalance can bias the model.")
        st.plotly_chart(px.histogram(df, x="duration", title="Audio duration (s)"))
        st.caption("Consistent durations mean padding/trimming loses little information.")
        st.plotly_chart(px.box(df, x="class", y="rms", title="RMS energy by class"))
        st.caption("Shows which classes are louder; loudness may help separate classes.")

with tab_pred:
    up = st.file_uploader("Upload a .wav file", type=["wav"], key="pred")
    if up:
        st.audio(up)
        if st.button("Predict"):
            r = requests.post(f"{API}/predict", files={"file": (up.name, up.getvalue())})
            if r.ok:
                out = r.json()
                st.success(f"{out['class']} ({out['confidence']:.1%} confidence)")
                st.bar_chart(pd.Series(out["probabilities"]))
            else:
                st.error(r.text)

with tab_re:
    classes = (api_get("/metrics") or {}).get("classes", [])
    label = st.selectbox("Class label for these files", classes)
    ups = st.file_uploader("Upload labelled .wav files", type=["wav"],
                           accept_multiple_files=True, key="re")
    if ups and st.button("Upload data"):
        r = requests.post(f"{API}/upload-data", data={"label": label},
                          files=[("files", (u.name, u.getvalue())) for u in ups])
        st.write(r.json())
    recorded = api_get("/uploads")
    if recorded and recorded["uploads"]:
        st.subheader("Recorded uploads (database)")
        st.dataframe(pd.DataFrame(recorded["uploads"]))
    if st.button("Retrain model"):
        st.write(requests.post(f"{API}/retrain").json())
    if st.button("Refresh retraining status"):
        st.write(api_get("/retrain/status"))

"""Load the saved model once and predict on audio files."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from preprocessing import preprocess_file  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "audio_model.keras"
META_PATH = ROOT / "models" / "metadata.json"

_model = None


def model_available():
    return MODEL_PATH.exists() and META_PATH.exists()


def get_metadata():
    return json.loads(META_PATH.read_text()) if META_PATH.exists() else {}


def get_model(reload=False):
    global _model
    if _model is None or reload:
        from tensorflow import keras
        _model = keras.models.load_model(MODEL_PATH)
    return _model


def predict(path_or_file):
    classes = get_metadata()["classes"]
    x = preprocess_file(path_or_file)[np.newaxis, ...]
    probs = get_model().predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    return {
        "class": classes[idx],
        "confidence": float(probs[idx]),
        "probabilities": {c: float(p) for c, p in zip(classes, probs)},
    }

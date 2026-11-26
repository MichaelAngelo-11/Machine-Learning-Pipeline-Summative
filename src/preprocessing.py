"""Audio loading, trimming/padding and Mel-spectrogram generation."""
from pathlib import Path

import librosa
import numpy as np

SR = 22050
DURATION = 5.0
N_SAMPLES = int(SR * DURATION)
N_MELS = 64
HOP = 512


def load_audio(path_or_file):
    """Load audio as mono at SR, trim silence, then pad/crop to fixed length."""
    y, _ = librosa.load(path_or_file, sr=SR, mono=True)
    y, _ = librosa.effects.trim(y, top_db=30)
    if len(y) < N_SAMPLES:
        y = np.pad(y, (0, N_SAMPLES - len(y)))
    return y[:N_SAMPLES]


def to_mel(y):
    """Return a log-Mel spectrogram shaped (n_mels, frames, 1), scaled to ~[0, 1]."""
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=N_MELS, hop_length=HOP)
    db = librosa.power_to_db(mel, ref=np.max)
    db = (db + 80.0) / 80.0
    return db[..., np.newaxis].astype("float32")


def preprocess_file(path_or_file):
    return to_mel(load_audio(path_or_file))


def load_dataset(folder, class_names=None):
    """Load data/<split>/<class>/*.wav into (X, y, class_names)."""
    folder = Path(folder)
    if class_names is None:
        class_names = sorted(p.name for p in folder.iterdir() if p.is_dir())
    X, y = [], []
    for idx, name in enumerate(class_names):
        for wav in sorted((folder / name).glob("*.wav")):
            X.append(preprocess_file(str(wav)))
            y.append(idx)
    return np.array(X), np.array(y), class_names


def load_fold_split(folder, validation_fold=4, class_names=None):
    """Load ESC-50 folds with one source-separated fold reserved for validation."""
    folder = Path(folder)
    X, y, class_names = load_dataset(folder, class_names)
    files = [
        wav
        for name in class_names
        for wav in sorted((folder / name).glob("*.wav"))
    ]
    if len(files) != len(y):
        raise ValueError("Audio file list does not match the loaded dataset.")

    folds = []
    for wav in files:
        parts = wav.stem.split("-")
        is_esc50 = (
            len(parts) == 4
            and parts[0].isdigit()
            and parts[1].isdigit()
            and parts[2].isalpha()
            and parts[3].isdigit()
        )
        folds.append(int(parts[0]) if is_esc50 else None)

    validation_mask = np.array([fold == validation_fold for fold in folds])
    if not validation_mask.any() or validation_mask.all():
        raise ValueError(
            f"Expected ESC-50 fold {validation_fold} alongside training data."
        )
    return (
        X[~validation_mask],
        y[~validation_mask],
        X[validation_mask],
        y[validation_mask],
        class_names,
    )

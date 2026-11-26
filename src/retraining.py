"""Retrain on fitting folds plus newly uploaded labelled data.

The existing model is only replaced if fold-4 validation accuracy is at least
as good as the old one (minus MIN_GAIN tolerance).
"""
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tensorflow import keras  # noqa: E402

from evaluation import evaluate  # noqa: E402
from preprocessing import load_dataset, load_fold_split  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "audio_model.keras"
META_PATH = ROOT / "models" / "metadata.json"
NEW_DATA = ROOT / "data" / "new_data"
TRAIN = ROOT / "data" / "train"
MIN_GAIN = 0.0  # new validation accuracy must be >= old accuracy + MIN_GAIN


def retrain(epochs=15):
    meta = json.loads(META_PATH.read_text())
    classes = meta["classes"]

    new_files = [
        wav
        for name in classes
        for wav in sorted((NEW_DATA / name).glob("*.wav"))
    ] if NEW_DATA.exists() else []
    if not new_files:
        return {"status": "skipped", "message": "No new data found in data/new_data."}
    X_new, y_new, _ = load_dataset(NEW_DATA, classes)
    if not len(X_new):
        return {"status": "skipped", "message": "No labelled WAV files found in data/new_data."}
    X_fit, y_fit, X_val, y_val, _ = load_fold_split(
        TRAIN, validation_fold=4, class_names=classes
    )
    X_fit, y_fit = np.concatenate([X_fit, X_new]), np.concatenate([y_fit, y_new])

    old_model = keras.models.load_model(MODEL_PATH)
    old_acc = evaluate(old_model, X_val, y_val, classes)["accuracy"]

    # Fine-tune a copy of the current model with a lower learning rate.
    candidate = keras.models.clone_model(old_model)
    candidate.set_weights(old_model.get_weights())
    candidate.compile(optimizer=keras.optimizers.Adam(3e-4),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    candidate.fit(X_fit, y_fit, epochs=epochs, batch_size=16,
                  validation_data=(X_val, y_val),
                  verbose=0,
                  callbacks=[keras.callbacks.EarlyStopping(
                      monitor="val_accuracy", mode="max", patience=5,
                      restore_best_weights=True)])
    res = evaluate(candidate, X_val, y_val, classes)

    if res["accuracy"] >= old_acc + MIN_GAIN:
        candidate.save(MODEL_PATH)
        meta.update({
            "version": meta.get("version", 1) + 1,
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "validation_fold": 4,
            "validation_accuracy": res["accuracy"],
            "accuracy": res["accuracy"], "precision": res["precision"],
            "recall": res["recall"], "f1": res["f1"],
            "confusion_matrix": res["confusion_matrix"],
        })
        META_PATH.write_text(json.dumps(meta, indent=2))
        for wav in new_files:
            dest = TRAIN / wav.parent.name
            dest.mkdir(parents=True, exist_ok=True)
            shutil.move(str(wav), dest / f"uploaded_{uuid4().hex}_{wav.name}")
        return {"status": "accepted", "old_accuracy": old_acc,
                "new_accuracy": res["accuracy"], "version": meta["version"]}
    return {"status": "rejected", "old_accuracy": old_acc,
            "new_accuracy": res["accuracy"],
            "message": "Validation accuracy did not improve; previous model kept."}

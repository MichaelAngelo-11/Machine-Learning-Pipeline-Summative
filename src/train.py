"""Initial training. Run from project root:  python src/train.py"""
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tensorflow import keras  # noqa: E402

from evaluation import evaluate  # noqa: E402
from model import build_model  # noqa: E402
from preprocessing import load_fold_split  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "audio_model.keras"
META_PATH = ROOT / "models" / "metadata.json"


def save_plots(history, cm, classes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(history.history["accuracy"], label="train")
    ax[0].plot(history.history["val_accuracy"], label="validation")
    ax[0].set_title("Accuracy"); ax[0].set_xlabel("Epoch"); ax[0].legend()
    ax[1].plot(history.history["loss"], label="train")
    ax[1].plot(history.history["val_loss"], label="validation")
    ax[1].set_title("Loss"); ax[1].set_xlabel("Epoch"); ax[1].legend()
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "training_history.png", dpi=150)
    plt.close(fig)

    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Fold 4 validation confusion matrix")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def main(epochs=50):
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    keras.utils.set_random_seed(42)
    X_fit, y_fit, X_val, y_val, classes = load_fold_split(
        ROOT / "data" / "train", validation_fold=4
    )
    print("Fit:", X_fit.shape, "Validation:", X_val.shape, "(ESC-50 fold 4)")

    model = build_model(X_fit.shape[1:], len(classes))
    history = model.fit(
        X_fit, y_fit, validation_data=(X_val, y_val), epochs=epochs, batch_size=16,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_accuracy", mode="max", patience=10, restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", patience=4, factor=0.5, min_lr=1e-5
            ),
        ],
    )
    res = evaluate(model, X_val, y_val, classes)
    print("Fold 4 validation report:")
    print(res["report"])
    save_plots(history, res["confusion_matrix"], classes)
    model.save(MODEL_PATH)
    meta = {
        "version": 1,
        "classes": classes,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "validation_fold": 4,
        "validation_accuracy": res["accuracy"],
        "accuracy": res["accuracy"], "precision": res["precision"],
        "recall": res["recall"], "f1": res["f1"],
        "confusion_matrix": res["confusion_matrix"],
    }
    META_PATH.write_text(json.dumps(meta, indent=2))
    print("Saved", MODEL_PATH)


if __name__ == "__main__":
    main()

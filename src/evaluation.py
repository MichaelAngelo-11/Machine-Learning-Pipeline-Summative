"""Model evaluation: accuracy, precision/recall/F1, confusion matrix."""
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)


def evaluate(model, X, y, class_names):
    probs = model.predict(X, verbose=0)
    pred = np.argmax(probs, axis=1)
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="weighted", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
        "report": classification_report(
            y, pred, target_names=class_names, zero_division=0
        ),
    }

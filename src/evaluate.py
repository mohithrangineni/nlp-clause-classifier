"""Evaluation: F1, accuracy, classification report, confusion matrix.

Run:  python -m src.evaluate [--model models/clause_classifier.pkl]
Produces outputs/metrics.json and outputs/confusion_matrix.png
(and prints the same numbers to stdout).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)


def evaluate_classifier(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    labels = sorted(pd.Series(y_test).unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_test, y_pred, average="weighted")),
        "labels": labels,
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_test, y_pred, output_dict=True, zero_division=0),
    }


def plot_confusion_matrix(cm, labels, out_path: Path) -> None:
    import numpy as np
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion matrix — synthetic clause classifier")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center",
                    color="white" if cm[i][j] > max(1, cm.max() // 2) else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/clause_classifier.pkl")
    parser.add_argument("--data", default="data/clauses.csv")
    parser.add_argument("--out", default="outputs")
    args = parser.parse_args()

    from sklearn.model_selection import train_test_split
    model = joblib.load(args.model)
    df = pd.read_csv(args.data)
    _, X_test, _, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42,
        stratify=df["label"])
    metrics = evaluate_classifier(model, X_test, y_test)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    plot_confusion_matrix(metrics["confusion_matrix"], metrics["labels"],
                          out / "confusion_matrix.png")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro-F1: {metrics['f1_macro']:.4f}")
    print(f"Weighted-F1: {metrics['f1_weighted']:.4f}")
    print(classification_report(y_test, model.predict(X_test)))
    print(f"Wrote {out / 'metrics.json'} and {out / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()

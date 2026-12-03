"""Train the baseline clause classifier (TF-IDF + logistic regression).

Default path is deliberately light so it runs on CPU in under a minute
with no model download. The Transformers / FinBERT path lives in
``src/finbert.py`` and is optional — see README.md.

Run:
    python -m src.train [--data data/clauses.csv] [--out models] [--no-mlflow]
    python -m src.train --finbert   # documented, requires torch + transformers + peft
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.anomaly import train_anomaly_model
from src.evaluate import evaluate_classifier

# MLflow is optional: training still works (and is still tested) without it.
try:
    import mlflow
    import mlflow.sklearn
    _MLFLOW_AVAILABLE = True
except ImportError:  # pragma: no cover
    mlflow = None  # type: ignore
    _MLFLOW_AVAILABLE = False


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=2000,
                                  sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced",
                                   C=1.0, solver="lbfgs")),
    ])


def train(data_path: Path, out_dir: Path, use_mlflow: bool = True,
          test_size: float = 0.2, seed: int = 42) -> dict:
    df = pd.read_csv(data_path)
    assert {"text", "label"}.issubset(df.columns), "CSV needs text,label columns"
    assert df["text"].notna().all() and (df["text"].str.strip() != "").all()
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=test_size, random_state=seed,
        stratify=df["label"])
    model = build_pipeline()
    model.fit(X_train, y_train)

    metrics = evaluate_classifier(model, X_test, y_test)
    print(f"Test accuracy: {metrics['accuracy']:.4f}  "
          f"macro-F1: {metrics['f1_macro']:.4f}  weighted-F1: {metrics['f1_weighted']:.4f}")
    print(classification_report(y_test, model.predict(X_test)))

    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_dir / "clause_classifier.pkl")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Anomaly model on the synthetic accounts, if present next to the clauses.
    accounts_path = data_path.parent / "synthetic_accounts.csv"
    if accounts_path.exists():
        anomaly = train_anomaly_model(pd.read_csv(accounts_path))
        joblib.dump(anomaly["model"], out_dir / "anomaly_model.pkl")
        (out_dir / "anomaly_metrics.json").write_text(
            json.dumps(anomaly["metrics"], indent=2))
        print(f"Anomaly model: {anomaly['metrics']}")
        metrics["anomaly"] = anomaly["metrics"]

    if use_mlflow and _MLFLOW_AVAILABLE:
        # MLflow 3.x: the plain file store (./mlruns) is in maintenance mode,
        # so use a local SQLite backend (mlflow.db) instead. Tracking must
        # never crash training — a tracking failure is a warning, not an error.
        try:
            mlflow.set_tracking_uri(f"sqlite:///{(Path.cwd() / 'mlflow.db').resolve()}")
            mlflow.set_experiment("clause-classifier-baseline")
            with mlflow.start_run(run_name="tfidf-logreg-baseline"):
                mlflow.log_params({"model": "tfidf-logreg", "ngram_range": "1-2",
                                   "max_features": 2000, "C": 1.0,
                                   "test_size": test_size, "seed": seed,
                                   "n_train": len(X_train), "n_test": len(X_test)})
                mlflow.log_metrics({"accuracy": metrics["accuracy"],
                                    "f1_macro": metrics["f1_macro"],
                                    "f1_weighted": metrics["f1_weighted"]})
                mlflow.sklearn.log_model(model, name="clause_classifier")
                mlflow.log_artifact(str(out_dir / "metrics.json"))
            print("Logged run to MLflow (mlflow.db) — view with: mlflow ui")
        except Exception as exc:  # pragma: no cover
            print(f"Warning: MLflow tracking failed ({exc}); model/metrics were still saved.")
    elif use_mlflow:
        print("MLflow not installed — skipping tracking (install it to enable).")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/clauses.csv")
    parser.add_argument("--out", default="models")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--finbert", action="store_true",
                        help="Use the FinBERT path instead (see src/finbert.py).")
    args = parser.parse_args()
    if args.finbert:
        from src.finbert import train_finbert  # lazy import
        train_finbert(Path(args.data))
        return
    train(Path(args.data), Path(args.out), use_mlflow=not args.no_mlflow)


if __name__ == "__main__":
    main()

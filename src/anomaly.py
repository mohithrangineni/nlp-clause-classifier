"""Anomaly detection on synthetic account data (scikit-learn).

IsolationForest trained on the *normal* synthetic accounts only; the
injected synthetic anomalies are held out for scoring. The ground-truth
``is_anomaly`` column is never used as a training feature.
"""
from __future__ import annotations

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, recall_score

FEATURES = ["monthly_amount", "transaction_count", "avg_balance", "days_late"]


def train_anomaly_model(df: pd.DataFrame, contamination: float = 0.05,
                        seed: int = 42) -> dict:
    normal = df[df["is_anomaly"] == 0]
    model = IsolationForest(contamination=contamination, random_state=seed,
                            n_estimators=200)
    model.fit(normal[FEATURES])
    # Score everything: -1 = anomaly, 1 = normal (sklearn convention).
    preds = model.predict(df[FEATURES])
    flagged = (preds == -1).astype(int)
    metrics = {
        "n_accounts": int(len(df)),
        "n_true_anomalies": int(df["is_anomaly"].sum()),
        "n_flagged": int(flagged.sum()),
        "anomaly_recall": float(recall_score(df["is_anomaly"], flagged, zero_division=0)),
        "features": FEATURES,
        "contamination": contamination,
    }
    return {"model": model, "metrics": metrics}


def score_accounts(model, df: pd.DataFrame) -> pd.DataFrame:
    """Return df with an anomaly score (lower = more anomalous) and flag."""
    out = df.copy()
    out["anomaly_score"] = model.decision_function(df[FEATURES])
    out["is_flagged"] = (model.predict(df[FEATURES]) == -1).astype(int)
    return out.sort_values("anomaly_score")

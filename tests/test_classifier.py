"""Tests for the clause classifier — CPU baseline only, no downloads."""
from pathlib import Path

import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from src.data_generator import generate_clauses
from src.evaluate import evaluate_classifier
from src.predict import predict
from src.train import build_pipeline

ROOT = Path(__file__).resolve().parents[1]


def test_dataset_shape_and_labels():
    df = generate_clauses()
    assert len(df) == 120
    assert set(df["label"]) == {
        "interest_rate", "repayment", "fees_charges",
        "default_termination", "collateral", "disclosure_privacy"}
    assert df.groupby("label").size().eq(20).all()
    assert df["text"].str.strip().ne("").all()


def test_dataset_csv_matches_generator():
    csv = pd.read_csv(ROOT / "data" / "clauses.csv")
    assert len(csv) == 120
    assert set(csv["label"]) == set(generate_clauses()["label"])


def test_baseline_trains_and_beats_chance():
    df = generate_clauses()
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"])
    model = build_pipeline()
    model.fit(X_train, y_train)
    metrics = evaluate_classifier(model, X_test, y_test)
    # 6 classes => chance accuracy ~0.17; the synthetic clauses are
    # deliberately separable, so the bar here is 0.80 macro-F1.
    assert metrics["f1_macro"] >= 0.80
    assert metrics["accuracy"] >= 0.80
    assert len(metrics["confusion_matrix"]) == 6


def test_predict_known_clauses():
    df = generate_clauses()
    model = build_pipeline()
    model.fit(df["text"], df["label"])
    results = predict(model, [
        "Interest accrues at 5% per year on the outstanding balance.",
        "A late payment fee of $35 applies if a repayment is overdue.",
        "The loan is secured by a charge over the property described in the schedule.",
    ])
    assert [r["label"] for r in results] == [
        "interest_rate", "fees_charges", "collateral"]
    for r in results:
        assert 0.0 <= r["confidence"] <= 1.0
        assert abs(sum(r["probabilities"].values()) - 1.0) < 1e-6


def test_finbert_path_fails_clearly_without_optional_deps():
    # In the default env torch/transformers are not installed; the module
    # must raise a helpful RuntimeError, not an ImportError at import time.
    import src.finbert as fb
    try:
        import transformers  # noqa
        pytest.skip("transformers installed — FinBERT path is available here")
    except ImportError:
        with pytest.raises(RuntimeError, match="optional dependencies"):
            fb.finbert_sentiment(["Interest accrues at 5% per year."])

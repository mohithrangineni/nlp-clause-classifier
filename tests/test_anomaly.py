"""Tests for the synthetic-account anomaly detector."""
from src.anomaly import score_accounts, train_anomaly_model
from src.data_generator import generate_accounts


def test_accounts_shape():
    df = generate_accounts()
    assert len(df) == 210
    assert int(df["is_anomaly"].sum()) == 10
    assert df["is_anomaly"].isin([0, 1]).all()


def test_anomaly_model_flags_most_injected_anomalies():
    df = generate_accounts()
    result = train_anomaly_model(df)
    # Injected anomalies are far out-of-range, so recall should be high.
    assert result["metrics"]["anomaly_recall"] >= 0.7
    assert result["metrics"]["n_flagged"] >= 5


def test_score_accounts_ranks_anomalies_lowest():
    df = generate_accounts()
    model = train_anomaly_model(df)["model"]
    scored = score_accounts(model, df)
    # The 5 most anomalous rows should be mostly true anomalies.
    assert int(scored.head(5)["is_anomaly"].sum()) >= 3
    assert "anomaly_score" in scored.columns and "is_flagged" in scored.columns

"""Tests that the synthetic data is deterministic and contains no real data."""
from src.data_generator import generate_accounts, generate_clauses


def test_generator_is_deterministic():
    assert generate_clauses().equals(generate_clauses())
    assert generate_accounts().equals(generate_accounts())


def test_no_real_personal_data_markers():
    # Synthetic data must not contain real-looking emails, phone numbers
    # or names. This is a guardrail, not a guarantee — keep it simple.
    for df in (generate_clauses(), generate_accounts()):
        text = " ".join(df.astype(str).values.ravel())
        assert "@" not in text
        assert "Barclays" not in text
        assert "JPMorgan" not in text
        assert "Cybage" not in text

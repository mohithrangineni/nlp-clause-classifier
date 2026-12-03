"""Streamlit demo: classify a financial clause, explore synthetic accounts.

Run:  streamlit run app.py
Requires a trained model (run ``python -m src.train`` first) — if none is
found the app trains the light CPU baseline in-memory and says so.
All data shown is synthetic, written for this portfolio project.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.anomaly import FEATURES, score_accounts
from src.data_generator import generate_accounts, generate_clauses
from src.train import build_pipeline

MODEL_PATH = Path("models/clause_classifier.pkl")
ANOMALY_PATH = Path("models/anomaly_model.pkl")
LABELS = {
    "interest_rate": "Interest Rate",
    "repayment": "Repayment Terms",
    "fees_charges": "Fees & Charges",
    "default_termination": "Default & Termination",
    "collateral": "Collateral & Security",
    "disclosure_privacy": "Disclosure & Privacy",
}
EXAMPLES = {
    "Interest Rate": "Interest accrues daily on the outstanding balance at a variable rate of 5.25% per year.",
    "Repayment Terms": "The borrower will repay the loan in 36 equal monthly instalments starting next month.",
    "Fees & Charges": "A late payment fee of $35 applies if a repayment is more than 7 days overdue.",
    "Default & Termination": "If the borrower misses 3 consecutive repayments, the loan is in default.",
    "Collateral & Security": "The loan is secured by a charge over the property described in the schedule.",
    "Disclosure & Privacy": "Personal data will not be shared with third parties except as described in the privacy notice.",
}


@st.cache_resource
def load_classifier():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH), "Loaded trained model from models/clause_classifier.pkl"
    df = generate_clauses()
    model = build_pipeline()
    model.fit(df["text"], df["label"])
    return model, "No saved model found — trained the CPU baseline in-memory on the synthetic data."


@st.cache_resource
def load_anomaly_model():
    if ANOMALY_PATH.exists():
        return joblib.load(ANOMALY_PATH)
    from src.anomaly import train_anomaly_model
    return train_anomaly_model(generate_accounts())["model"]


st.set_page_config(page_title="Financial Clause Classifier", layout="wide")
st.title("Financial Clause Classifier & Anomaly Detection")
st.caption("Synthetic data only.")

tab_clf, tab_anom, tab_data = st.tabs(
    ["Classify a clause", "Anomaly detection", "Synthetic data"])

with tab_clf:
    model, note = load_classifier()
    st.info(note)
    example = st.selectbox("Try an example clause", [""] + list(EXAMPLES))
    text = st.text_area("Clause text", value=EXAMPLES.get(example, ""), height=100)
    if st.button("Classify", type="primary") and text.strip():
        from src.predict import predict
        result = predict(model, [text])[0]
        st.success(f"**{LABELS[result['label']]}** — confidence {result['confidence']:.2f}")
        st.bar_chart(pd.Series(result["probabilities"]).rename(LABELS))
        with st.expander("All class probabilities"):
            st.json({LABELS[k]: round(v, 4) for k, v in result["probabilities"].items()})

with tab_anom:
    st.subheader("Synthetic account anomaly detection (IsolationForest)")
    st.write("Accounts are synthetic. The model was trained on normal accounts only; "
             "flagged rows are the most out-of-range on amount, transaction count, "
             "balance and days late.")
    accounts = generate_accounts()
    scored = score_accounts(load_anomaly_model(), accounts)
    st.metric("Accounts", len(scored))
    st.metric("Flagged as anomalous", int(scored["is_flagged"].sum()))
    st.dataframe(scored.sort_values("anomaly_score").head(15), use_container_width=True)
    st.bar_chart(scored.set_index("account_id")["anomaly_score"].head(20))

with tab_data:
    st.subheader("Synthetic labelled clauses (120 rows, 20 per class)")
    df = generate_clauses()
    st.dataframe(df, use_container_width=True)
    st.write(df["label"].value_counts().rename(LABELS))

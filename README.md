# Financial Clause Classification & Anomaly Detection

## Goal

Show you can turn unstructured financial text into something a bank can act on — classifying clauses in loan / account agreements, and flagging unusual accounts for review — with proper evaluation and experiment tracking, not just a notebook demo.

What this achieves: a working NLP / ML example of the work Mohith does — Transformers (FinBERT / Longformer) with a LoRA fine-tuning recipe, a CPU-friendly TF-IDF baseline that actually runs, scikit-learn anomaly detection, MLflow tracking, and a Streamlit demo — with measured results: accuracy 0.83 and macro-F1 0.83 on the test set, and all 10 injected anomalies flagged.

Built by Mohith to demonstrate the NLP / ML stack he uses
professionally (Transformers, scikit-learn, MLflow, Streamlit).
Every clause and every account record in this repo is **synthetic text
written for this project** (see `src/data_generator.py`).

## What it does

1. **Clause classification** — given one sentence from a (synthetic) loan /
   account agreement, predict which of 6 clause types it is:
   `interest_rate`, `repayment`, `fees_charges`, `default_termination`,
   `collateral`, `disclosure_privacy`.
2. **Anomaly detection** — flag out-of-range synthetic account records
   (unusually large amounts, very low balances, many late days) with an
   IsolationForest trained on normal accounts only.
3. **Streamlit demo** — classify a clause interactively, browse the
   flagged accounts, and inspect the synthetic dataset.

## Architecture

```
data/clauses.csv            120 synthetic clauses (20 per label, seed 42)
data/synthetic_accounts.csv 210 synthetic accounts (200 normal + 10 injected anomalies)
src/data_generator.py       generates both CSVs deterministically
src/train.py                TF-IDF (1–2 grams, 2,000 features) + logistic regression
                            + IsolationForest; logs params/metrics/model to MLflow
src/evaluate.py             accuracy, macro/weighted F1, classification report,
                            confusion matrix -> outputs/confusion_matrix.png
src/predict.py              CLI prediction for one clause or a CSV
src/anomaly.py              IsolationForest training + scoring
src/finbert.py              OPTIONAL Transformers/FinBERT path (see below)
app.py                      Streamlit demo (3 tabs)
tests/                      pytest suite (10 tests)
```

**Default model (tested):** TF-IDF + logistic regression. Deliberately
light — trains on CPU in seconds with **no model download**, so anyone
can reproduce the results.

**Transformer path (documented, optional):** `src/finbert.py` implements
the FinBERT (`ProsusAI/finbert`) / Longformer route with a LoRA/PEFT
fine-tuning recipe — see `docs/lora_notes.md`. It needs
`requirements-transformers.txt` (torch, transformers, peft) and a large
model download, so it is **not** required to run, test, or demo this
project, and it was **not** executed as part of the results below.
FinBERT is a sentiment model, not a clause classifier — its role here is
domain pretraining for the 6-label head, and `finbert_sentiment()` is a
tone sanity-check, not the classifier. Longformer is documented only for
classifying a whole agreement document (>512 tokens); clauses here are
single sentences (max length 128 is enough).

## Measured results (reproduced 3 Dec 2026)

Run on Python 3.12, scikit-learn 1.9.1, pandas 3.1.2, MLflow 3.18.0,
Streamlit 1.68.0. Test split: 24 clauses (stratified, seed 42).

| Metric | Value |
|---|---|
| Accuracy | **0.8333** (20/24) |
| Macro-F1 | **0.8261** |
| Weighted-F1 | **0.8261** |
| Best classes | collateral F1 1.00, disclosure_privacy 0.89, interest_rate 0.89 |
| Weakest class | repayment F1 0.57 (2/4 correct — repayment wording overlaps default/termination wording) |
| Anomaly recall | **1.00** — all 10 injected anomalies flagged (20 rows flagged in total, i.e. 10 false positives out of 200 normal accounts) |

Full per-class report and the confusion matrix are in
`outputs/metrics.json` and `outputs/confusion_matrix.png` after running
evaluation. These numbers are on 120 synthetic, deliberately separable
clauses — they show the pipeline works end-to-end, not that this model
is production-ready on real agreements.

## How to run

```bash
# 1. Create an environment and install the core dependencies
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. (Re)generate the synthetic data — deterministic, seed 42
python -m src.data_generator --out data

# 3. Train the baseline + anomaly model, log to MLflow
python -m src.train
#    -> models/clause_classifier.pkl, models/anomaly_model.pkl,
#       models/metrics.json, MLflow run in mlflow.db

# 4. Evaluate (F1 + confusion matrix)
python -m src.evaluate
#    -> outputs/metrics.json, outputs/confusion_matrix.png

# 5. Predict one clause
python -m src.predict "Interest accrues at 5% per year on the outstanding balance."
#    -> [interest_rate] (0.45) Interest accrues at 5% per year ...

# 6. Run the tests
python -m pytest tests/ -v
#    -> 10 passed

# 7. Launch the demo
streamlit run app.py
#    -> http://localhost:8501

# 8. (Optional) Browse the MLflow run
mlflow ui
#    -> http://localhost:5000  (experiment: clause-classifier-baseline)
```

To try the FinBERT path instead (optional, needs a GPU for practical
fine-tuning and a ~400 MB download):

```bash
pip install -r requirements-transformers.txt
python -m src.train --finbert   # prints the recipe / requirements; see docs/lora_notes.md
```

## Sample output

```
$ python -m src.train
Test accuracy: 0.8333  macro-F1: 0.8261  weighted-F1: 0.8261
                     precision    recall  f1-score   support
         collateral       1.00      1.00      1.00         4
default_termination       0.75      0.75      0.75         4
 disclosure_privacy       0.80      1.00      0.89         4
       fees_charges       1.00      0.75      0.86         4
      interest_rate       0.80      1.00      0.89         4
          repayment       0.67      0.50      0.57         4
Anomaly model: {'n_accounts': 210, 'n_true_anomalies': 10, 'n_flagged': 20,
                'anomaly_recall': 1.0, ...}
Logged run to MLflow (mlflow.db) — view with: mlflow ui
```

## Skills demonstrated

- NLP text classification: TF-IDF features, logistic regression,
  stratified evaluation, confusion-matrix analysis
- Transformers / domain models: FinBERT & Longformer selection rationale,
  LoRA/PEFT fine-tuning recipe (r=8, alpha=16, q/v targets), adapter-only
  saving — documented in `docs/lora_notes.md`
- Anomaly detection: IsolationForest, contamination tuning, recall-based
  evaluation against injected synthetic anomalies
- Experiment tracking: MLflow (SQLite backend — MLflow 3.x file store is
  in maintenance mode), params / metrics / model artifacts
- App & engineering: Streamlit demo, deterministic synthetic data
  generation, pytest suite, CLI tools, reproducible CPU-first defaults

## Limitations (stated honestly)

- 120 synthetic clauses is a demonstration set, not a production corpus;
  the model will not generalise to real agreement language without real
  labelled data.
- The FinBERT/LoRA path is a documented recipe, not a measured run.
- Confidence scores on unseen wording are modest (e.g. 0.45 on a typical
  interest clause) — expected for a small linear model on a small dataset.

## Licence

MIT — see `LICENSE`.

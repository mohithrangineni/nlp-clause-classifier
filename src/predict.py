"""Single-clause prediction from the command line.

Run:  python -m src.predict "Interest accrues at 5% per year on the balance."
     python -m src.predict --file data/clauses.csv --limit 5
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd


def load_model(path: Path = Path("models/clause_classifier.pkl")):
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found — run `python -m src.train` first.")
    return joblib.load(path)


def predict(model, texts: list[str]) -> list[dict]:
    proba = model.predict_proba(texts)
    preds = model.predict(texts)
    classes = list(model.classes_)
    return [{"text": t, "label": p,
             "confidence": float(max(pr)),
             "probabilities": {c: float(v) for c, v in zip(classes, pr)}}
            for t, p, pr in zip(texts, preds, proba)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="?", help="Clause text to classify")
    parser.add_argument("--model", default="models/clause_classifier.pkl")
    parser.add_argument("--file", help="CSV with a text column to classify")
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    model = load_model(Path(args.model))
    texts = [args.text] if args.text else pd.read_csv(args.file)["text"].head(args.limit).tolist()
    for r in predict(model, texts):
        print(f"[{r['label']}] ({r['confidence']:.2f}) {r['text']}")


if __name__ == "__main__":
    main()

"""Optional Transformers / FinBERT path (NOT the default, NOT required).

Why this is separate: FinBERT / Longformer weights are large downloads
and need a GPU for practical fine-tuning. The default baseline
(TF-IDF + logistic regression, ``src/train.py``) runs on CPU with no
download and is what the tests exercise. This module documents and
implements the transformer path for a machine that *does* have the
optional dependencies installed (``pip install -r requirements-transformers.txt``).

Two uses:
1. Zero-shot-style inference — load a FinBERT sentiment model
   (ProsusAI/finbert) and use it as a domain feature extractor / sanity
   check on clause tone. FinBERT is a *sentiment* model, not a clause
   classifier, so it is not a drop-in replacement for the 6-label head.
2. Fine-tuning with LoRA/PEFT — ``train_finbert()`` shows the intended
   recipe: freeze the base model, attach LoRA adapters (r=8, alpha=16,
   target q/v projections), train only the adapter + classification head,
   and save the adapter only. See ``docs/lora_notes.md`` for the full
   reasoning, hyper-parameters and what was / was not run here.

This module is intentionally lazy: importing it does not import torch
or transformers. Calling it without those packages raises a clear error
telling the user what to install, instead of failing at import time.
"""
from __future__ import annotations

from pathlib import Path

FINBERT_MODEL = "ProsusAI/finbert"          # financial sentiment (3 labels)
LONGFORMER_MODEL = "allenai/longformer-base-4096"  # long documents, if needed
# Small CPU-friendly fallback for experimentation:
DISTIL_FALLBACK = "distilbert-base-uncased"


def _require_transformers():
    try:
        import transformers  # noqa: F401
        import torch  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "The FinBERT path needs the optional dependencies: "
            "pip install -r requirements-transformers.txt "
            "(torch, transformers, peft). The default baseline needs none of these."
        ) from exc


def finbert_sentiment(texts: list[str], model_name: str = FINBERT_MODEL) -> list[dict]:
    """Run FinBERT sentiment on clause texts (feature / sanity check only)."""
    _require_transformers()
    from transformers import pipeline
    clf = pipeline("text-classification", model=model_name,
                   tokenizer=model_name, top_k=None)
    out = []
    for text, scores in zip(texts, clf(texts)):
        best = max(scores, key=lambda s: s["score"])
        out.append({"text": text, "finbert_label": best["label"],
                    "finbert_score": float(best["score"]),
                    "all_scores": {s["label"]: float(s["score"]) for s in scores}})
    return out


def lora_config():
    """Return the LoRA config used for fine-tuning (requires peft)."""
    _require_transformers()
    try:
        from peft import LoraConfig, TaskType
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("peft is required: pip install -r requirements-transformers.txt") from exc
    return LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.1, bias="none",
        task_type=TaskType.SEQ_CLS,
        target_modules=["query", "value"],  # attention q/v projections
    )


def train_finbert(data_path: Path, model_name: str = FINBERT_MODEL,
                  output_dir: str = "models/finbert-lora",
                  epochs: int = 3, lr: float = 2e-5):
    """Fine-tune FinBERT with a LoRA adapter + 6-label classification head.

    Documented recipe — run only on a machine with torch/transformers/peft
    and (ideally) a GPU. It was NOT run as part of the default test suite
    in this repo (no large download / GPU in the test environment), and the
    README says so explicitly. Steps:
    1. Load ``data/clauses.csv``, stratified train/val split (seed 42).
    2. Tokenise (max_len 128 — clauses are short; Longformer only if a
       full agreement document, >512 tokens, is classified at once).
    3. Wrap the base model with the LoRA config above; freeze base weights.
    4. Train only adapter + head (AdamW, lr 2e-5, batch 16, 3 epochs).
    5. Save adapter + tokenizer to ``models/finbert-lora/`` and evaluate
       with the same macro-F1 / confusion-matrix code in ``src/evaluate.py``.
    """
    _require_transformers()
    raise NotImplementedError(
        "train_finbert() is a documented recipe, not an executed run in "
        "this repo: it needs a GPU and a ~400MB FinBERT download. "
        "See docs/lora_notes.md for the full recipe and the exact "
        "Trainer arguments. The CPU baseline in src/train.py is the "
        "tested path; use --finbert only after installing "
        "requirements-transformers.txt on a suitable machine."
    )

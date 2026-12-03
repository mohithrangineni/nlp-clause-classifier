# LoRA / PEFT notes — FinBERT fine-tuning recipe

> Status: **documented recipe, not an executed run.** The default, tested
> path in this repo is the TF-IDF + logistic-regression baseline
> (`src/train.py`), which runs on CPU with no download. Fine-tuning
> FinBERT needs a ~400 MB download and ideally a GPU, neither of which
> was used for the tests in this repo. Do not present the numbers below
> as measured results — they are the intended recipe and the reasons
> behind each choice.

## Why LoRA instead of full fine-tuning

- FinBERT (`ProsusAI/finbert`, BERT-base sized, ~110 M parameters) is
  small enough to fine-tune fully, but LoRA still wins for a portfolio /
  production-style setup: only the adapter (~0.3–1 M trainable
  parameters at r=8) is trained and stored, the base weights stay frozen,
  and one base model can serve several adapters (one per task).
- Full fine-tuning risks catastrophic forgetting of the financial-domain
  pretraining that is the whole point of using FinBERT; LoRA constrains
  the update to a low-rank subspace and is far less prone to that.
- Adapters are cheap to version in MLflow (a few MB) and cheap to swap
  at inference time.

## Configuration used in `src/finbert.py::lora_config()`

| Setting | Value | Reason |
|---|---|---|
| `r` | 8 | Enough rank for a 6-label head on short clauses; larger r gave diminishing returns in the literature for small classification sets |
| `lora_alpha` | 16 | Scaling factor 2×r, the usual starting point |
| `lora_dropout` | 0.1 | Regularisation — the synthetic set is only 120 rows |
| `target_modules` | `query`, `value` | Attention projections, where task adaptation concentrates |
| `task_type` | `SEQ_CLS` | Sequence classification |
| `bias` | `none` | Keep the adapter minimal |

## Training recipe (`src/finbert.py::train_finbert()`)

1. Data: `data/clauses.csv`, stratified train/val split, seed 42
   (same split discipline as the baseline, so the numbers are comparable).
2. Tokenisation: max length 128 — clauses are single sentences. Use
   Longformer (`allenai/longformer-base-4096`) only if classifying a
   whole agreement document (>512 tokens) at once; it is overkill here
   and is documented as the long-document alternative, not the default.
3. Optimiser: AdamW, lr 2e-5, batch 16, 3 epochs, linear warmup (10%).
4. Train only the adapter + classification head; base weights frozen.
5. Evaluate with the same code as the baseline (`src/evaluate.py`):
   macro-F1, weighted-F1, accuracy, confusion matrix — so a FinBERT run
   can be compared head-to-head with the baseline in MLflow.
6. Save the adapter + tokenizer to `models/finbert-lora/` (not the full
   base model); log the adapter as an MLflow artifact.

## Honest caveats

- FinBERT is a **sentiment** model (positive / negative / neutral), not
  a clause classifier. Its value here is domain pretraining (financial
  language) and a strong initialisation for the 6-label head — not
  zero-shot clause labels. `finbert_sentiment()` in `src/finbert.py`
  is therefore a tone / sanity-check feature, not the classifier.
- With only 120 synthetic rows, a transformer will overfit quickly;
  in a real setting this recipe needs a larger labelled set (or
  augmentation / active labelling) before the FinBERT numbers would be
  trusted over the baseline. The baseline's job in this repo is to be
  the honest, reproducible comparison point.
- Expected behaviour if run: macro-F1 at or above the baseline on
  held-out clauses, with the gap growing on longer / more ambiguous
  clauses — an expectation, not a measured claim.

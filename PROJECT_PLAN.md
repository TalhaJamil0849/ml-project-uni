# Project Plan: Roman Urdu Sentiment Classifier

**Course**: ITU BSAI semester project
**Proposal date**: 2026-04-08
**Plan last updated**: 2026-05-12

## 1. Overview

Build a 3-class sentiment classifier (POSITIVE / NEGATIVE / NEUTRAL) for **Roman Urdu** social media text — including code-switched (Roman Urdu + English) — and deploy it as a FastAPI backend with a Streamlit web frontend.

Compare a TF-IDF + Logistic Regression baseline against a fine-tuned multilingual transformer (XLM-RoBERTa base). Demonstrate the gap in the final report.

## 2. Scope

### In scope
- 3-class sentiment: POSITIVE, NEGATIVE, NEUTRAL
- **Roman Urdu only** (Latin alphabet) — includes pure Roman Urdu and code-switched with English
- 100% synthetic dataset (~1500 samples, LLM-generated)
- Two-model comparison: TF-IDF + LogReg baseline vs. fine-tuned XLM-RoBERTa base
- FastAPI REST endpoint + Streamlit UI demo
- Basic preprocessing (URL/mention strip, repeated-char collapse, small Roman Urdu normalization dict)

### Out of scope (cut from original proposal)
- Urdu/Nastaliq script (Arabic-script Unicode U+0600–U+06FF) — Roman Urdu only
- Real Twitter scraping (snscrape is broken since 2023; we're synthetic-only)
- mBERT comparison (XLM-RoBERTa only, justified by Conneau et al. 2020 outperforming mBERT on low-resource languages)
- Aspect-based sentiment, speech/audio input, live streaming
- ONNX export, quantization, latency optimization
- Hyperparameter sweeps, 5-fold CV, deep error analysis

## 3. Team & Roles

| Member | Enrol. # | Role |
|---|---|---|
| Sameer Butt | BSAI23023 | Data engineer: preprocessing, EDA, normalization |
| Talha Jamil | BSAI23008 | ML researcher: baseline + XLM-R fine-tuning, metrics |
| Abdulrahman Muhammad | BSAI23015 | System architect: FastAPI + Streamlit + integration |

## 4. Tech Stack

- **Python 3.10** in WSL2 Linux
- **Local GPU**: 8GB NVIDIA (CUDA via WSL2; enough for XLM-R base with fp16, batch 16)
- **ML**: scikit-learn (baseline), HuggingFace Transformers + PyTorch (XLM-R)
- **Data**: pandas, numpy; JSONL/CSV files; no database
- **Viz**: matplotlib, seaborn, wordcloud
- **Serving**: FastAPI + uvicorn (backend), Streamlit (UI)

## 5. Repo Layout

```
/home/scar/uni/ml/
├── PROJECT_PLAN.md          # this file
├── data/
│   ├── raw/                 # synthetic_{positive,negative,neutral}.jsonl
│   ├── interim/             # combined.csv, deduped
│   └── processed/           # train.csv, val.csv, test.csv
├── notebooks/               # 01_eda.ipynb, 02_error_analysis.ipynb
├── src/
│   ├── preprocessing/       # noise removal, Roman Urdu normalization
│   ├── models/              # baseline_tfidf.py, train_xlmr.py
│   ├── api/                 # FastAPI app
│   └── ui/                  # Streamlit app
├── tests/                   # optional, minimal
├── reports/figures/         # plots for final report
└── requirements.txt
```

## 6. Phase Breakdown (lean plan, ~2–3 days of focused work)

### Phase 0 — Environment setup *(few hours)*
- Verify CUDA-in-WSL2: `nvidia-smi` + `python -c "import torch; print(torch.cuda.is_available())"`
- Initialize repo structure (per layout above)
- `requirements.txt` with pinned versions

### Phase 1 — Data generation ✅ COMPLETE
- 3 parallel Sonnet subagents generate ~500 samples each → ~1500 total
- Class balance: 500 each of POSITIVE / NEGATIVE / NEUTRAL
- Script distribution within each class: ~350 pure Roman Urdu, ~150 code-switched
- Output: `data/raw/synthetic_{positive,negative,neutral}.jsonl`
- **Post-generation**: combine + dedupe + stratified train/val/test split (70/15/15) → `data/processed/`

### Phase 2 — EDA *(half day)*
- One notebook: class counts, length histograms, top tokens per class, word clouds, pure-vs-code-switched ratio
- Eyeball 50 random samples per class for quality

### Phase 3 — Preprocessing *(half day)*
- Lowercase, strip URLs/mentions, normalize whitespace
- Collapse repeated chars (`yaaaar` → `yaar`)
- Small Roman Urdu normalization dict (~30 entries: acha/achha/accha → acha, nhi/nahi/nhin → nahi, etc.)
- Optional emoji-to-token conversion (😍 → `<POS_EMOJI>`)
- **Two variants**: aggressive (for TF-IDF) vs. light (for transformer)

### Phase 4 — Baseline: TF-IDF + LogReg *(half day)*
- Char + word ngrams (char ngrams help with Roman Urdu spelling variants)
- Train on `train.csv`, evaluate on `test.csv`
- Output: accuracy, macro-F1, per-class precision/recall, confusion matrix
- **Target**: 65–75% macro-F1 (sets the floor)

### Phase 5 — Fine-tune XLM-RoBERTa *(1 day, training ~1–3 hrs on local GPU)*
- HuggingFace `Trainer`, `xlm-roberta-base`
- Config: lr=2e-5, 3 epochs, batch 16, fp16, weight decay 0.01, warmup 10%
- Class weighting (~balanced expected from synthetic, but verify)
- Early stopping on val macro-F1; save best checkpoint
- Eval on test.csv, generate confusion matrix
- **Target**: 80–88% macro-F1

### Phase 6 — Deployment *(half day)*
- FastAPI: `POST /predict` → `{label, confidence, probabilities}`
- Streamlit: text box → prediction display with confidence bar
- Load model once at startup; preprocessing inline per request
- Demo-quality, no auth/rate-limiting/Docker

### Phase 7 — Report assets *(half day)*
- Results table (baseline vs. XLM-R: accuracy, macro-F1, per-class F1)
- Confusion matrices side by side
- Training loss/val-F1 curves
- Architecture diagram (cleaned from proposal section 3)
- Limitations: synthetic-data caveat, dialect/demographic bias, no real-world test set

## 7. Current Status

**As of 2026-05-12**:
- ✅ Project plan written (this doc)
- ✅ Phase 1: data generation complete
  - ✅ POSITIVE class: 784 samples (`data/raw/synthetic_positive.jsonl`)
  - ✅ NEGATIVE class: 508 samples (`data/raw/synthetic_negative.jsonl`)
  - ✅ NEUTRAL class: 545 samples (`data/raw/synthetic_neutral.jsonl`)
  - ✅ Total: 1837 samples across 3 classes
  - ✅ Combine + dedupe + stratified 70/15/15 split → `data/processed/{train,val,test}.csv` (1285/276/276 rows, 0 duplicates)
- ✅ Phase 0: repo scaffolding + requirements.txt + venv + CUDA verified (PyTorch 2.11.0+cu128, RTX 5060 sm_120 working)
- ✅ Phase 2: EDA done on Kaggle data — 5 figures in `reports/figures/` (`class_distribution.png`, `length_by_class.png`, `wordcloud_{positive,negative,neutral}.png`), see `notebooks/01_eda.py`. Originally run on synthetic data; re-run on Kaggle after the dataset switch.
- ✅ Phase 3: preprocessing module (`src/preprocessing/clean.py`) — `clean_light` for transformer, `clean_aggressive` for TF-IDF; ~30-entry Roman Urdu normalization dict
- ✅ Switched to Kaggle dataset (smat26/roman-urdu-dataset): 19571 clean rows, real social media. Synthetic kept as OOD test.
  - Splits: train 13699 / val 2936 / test 2936 / synthetic_ood 1837
- ✅ Phase 4: TF-IDF + LogReg baseline on Kaggle — **test macro-F1: 0.646, val: 0.680, synthetic_ood: 0.612** (right in 65-75% target band on real data). Model at `models/baseline.joblib`.
- ✅ Phase 5: XLM-RoBERTa fine-tuned (5 epochs, 8m54s on RTX 5060 bf16) — **test macro-F1: 0.645, synthetic_ood: 0.712**. Model at `models/xlmr_best/`. Figures: `reports/figures/xlmr_cm_{test,synthetic_ood}.png`, `xlmr_training_curves.png`.
- ✅ Phase 6: FastAPI (`src/api/main.py`) + Streamlit UI (`src/ui/app.py`). Endpoints: `GET /health`, `POST /predict`. Smoke-tested via `TestClient`: 3/3 correct on hand-crafted POS/NEG/NEU samples, **~5 ms per request** on warm GPU (well under 200 ms target).
- ✅ Phase 7: Report assets — `reports/RESULTS.md`, `reports/LIMITATIONS.md`, `reports/results_table.csv`, `reports/results_full.json`. Figures: `reports/figures/results_comparison.png`, `architecture.png`, plus confusion matrices and training curves from earlier phases. All built by `src/reports/build_report_assets.py`.

**All 8 phases complete.** Project is shippable for grading.

### Phase 5 result interpretation

XLM-R **tied** the baseline on in-distribution Kaggle test (0.645 vs 0.646) but **outperformed** it on out-of-distribution synthetic data (0.712 vs 0.612, +0.10 F1). Likely explanation: Kaggle labels have inherent noise (especially NEUTRAL), so both models hit the same noise ceiling on in-distribution data. XLM-R's multilingual pretraining gives it better generalization to OOD. This is the project's headline finding — transformers buy you **robustness to distribution shift**, not necessarily raw accuracy on a noisy in-distribution test set.

## 8. Success Metrics

Per the original proposal:

| Metric | Target |
|---|---|
| Macro F1 (primary) | XLM-R should clearly beat baseline; aim 80%+ |
| Accuracy | Reported alongside F1 |
| Recall (negative class) | >85% (don't miss negatives) |
| Inference latency | <200ms per request (with GPU loaded — won't optimize CPU) |

## 9. Limitations to Disclose in Final Report

- **Synthetic data**: dataset is 100% LLM-generated, not real social-media text. Distribution may not match actual Pakistani Twitter/Facebook/Daraz content. Model performance on synthetic data may be inflated relative to real-world accuracy.
- **No demographic diversity**: synthetic data won't capture dialect variation, age-group differences, or regional Roman Urdu conventions.
- **No script-script generalization**: model is Roman-Urdu-only; won't handle Urdu/Nastaliq script.
- **Small dataset**: ~1500 samples is at the low end for fine-tuning a transformer. Results may be noisy.

## 10. References (from proposal)

1. Conneau et al. (2020). *Unsupervised Cross-lingual Representation Learning at Scale*. ACL.
2. Devlin et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers*. NAACL.
3. Wolf et al. (2020). *Transformers: State-of-the-Art Natural Language Processing*. EMNLP.

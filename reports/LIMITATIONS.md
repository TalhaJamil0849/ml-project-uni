# Limitations

These caveats should accompany any reported numbers from this project.

## Data

- **Single Kaggle source.** The primary training data (`smat26/roman-urdu-dataset`, ~20k rows after cleaning) is a single public dataset from one annotation effort. Annotation noise — particularly between NEUTRAL and the polar classes — is the most likely explanation for both models hitting the same ~0.65 macro-F1 ceiling on in-distribution test.
- **Synthetic OOD set is LLM-generated.** Used only as an out-of-distribution test, not for training. Its distribution does not necessarily reflect real-world Roman Urdu social media — it captures a *different* distribution, not a more realistic one. The +10 F1 gap between baseline and XLM-R on OOD shows transfer robustness, but the absolute OOD numbers should not be interpreted as real-world accuracy.
- **No real-world test set.** We did not scrape Twitter/Facebook/Daraz (snscrape has been broken since 2023 and scope did not permit alternatives). We therefore cannot quantify real-deployment performance.
- **No demographic diversity audit.** Dialect variation (e.g., Punjabi-influenced vs Urdu-pure Roman Urdu), age-group differences, and regional spelling conventions are not analyzed. The Kaggle source provides no demographic metadata.

## Modeling

- **NEGATIVE recall target missed.** The proposal targeted `recall(NEGATIVE) > 0.85`; actual recall on Kaggle test is ~0.60 (baseline) and ~0.60 (XLM-R). NEGATIVE is the smallest class on Kaggle test (n=786 vs NEUTRAL n=1273) and contains many short, ambiguous examples. Both models default toward NEUTRAL on borderline cases.
- **No hyperparameter sweep.** XLM-R was trained with one configuration (lr=2e-5, 5 epochs, bf16, batch 16, max_len=64). A learning-rate / weight-decay / max-length sweep could plausibly recover an additional 1-3 F1 points but was out of scope for this project.
- **`max_len=64` may truncate longer posts.** Most Kaggle examples fit, but Facebook-length comments would be clipped.
- **No calibration check.** Reported `confidence` is raw softmax — not temperature-scaled. The model is likely overconfident on its mistakes.

## Scope

- **Roman Urdu only.** The model is *not* trained on Urdu/Nastaliq script (Arabic-Unicode block U+0600–U+06FF). Inputs in Nastaliq will be processed but predictions are not meaningful.
- **3 classes only.** No aspect-based sentiment, no intensity (mildly negative vs strongly negative), no sarcasm detection.
- **No comparison with multilingual mBERT.** Single transformer baseline (XLM-R), justified by Conneau et al. 2020 generally outperforming mBERT on low-resource languages — but not empirically verified for this dataset.

## System

- **Demo-quality serving only.** FastAPI + Streamlit run on `localhost` with no auth, rate-limiting, container, batching, or quantization. Suitable for a class demo, not for production deployment.
- **GPU-dependent for low latency.** Measured ~5ms/request is on RTX 5060 with bf16 and a warm cache. CPU-only inference will be 50-200x slower for this model size; the 200ms latency target would not be met on CPU.

## What this means for the headline finding

The most interesting result of this project — that XLM-R does *not* improve over TF-IDF on in-distribution Kaggle test, but improves by +10 F1 on OOD synthetic — is a statement about **generalization**, not raw accuracy. Both numbers should be reported together; reporting only one (in either direction) misrepresents what the comparison actually shows.

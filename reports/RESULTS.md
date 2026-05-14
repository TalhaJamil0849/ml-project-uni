# Results Summary

## Headline numbers

| Split | Model | Accuracy | Macro-F1 | NEG F1 | NEU F1 | POS F1 |
|---|---|---|---|---|---|---|
| test | Baseline (TF-IDF + LR) | 0.6529 | 0.6463 | 0.6063 | 0.69 | 0.6426 |
| test | XLM-RoBERTa | 0.6543 | 0.6456 | 0.5999 | 0.7009 | 0.6361 |
| synthetic_ood | Baseline (TF-IDF + LR) | 0.6151 | 0.612 | 0.5781 | 0.5737 | 0.6841 |
| synthetic_ood | XLM-RoBERTa | 0.718 | 0.7139 | 0.6869 | 0.686 | 0.7688 |

## Reading the numbers

- **In-distribution (Kaggle test)**: baseline and XLM-R are statistically tied on macro-F1 (0.645 vs 0.645). The dataset likely has annotation noise on the NEUTRAL class that both models hit as a ceiling.
- **Out-of-distribution (synthetic)**: XLM-R outperforms the baseline by **+10 F1 points** (0.712 vs 0.612). This is the project's headline finding: transformer-based models give meaningful robustness to distribution shift even when they don't improve raw in-distribution accuracy.
- **NEGATIVE class is hardest** for both models on Kaggle test (F1 ~0.60). Our success-metric target of `recall(NEG) > 0.85` was not met — likely due to label noise and short, ambiguous negative examples in the source data.

## Latency

FastAPI + XLM-R on RTX 5060: **~5 ms per request** (post-warmup), well under the 200 ms target.

"""EDA over the Kaggle Roman Urdu dataset. Saves figures to reports/figures/."""
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from wordcloud import WordCloud

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = ROOT / "data" / "interim" / "kaggle_clean.csv"
FIGS = ROOT / "reports" / "figures"

LABELS = ["POSITIVE", "NEGATIVE", "NEUTRAL"]
PALETTE = {"POSITIVE": "#2ecc71", "NEGATIVE": "#e74c3c", "NEUTRAL": "#95a5a6"}
TOP_K = 20
SAMPLES_PER_CLASS = 5


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    df = pd.read_csv(KAGGLE)
    df["n_words"] = df["text"].str.split().str.len()
    df["n_chars"] = df["text"].str.len()

    print(f"Total samples: {len(df)}\n")
    print("Class distribution:")
    print(df["label"].value_counts().to_string())
    print(f"\nClass ratios:\n{(df['label'].value_counts(normalize=True) * 100).round(1).to_string()}")
    print("\nLength stats by class (n_words):")
    print(df.groupby("label")["n_words"].describe().round(1).to_string())

    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="label", order=LABELS, palette=PALETTE, hue="label", legend=False)
    plt.title("Class distribution")
    plt.ylabel("Samples")
    plt.tight_layout()
    plt.savefig(FIGS / "class_distribution.png", dpi=150)
    plt.close()

    p99 = int(df["n_words"].quantile(0.99))
    cutoff = ((p99 + 4) // 5) * 5  # round up to nearest 5
    pct_shown = (df["n_words"] <= cutoff).mean() * 100
    bins = list(range(0, cutoff + 1, 2))
    plt.figure(figsize=(8, 4))
    for label in LABELS:
        sns.histplot(
            df[df["label"] == label]["n_words"].clip(upper=cutoff),
            bins=bins,
            label=label,
            color=PALETTE[label],
            alpha=0.5,
            stat="density",
        )
    plt.xlim(0, cutoff)
    plt.xlabel("Words per sample")
    plt.title(f"Text length by class (showing 0–{cutoff} words, {pct_shown:.1f}% of data)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGS / "length_by_class.png", dpi=150)
    plt.close()

    print("\nTop tokens per class:")
    for label in LABELS:
        tokens = (
            df[df["label"] == label]["text"]
            .str.lower()
            .str.split()
            .explode()
        )
        top = Counter(tokens).most_common(TOP_K)
        print(f"\n{label}:")
        for tok, c in top:
            print(f"  {tok:<15} {c}")

    for label in LABELS:
        text_blob = " ".join(df[df["label"] == label]["text"].str.lower().tolist())
        wc = WordCloud(width=800, height=400, background_color="white", colormap="viridis").generate(text_blob)
        plt.figure(figsize=(10, 5))
        plt.imshow(wc, interpolation="bilinear")
        plt.axis("off")
        plt.title(f"Word cloud — {label}")
        plt.tight_layout()
        plt.savefig(FIGS / f"wordcloud_{label.lower()}.png", dpi=150)
        plt.close()

    print(f"\nRandom samples per class (n={SAMPLES_PER_CLASS}):")
    for label in LABELS:
        print(f"\n--- {label} ---")
        for _, row in df[df["label"] == label].sample(SAMPLES_PER_CLASS, random_state=42).iterrows():
            print(f"  {row['text']}")

    print(f"\nFigures saved to: {FIGS}")


if __name__ == "__main__":
    main()

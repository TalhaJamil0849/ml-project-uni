"""Build the project's train/val/test splits from the Kaggle Roman Urdu dataset.

Outputs:
  data/processed/train.csv      — Kaggle 70% (primary training set)
  data/processed/val.csv        — Kaggle 15%
  data/processed/test.csv       — Kaggle 15%  (in-distribution test)
  data/processed/synthetic_ood.csv — full synthetic set, OOD test only
  data/interim/kaggle_clean.csv  — cleaned Kaggle CSV (pre-split)
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
KAGGLE_CSV = RAW / "kaggle" / "Dataset" / "Roman Urdu DataSet.csv"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"

SEED = 42
VAL_FRAC = 0.15
TEST_FRAC = 0.15
LABEL_MAP = {"Positive": "POSITIVE", "Negative": "NEGATIVE", "Neutral": "NEUTRAL", "Neative": "NEGATIVE"}
MIN_TEXT_LEN = 2


def load_kaggle() -> pd.DataFrame:
    df = pd.read_csv(KAGGLE_CSV, header=None, names=["text", "label", "extra"])
    df = df.drop(columns=["extra"])
    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].map(LABEL_MAP)
    df = df.dropna(subset=["label"])
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() >= MIN_TEXT_LEN]
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    df["source"] = "kaggle"
    df["script_type"] = "roman_urdu"
    return df


def load_synthetic() -> pd.DataFrame:
    rows = []
    for cls in ["positive", "negative", "neutral"]:
        with (RAW / f"synthetic_{cls}.jsonl").open() as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    df["text"] = df["text"].astype(str).str.strip()
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    df["source"] = "synthetic"
    return df


def stratified_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df, temp_df = train_test_split(
        df, test_size=VAL_FRAC + TEST_FRAC, stratify=df["label"], random_state=SEED
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=TEST_FRAC / (VAL_FRAC + TEST_FRAC),
        stratify=temp_df["label"],
        random_state=SEED,
    )
    return train_df, val_df, test_df


def main() -> None:
    INTERIM.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)

    print("=== Kaggle (primary) ===")
    kaggle = load_kaggle()
    print(f"Cleaned rows: {len(kaggle)}")
    print(kaggle["label"].value_counts().to_string())
    kaggle.to_csv(INTERIM / "kaggle_clean.csv", index=False)

    train_df, val_df, test_df = stratified_split(kaggle)
    for name, split in [("train", train_df), ("val", val_df), ("test", test_df)]:
        out = PROCESSED / f"{name}.csv"
        split.to_csv(out, index=False)
        print(f"\n{name}.csv: {len(split)} rows -> {out}")
        print(split["label"].value_counts().to_string())

    print("\n=== Synthetic (OOD test) ===")
    syn = load_synthetic()
    print(f"Rows: {len(syn)}")
    print(syn["label"].value_counts().to_string())
    out = PROCESSED / "synthetic_ood.csv"
    syn.to_csv(out, index=False)
    print(f"\nsynthetic_ood.csv -> {out}")


if __name__ == "__main__":
    main()

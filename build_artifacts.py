"""Train the final sentiment model once and export small artifacts for the app.

Run locally (the full dataset is needed only here, never in the repo):

    python build_artifacts.py                    # uses data/Reviews.csv, else downloads via kagglehub
    python build_artifacts.py --csv path/to/Reviews.csv

Outputs (all small enough to commit):
    models/sentiment_model.joblib   vectorizer + classifier + tuned threshold + metrics
    models/full_data_stats.json     cleaning statistics computed on the FULL dataset
    data/sample_reviews.csv         year-proportional sample of the cleaned reviews
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from text_utils import clean_text

RAW_COLUMNS = [
    "Id", "ProductId", "UserId", "HelpfulnessNumerator", "HelpfulnessDenominator",
    "Score", "Time", "Summary", "Text",
]  # ProfileName is deliberately left out of the shared sample


def find_csv(cli_path: str | None) -> Path:
    if cli_path:
        return Path(cli_path)
    local = Path("data/Reviews.csv")
    if local.exists():
        return local
    import kagglehub  # only needed when the CSV is not already on disk

    folder = kagglehub.dataset_download("snap/amazon-fine-food-reviews")
    return Path(folder) / "Reviews.csv"


def tune_threshold(y_true: np.ndarray, p_pos: np.ndarray) -> tuple[float, float]:
    """Return (best macro-F1, threshold) searching P(positive) > t."""
    best = (0.0, 0.5)
    for t in np.arange(0.05, 0.96, 0.01):
        f1 = f1_score(y_true, (p_pos > t).astype(int), average="macro")
        if f1 > best[0]:
            best = (f1, float(t))
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", help="Path to Reviews.csv")
    parser.add_argument("--sample-size", type=int, default=20_000)
    parser.add_argument("--max-features", type=int, default=100_000)
    args = parser.parse_args()

    csv_path = find_csv(args.csv)
    print("Reading", csv_path)
    df = pd.read_csv(csv_path, low_memory=False)
    stats = {"raw_rows": int(len(df))}

    # ---- cleaning (same rules as the notebook and the app) -------------------
    work = df.copy()
    work["Summary"] = work["Summary"].fillna("").astype(str)
    work["Text"] = work["Text"].fillna("").astype(str)

    invalid = work["HelpfulnessNumerator"] > work["HelpfulnessDenominator"]
    stats["invalid_helpfulness"] = int(invalid.sum())
    work = work.loc[~invalid]

    before = len(work)
    work = work.drop_duplicates(subset=["UserId", "Time", "Text"])
    stats["duplicate_rows_removed"] = int(before - len(work))

    stats["ambiguous_rows_removed"] = int((work["Score"] == 3).sum())
    work = work.loc[work["Score"] != 3].copy()
    stats["clean_rows"] = int(len(work))

    work["Sentiment"] = (work["Score"] >= 4).astype(int)  # 1 = positive
    work["Year"] = pd.to_datetime(work["Time"], unit="s").dt.year
    work["FullText"] = (work["Summary"] + ". " + work["Text"]).map(clean_text)

    # ---- sample for the deployed dashboard -----------------------------------
    frac = min(1.0, args.sample_size / len(work))
    sample = work.groupby("Year", group_keys=False).sample(frac=frac, random_state=42)
    Path("data").mkdir(exist_ok=True)
    sample[RAW_COLUMNS].to_csv("data/sample_reviews.csv", index=False)
    stats["sample_rows"] = int(len(sample))

    # ---- model: dedupe on text, then time-based split ------------------------
    model_df = work.drop_duplicates(subset=["Text"])
    stats["duplicate_texts_removed"] = int(len(work) - len(model_df))
    train = model_df[model_df["Year"] <= 2010]
    val = model_df[model_df["Year"] == 2011]
    test = model_df[model_df["Year"] == 2012]
    stats["split_sizes"] = {"train": int(len(train)), "val": int(len(val)), "test": int(len(test))}
    for name, d in [("train", train), ("val", val), ("test", test)]:
        print(f"{name}: {len(d):,} rows, {d['Sentiment'].mean():.3f} positive")
    if min(len(train), len(val), len(test)) == 0:
        sys.exit("A split is empty: the data must contain reviews from 2010 or earlier, 2011 and 2012.")

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), min_df=5, max_features=args.max_features, sublinear_tf=True
    )
    x_train = vectorizer.fit_transform(train["FullText"])
    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    model.fit(x_train, train["Sentiment"])

    # threshold chosen on validation only
    p_val = model.predict_proba(vectorizer.transform(val["FullText"]))[:, 1]
    val_f1, threshold = tune_threshold(val["Sentiment"].to_numpy(), p_val)
    print(f"Validation macro-F1 {val_f1:.3f} at P(pos) > {threshold:.2f}")

    # single evaluation on the held-out 2012 test set
    p_test = model.predict_proba(vectorizer.transform(test["FullText"]))[:, 1]
    y_test = test["Sentiment"].to_numpy()
    y_hat = (p_test > threshold).astype(int)
    print(classification_report(y_test, y_hat, digits=3))
    print(confusion_matrix(y_test, y_hat))
    report = classification_report(y_test, y_hat, output_dict=True, digits=4)
    metrics = {
        "val_macro_f1": round(float(val_f1), 4),
        "test_macro_f1": round(float(f1_score(y_test, y_hat, average="macro")), 4),
        "test_accuracy": round(float(report["accuracy"]), 4),
        "test_negative_precision": round(float(report["0"]["precision"]), 4),
        "test_negative_recall": round(float(report["0"]["recall"]), 4),
        "test_rows": int(len(test)),
    }

    # ---- export --------------------------------------------------------------
    # stop_words_ lists every term cut by min_df / max_features and can add
    # tens of MB to the pickle; it is not needed for prediction.
    vectorizer.stop_words_ = None
    Path("models").mkdir(exist_ok=True)
    artifact = {
        "vectorizer": vectorizer,
        "model": model,
        "threshold": threshold,
        "metrics": metrics,
        "sklearn_version": sklearn.__version__,
        "trained_on": "reviews up to 2010 (threshold tuned on 2011, tested on 2012)",
    }
    joblib.dump(artifact, "models/sentiment_model.joblib", compress=3)
    stats["metrics"] = metrics
    Path("models/full_data_stats.json").write_text(json.dumps(stats, indent=2))

    size_mb = os.path.getsize("models/sentiment_model.joblib") / 1e6
    print(f"\nModel file: {size_mb:.1f} MB")
    print(f"Sample file: data/sample_reviews.csv ({os.path.getsize('data/sample_reviews.csv') / 1e6:.1f} MB)")
    print(f"\nPin this in requirements.txt:  scikit-learn=={sklearn.__version__}")


if __name__ == "__main__":
    main()

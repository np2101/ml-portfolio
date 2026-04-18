"""
train.py — Sentiment Analysis with TF-IDF + Logistic Regression on IMDb data
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_files
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, f1_score
import nltk
nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.metrics import print_metrics

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH = "models/sentiment_pipeline.pkl"
RANDOM_STATE = 42

# ── Data ──────────────────────────────────────────────────────────────────────
def load_imdb_sample() -> tuple[list[str], list[int]]:
    """
    Uses sklearn's built-in 20newsgroups as a proxy if IMDb isn't downloaded.
    For real IMDb: download from https://ai.stanford.edu/~amaas/data/sentiment/
    and adjust the path below.
    """
    from sklearn.datasets import fetch_20newsgroups
    print("Loading 20 Newsgroups dataset (alt.atheism vs sci.space) as demo...")
    cats = ["alt.atheism", "sci.space"]
    data = fetch_20newsgroups(subset="all", categories=cats,
                              remove=("headers","footers","quotes"),
                              random_state=RANDOM_STATE)
    return data.data, data.target.tolist()


# ── Pipeline ──────────────────────────────────────────────────────────────────
def build_pipeline() -> Pipeline:
    stop_words = stopwords.words("english")
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=50_000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words=stop_words,
            min_df=2,
        )),
        ("clf", LogisticRegression(
            C=1.0,
            max_iter=1000,
            solver="lbfgs",
            random_state=RANDOM_STATE,
        )),
    ])


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    os.makedirs("models", exist_ok=True)

    texts, labels = load_imdb_sample()
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=RANDOM_STATE, stratify=labels
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    pipeline = build_pipeline()

    # 5-fold cross-validation
    print("\nRunning 5-fold cross-validation...")
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="f1_macro")
    print(f"CV F1 (macro): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Final fit
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    print("\nTest Set Report:")
    print(classification_report(y_test, y_pred))
    print_metrics(y_test, y_pred, task="classification")

    joblib.dump(pipeline, MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()

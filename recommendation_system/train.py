"""
train.py — Collaborative Filtering Recommendation System using SVD
Dataset: MovieLens 100K (auto-downloaded via surprise)
"""

import os
import sys
import pickle
import pandas as pd
from surprise import Dataset, Reader, SVD, accuracy
from surprise.model_selection import cross_validate, train_test_split

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

MODEL_PATH = "models/svd_recommender.pkl"
DATA_PATH  = "models/ratings_data.pkl"


# ── Data ──────────────────────────────────────────────────────────────────────
def load_movielens():
    """Load MovieLens 100K via surprise (auto-downloads)."""
    print("Loading MovieLens 100K dataset...")
    data = Dataset.load_builtin("ml-100k")
    return data


# ── Model ─────────────────────────────────────────────────────────────────────
def build_svd() -> SVD:
    return SVD(
        n_factors=100,
        n_epochs=20,
        lr_all=0.005,
        reg_all=0.02,
        random_state=42,
        verbose=False,
    )


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    os.makedirs("models", exist_ok=True)

    data  = load_movielens()
    model = build_svd()

    print("Running 5-fold cross-validation...")
    cv_results = cross_validate(model, data, measures=["RMSE", "MAE"], cv=5, verbose=True)

    print(f"\nCV RMSE: {cv_results['test_rmse'].mean():.4f} ± {cv_results['test_rmse'].std():.4f}")
    print(f"CV MAE:  {cv_results['test_mae'].mean():.4f}  ± {cv_results['test_mae'].std():.4f}")

    # Final model on full dataset
    trainset, testset = train_test_split(data, test_size=0.2, random_state=42)
    model.fit(trainset)
    predictions = model.test(testset)

    rmse = accuracy.rmse(predictions, verbose=False)
    mae  = accuracy.mae(predictions, verbose=False)
    print(f"\nHeld-out Test  RMSE: {rmse:.4f}  MAE: {mae:.4f}")

    # Retrain on the full dataset before saving
    full_trainset = data.build_full_trainset()
    model.fit(full_trainset)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(DATA_PATH, "wb") as f:
        pickle.dump(full_trainset, f)

    print(f"\nModel saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()

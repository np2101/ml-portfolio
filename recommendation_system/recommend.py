"""
recommend.py — Get top-N movie recommendations for a given user
Usage: python recommend.py --user_id 42 --top_n 10
"""

import argparse
import pickle
import os
from surprise import Dataset

MODEL_PATH = "models/svd_recommender.pkl"


def load_model_and_data():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model not found. Run train.py first.")
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    # Reload the dataset to get item/user mappings
    data = Dataset.load_builtin("ml-100k")
    trainset = data.build_full_trainset()
    return model, trainset


def get_top_n_recommendations(model, trainset, user_id: str, top_n: int = 10):
    """Predict ratings for all movies the user hasn't seen and return top N."""
    # Items the user has already rated
    seen_items = set(trainset.ur[trainset.to_inner_uid(user_id)])

    # Predict on all items not yet seen
    all_items = set(trainset.all_items())
    unseen    = all_items - seen_items

    predictions = [
        (trainset.to_raw_iid(iid), model.predict(user_id, trainset.to_raw_iid(iid)).est)
        for iid in unseen
    ]
    predictions.sort(key=lambda x: x[1], reverse=True)
    return predictions[:top_n]


def main():
    parser = argparse.ArgumentParser(description="Movie recommendations for a user.")
    parser.add_argument("--user_id", type=str, default="42", help="User ID")
    parser.add_argument("--top_n",   type=int, default=10,   help="Number of recommendations")
    args = parser.parse_args()

    model, trainset = load_model_and_data()

    # Validate user exists
    try:
        trainset.to_inner_uid(args.user_id)
    except ValueError:
        print(f"User '{args.user_id}' not found in dataset.")
        return

    recs = get_top_n_recommendations(model, trainset, args.user_id, args.top_n)

    print(f"\nTop {args.top_n} recommendations for User {args.user_id}:\n")
    print(f"{'Rank':<6} {'Movie ID':<12} {'Predicted Rating'}")
    print("─" * 36)
    for rank, (movie_id, score) in enumerate(recs, 1):
        print(f"{rank:<6} {movie_id:<12} {score:.3f}")


if __name__ == "__main__":
    main()

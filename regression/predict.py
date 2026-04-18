"""
predict.py — Predict house price for custom inputs
"""

import joblib
import numpy as np
import pandas as pd

MODEL_PATH    = "models/house_price_rf.pkl"
FEATURE_NAMES = ["MedInc","HouseAge","AveRooms","AveBedrms","Population","AveOccup","Latitude","Longitude"]


def load_model():
    return joblib.load(MODEL_PATH)


def predict(features: dict) -> float:
    model = load_model()
    df    = pd.DataFrame([features])
    price = model.predict(df)[0]
    return round(price * 100_000, 2)   # back to actual dollars


def main():
    # Example house
    sample = {
        "MedInc":      8.3252,
        "HouseAge":    41.0,
        "AveRooms":    6.984,
        "AveBedrms":   1.023,
        "Population":  322.0,
        "AveOccup":    2.555,
        "Latitude":    37.88,
        "Longitude":  -122.23,
    }

    price = predict(sample)
    print("Input features:")
    for k, v in sample.items():
        print(f"  {k}: {v}")
    print(f"\nPredicted House Price: ${price:,.2f}")


if __name__ == "__main__":
    main()

"""
predict.py — Run inference with the trained sentiment classifier
Usage: python predict.py --text "This movie was fantastic!"
"""

import argparse
import joblib
import os

MODEL_PATH = "models/sentiment_pipeline.pkl"
LABEL_MAP  = {0: "Negative 👎", 1: "Positive 👍"}


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at '{MODEL_PATH}'. Run train.py first.")
    return joblib.load(MODEL_PATH)


def predict(text: str, model) -> dict:
    label    = model.predict([text])[0]
    proba    = model.predict_proba([text])[0]
    return {
        "text":       text,
        "prediction": LABEL_MAP[label],
        "confidence": round(float(max(proba)) * 100, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Predict sentiment of a text.")
    parser.add_argument("--text", type=str, required=True, help="Input text to classify")
    args = parser.parse_args()

    model  = load_model()
    result = predict(args.text, model)

    print(f"\nText:       {result['text']}")
    print(f"Prediction: {result['prediction']}")
    print(f"Confidence: {result['confidence']}%")


if __name__ == "__main__":
    main()

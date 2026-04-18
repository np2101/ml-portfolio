"""
train.py — House Price Prediction using Random Forest + sklearn Pipeline
Dataset: California Housing (sklearn built-in)
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.metrics import print_metrics
from utils.visualizer import plot_feature_importance

# ── Config ────────────────────────────────────────────────────────────────────
RANDOM_STATE = 42
MODEL_PATH   = "models/house_price_rf.pkl"


# ── Data ──────────────────────────────────────────────────────────────────────
def load_data():
    housing = fetch_california_housing(as_frame=True)
    X, y    = housing.data, housing.target
    print(f"Dataset shape: {X.shape}")
    print(f"Target (median house value in $100k): min={y.min():.2f}, max={y.max():.2f}")
    return X, y, housing.feature_names


# ── Models ────────────────────────────────────────────────────────────────────
def get_models():
    return {
        "Ridge Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ]),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=None, min_samples_leaf=2,
            n_jobs=-1, random_state=RANDOM_STATE
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.1, max_depth=4,
            random_state=RANDOM_STATE
        ),
    }


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    os.makedirs("models", exist_ok=True)

    X, y, feature_names = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    models    = get_models()
    best_r2   = -np.inf
    best_name = None

    print("\n── Comparing Models (5-fold CV) ──────────────────────────────")
    for name, model in models.items():
        cv_r2 = cross_val_score(model, X_train, y_train, cv=5, scoring="r2", n_jobs=-1)
        print(f"{name:<25}  CV R² = {cv_r2.mean():.4f} ± {cv_r2.std():.4f}")
        if cv_r2.mean() > best_r2:
            best_r2   = cv_r2.mean()
            best_name = name

    # Train best model on full training set
    print(f"\nBest model: {best_name}")
    best_model = models[best_name]
    best_model.fit(X_train, y_train)
    y_pred = best_model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae  = mean_absolute_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)

    print(f"\nTest Results:")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  MAE  : {mae:.4f}")
    print(f"  R²   : {r2:.4f}")

    # Feature importance (Random Forest / GBM)
    raw_model = best_model if not hasattr(best_model, "named_steps") else best_model.named_steps.get("model", best_model)
    if hasattr(raw_model, "feature_importances_"):
        plot_feature_importance(raw_model.feature_importances_, feature_names,
                                title=f"{best_name} — Feature Importance",
                                save_path="models/feature_importance.png")

    # Actual vs Predicted plot
    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, y_pred, alpha=0.3, s=10)
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    plt.plot(lims, lims, "r--", lw=1.5, label="Perfect Prediction")
    plt.xlabel("Actual Price ($100k)")
    plt.ylabel("Predicted Price ($100k)")
    plt.title("Actual vs Predicted House Prices")
    plt.legend()
    plt.tight_layout()
    plt.savefig("models/actual_vs_predicted.png", dpi=150)
    plt.close()

    joblib.dump(best_model, MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()

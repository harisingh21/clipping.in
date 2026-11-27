"""Train scikit-learn regression models on 32 MR.HiSum videos and export .pkl via joblib."""

import json
import os
import sys

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.insert(0, os.getcwd())
from app.ml.model import FEATURE_NAMES  # noqa: E402
from app.ml.online_trainer import _load_mrhisum_split  # noqa: E402

REGRESSOR_PKL_PATH = os.path.join("app", "ml", "highlight_regressor.pkl")
REGRESSOR_REPORT_PATH = os.path.join("app", "ml", "regressor_report.json")


def _eval_reg(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "mse": round(mse, 5),
        "rmse": round(rmse, 5),
        "mae": round(mae, 5),
        "r2_score": round(r2, 5),
    }


def train_regressor() -> dict:
    train_samples, val_samples = _load_mrhisum_split()
    if len(train_samples) + len(val_samples) < 30:
        raise RuntimeError("Need >= 30 MR.HiSum videos in data/mrhisum_features_cache.npz")

    X_train = np.concatenate([s["X"] for s in train_samples], axis=0)
    y_train = np.concatenate([s["y"] for s in train_samples], axis=0)
    X_val = np.concatenate([s["X"] for s in val_samples], axis=0)
    y_val = np.concatenate([s["y"] for s in val_samples], axis=0)

    models = {
        "LinearRegression": LinearRegression(),
        "RidgeRegression": Ridge(alpha=50.0),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=150,
            max_depth=4,
            min_samples_leaf=30,
            random_state=42,
            n_jobs=-1,
        ),
    }

    comparison = {}
    best_name = None
    best_model = None
    best_val_mse = float("inf")

    for name, reg in models.items():
        reg.fit(X_train, y_train)
        train_metrics = _eval_reg(y_train, np.clip(reg.predict(X_train), 0.0, 1.0))
        val_metrics = _eval_reg(y_val, np.clip(reg.predict(X_val), 0.0, 1.0))
        comparison[name] = {"train": train_metrics, "val": val_metrics}
        print(f"{name:22s} | val_mse={val_metrics['mse']} | val_rmse={val_metrics['rmse']} | val_r2={val_metrics['r2_score']}")
        if val_metrics["mse"] < best_val_mse:
            best_val_mse = val_metrics["mse"]
            best_name = name
            best_model = reg

    feature_importances = {}
    if hasattr(best_model, "feature_importances_"):
        feature_importances = {
            fname: round(float(imp), 4)
            for fname, imp in sorted(
                zip(FEATURE_NAMES, best_model.feature_importances_),
                key=lambda x: x[1],
                reverse=True,
            )
        }
    elif hasattr(best_model, "coef_"):
        feature_importances = {
            fname: round(float(abs(c)), 4)
            for fname, c in sorted(
                zip(FEATURE_NAMES, best_model.coef_),
                key=lambda x: abs(x[1]),
                reverse=True,
            )
        }

    os.makedirs(os.path.dirname(REGRESSOR_PKL_PATH), exist_ok=True)
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "feature_names": FEATURE_NAMES,
            "dataset": "MR.HiSum (32 videos)",
        },
        REGRESSOR_PKL_PATH,
    )

    report = {
        "selected_model": best_name,
        "artifact_path": REGRESSOR_PKL_PATH,
        "total_videos": len(train_samples) + len(val_samples),
        "train_videos": len(train_samples),
        "val_videos": len(val_samples),
        "train_frames": int(len(y_train)),
        "val_frames": int(len(y_val)),
        "feature_names": FEATURE_NAMES,
        "val_metrics": comparison[best_name]["val"],
        "train_metrics": comparison[best_name]["train"],
        "model_comparison": comparison,
        "feature_importances": feature_importances,
    }
    with open(REGRESSOR_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"SAVED {REGRESSOR_PKL_PATH} ({best_name}) -> val={report['val_metrics']}")
    return report


if __name__ == "__main__":
    train_regressor()

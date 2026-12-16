"""Training pipeline for Bike Sharing Demand Prediction (Kelompok 10).

Reproduces the preprocessing, chronological 80/20 split, and 4-model benchmark
from UAS_Big_Data_ML_Kelompok_10_Bike_Sharing.ipynb, then persists the trained
models and real dataset summary metrics for the web application.
"""

from __future__ import annotations

import json
import urllib.request
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
UCI_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"

FEATURE_COLS = [
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
    "day",
    "dayofyear",
]


def ensure_dataset(csv_path: Path | None = None) -> Path:
    """Return path to hour.csv, downloading from UCI ML Repository if missing."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    target = csv_path or (DATA_DIR / "hour.csv")
    if target.exists():
        return target

    zip_path = DATA_DIR / "bike_sharing_dataset.zip"
    print(f"Downloading UCI Bike Sharing dataset to {zip_path}...")
    urllib.request.urlretrieve(UCI_URL, zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            if member.endswith("hour.csv"):
                with zf.open(member) as src, open(target, "wb") as dst:
                    dst.write(src.read())
                break

    if not target.exists():
        raise FileNotFoundError("hour.csv not found inside downloaded archive.")
    return target


def build_models() -> dict[str, Pipeline]:
    """Instantiate the four regression pipelines from the Kelompok 10 notebook."""
    return {
        "Linear Regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=250,
                        max_depth=None,
                        min_samples_split=2,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Extra Trees": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    ExtraTreesRegressor(
                        n_estimators=250,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "HistGradient Boosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=200,
                        learning_rate=0.08,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def train_and_export(csv_path: Path | None = None) -> dict:
    """Run full training, evaluation, and artifact export."""
    data_path = ensure_dataset(csv_path)
    df = pd.read_csv(data_path).drop_duplicates().copy()
    df["dteday"] = pd.to_datetime(df["dteday"], errors="coerce")
    df["day"] = df["dteday"].dt.day
    df["dayofyear"] = df["dteday"].dt.dayofyear

    X = df[FEATURE_COLS].copy()
    y = df["cnt"].copy()

    split_index = int(len(X) * 0.80)
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

    models = build_models()
    trained_models: dict[str, Pipeline] = {}
    results = []

    for name, pipeline in models.items():
        print(f"Training {name}...")
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        trained_models[name] = pipeline
        results.append(
            {
                "model": name,
                "mae": round(float(mean_absolute_error(y_test, pred)), 2),
                "rmse": round(float(np.sqrt(mean_squared_error(y_test, pred))), 2),
                "r2": round(float(r2_score(y_test, pred)), 4),
            }
        )

    results.sort(key=lambda r: r["rmse"])
    best_model_name = results[0]["model"]

    hourly_work = (
        df[df["workingday"] == 1].groupby("hr")["cnt"].mean().round(1).to_dict()
    )
    hourly_off = (
        df[df["workingday"] == 0].groupby("hr")["cnt"].mean().round(1).to_dict()
    )
    weather_avg = df.groupby("weathersit")["cnt"].mean().round(1).to_dict()

    metrics_payload = {
        "project": {
            "title": "Prediksi Jumlah Penyewaan Sepeda (Bike Sharing)",
            "group": "Kelompok 10",
            "members": ["Laura", "M Ihsan Almi"],
            "course": "Big Data dan Machine Learning",
        },
        "dataset": {
            "rows": int(len(df)),
            "features": len(FEATURE_COLS),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "date_start": str(df["dteday"].min().date()),
            "date_end": str(df["dteday"].max().date()),
            "test_start": str(df["dteday"].iloc[split_index].date()),
            "cnt_mean": round(float(y.mean()), 1),
            "cnt_median": round(float(y.median()), 1),
            "cnt_q25": round(float(y.quantile(0.25)), 1),
            "cnt_q75": round(float(y.quantile(0.75)), 1),
            "cnt_max": int(y.max()),
        },
        "best_model": best_model_name,
        "models": results,
        "patterns": {
            "hourly_workingday": {int(k): v for k, v in hourly_work.items()},
            "hourly_non_workingday": {int(k): v for k, v in hourly_off.items()},
            "weather_avg": {int(k): v for k, v in weather_avg.items()},
        },
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "models": trained_models,
            "best_model_name": best_model_name,
            "feature_cols": FEATURE_COLS,
        },
        ARTIFACTS_DIR / "model_bundle.joblib",
        compress=3,
    )
    (ARTIFACTS_DIR / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    print(f"Done. Best model: {best_model_name} (RMSE={results[0]['rmse']})")
    return metrics_payload


if __name__ == "__main__":
    train_and_export()

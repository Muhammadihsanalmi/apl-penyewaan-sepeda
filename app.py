"""FastAPI backend for Bike Sharing Demand Prediction (Kelompok 10)."""

from __future__ import annotations

import json
from datetime import date as DateType
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="Bike Sharing Demand Prediction — Kelompok 10",
    version="1.0.0",
)


@app.middleware("http")
async def disable_static_cache(request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store"
    return response

_bundle: dict | None = None
_metrics: dict | None = None


def get_bundle() -> dict:
    global _bundle
    if _bundle is None:
        bundle_path = ARTIFACTS_DIR / "model_bundle.joblib"
        if not bundle_path.exists():
            raise HTTPException(
                status_code=503,
                detail="Model belum tersedia. Jalankan train.py terlebih dahulu.",
            )
        _bundle = joblib.load(bundle_path)
    return _bundle


def get_metrics() -> dict:
    global _metrics
    if _metrics is None:
        metrics_path = ARTIFACTS_DIR / "metrics.json"
        if not metrics_path.exists():
            raise HTTPException(
                status_code=503,
                detail="Metrik evaluasi belum tersedia. Jalankan train.py terlebih dahulu.",
            )
        _metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    return _metrics


def derive_season(d: DateType) -> int:
    """Map calendar date to UCI Bike Sharing season (1=Spring, 2=Summer, 3=Fall, 4=Winter)."""
    md = (d.month, d.day)
    if (3, 21) <= md <= (6, 20):
        return 2
    if (6, 21) <= md <= (9, 22):
        return 3
    if (9, 23) <= md <= (12, 20):
        return 4
    return 1


class PredictRequest(BaseModel):
    date: DateType = Field(..., description="Tanggal prediksi (YYYY-MM-DD)")
    hr: int = Field(..., ge=0, le=23, description="Jam (0-23)")
    weathersit: Literal[1, 2, 3, 4] = Field(
        ..., description="Kondisi cuaca (1=Cerah, 2=Berkabut, 3=Hujan Ringan, 4=Hujan Lebat)"
    )
    temp_c: float = Field(..., ge=-10.0, le=45.0, description="Suhu aktual (°C)")
    atemp_c: float = Field(..., ge=-15.0, le=50.0, description="Suhu terasa (°C)")
    humidity: float = Field(..., ge=0.0, le=100.0, description="Kelembaban (%)")
    windspeed_kmh: float = Field(..., ge=0.0, le=67.0, description="Kecepatan angin (km/h)")
    holiday: Literal[0, 1] = Field(0, description="Hari libur nasional (0/1)")
    yr: Literal[0, 1] | None = Field(None, description="Tahun model (0=2011, 1=2012)")
    season: Literal[1, 2, 3, 4] | None = Field(None, description="Musim (1-4)")
    workingday: Literal[0, 1] | None = Field(None, description="Hari kerja (0/1)")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/overview")
def overview() -> dict:
    return get_metrics()


@app.post("/api/predict")
def predict(req: PredictRequest) -> dict:
    bundle = get_bundle()
    metrics = get_metrics()

    # UCI dataset weekday: 0=Sunday .. 6=Saturday; Python weekday(): 0=Monday .. 6=Sunday
    uci_weekday = (req.date.weekday() + 1) % 7
    workingday = (
        req.workingday
        if req.workingday is not None
        else (0 if (req.holiday == 1 or uci_weekday in (0, 6)) else 1)
    )
    season = req.season if req.season is not None else derive_season(req.date)
    yr = req.yr if req.yr is not None else (0 if req.date.year <= 2011 else 1)

    features = {
        "season": int(season),
        "yr": int(yr),
        "mnth": int(req.date.month),
        "hr": int(req.hr),
        "holiday": int(req.holiday),
        "weekday": int(uci_weekday),
        "workingday": int(workingday),
        "weathersit": int(req.weathersit),
        "temp": round(float(np.clip(req.temp_c / 41.0, 0.0, 1.0)), 4),
        "atemp": round(float(np.clip(req.atemp_c / 50.0, 0.0, 1.0)), 4),
        "hum": round(float(np.clip(req.humidity / 100.0, 0.0, 1.0)), 4),
        "windspeed": round(float(np.clip(req.windspeed_kmh / 67.0, 0.0, 1.0)), 4),
        "day": int(req.date.day),
        "dayofyear": int(req.date.timetuple().tm_yday),
    }

    X_input = pd.DataFrame([features], columns=bundle["feature_cols"])
    all_preds: dict[str, int] = {}
    raw_best = 0.0
    best_name = bundle["best_model_name"]

    for name, model in bundle["models"].items():
        val = float(model.predict(X_input)[0])
        if name == best_name:
            raw_best = val
        all_preds[name] = max(0, int(round(val)))

    best_count = all_preds[best_name]
    ds = metrics["dataset"]
    if best_count < ds["cnt_q25"]:
        tier = "Rendah"
    elif best_count < ds["cnt_median"]:
        tier = "Sedang"
    elif best_count < ds["cnt_q75"]:
        tier = "Tinggi"
    else:
        tier = "Puncak"

    return {
        "best_model": best_name,
        "predicted_count": best_count,
        "raw_prediction": round(raw_best, 2),
        "demand_tier": tier,
        "all_models": all_preds,
        "normalized_features": features,
    }


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")

"""FastAPI application exposing the prediction endpoint."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model.run_model import run_model


class PredictRequest(BaseModel):
    upstream_flow_series: list[list[float]] = Field(..., description="[[time_h, flow_m3_s], ...]")
    reach_length_km: float
    slope: float
    roughness: float
    source_km: float
    release_time_h: float
    mass_kg: float
    decay_rate_per_day: float = 0.0
    downstream_sections_km: list[float]
    velocity_m_s: float | None = None


app = FastAPI(title="Water Quality Rapid Forecast API", version="1.0.0")


@app.post("/predict")
def predict(payload: PredictRequest) -> dict:
    try:
        return run_model(payload.model_dump())
    except Exception as exc:  # pragma: no cover - API boundary
        raise HTTPException(status_code=400, detail=str(exc)) from exc


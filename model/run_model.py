"""High-level orchestration for hydrodynamic routing and water quality."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import json

import numpy as np
import yaml

from .idz_model import IDZModel, build_default_calibration, IDZCalibrationTable, IDZPoint
from .water_quality import WaterQualityModel


def _load_optional_config(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    path = Path(value)
    if not path.exists():
        raise ValueError(f"configuration file not found: {value}")
    if path.suffix.lower() in {".yaml", ".yml"}:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    raise ValueError("config file must be JSON or YAML")


def _validate_upstream_flow_series(series: list[list[float]]) -> list[list[float]]:
    if not series:
        raise ValueError("upstream_flow_series is required")
    normalized = []
    prev_time = None
    for row in series:
        if len(row) != 2:
            raise ValueError("upstream_flow_series must contain [time_h, flow_m3_s] pairs")
        time_h = float(row[0])
        flow = float(row[1])
        if time_h < 0:
            raise ValueError("time values must be non-negative")
        if flow < 0:
            raise ValueError("flow values must be non-negative")
        if prev_time is not None and time_h <= prev_time:
            raise ValueError("time values must be strictly increasing")
        normalized.append([time_h, flow])
        prev_time = time_h
    return normalized


def _build_calibration_from_input(input_dict: dict[str, Any], upstream: list[list[float]]) -> IDZCalibrationTable:
    if "idz_calibration_table" in input_dict and input_dict["idz_calibration_table"]:
        points = [
            IDZPoint(
                mean_flow_m3_s=float(item["mean_flow_m3_s"]),
                k=float(item.get("k", 1.0)),
                tau_h=float(item.get("tau_h", 1.0)),
                theta_h=float(item.get("theta_h", 0.0)),
            )
            for item in input_dict["idz_calibration_table"]
        ]
        return IDZCalibrationTable(points=points)

    representative_flow = float(np.median([row[1] for row in upstream]))
    return build_default_calibration(
        reach_length_km=float(input_dict.get("reach_length_km", 1.0)),
        slope=float(input_dict.get("slope", 0.001)),
        roughness=float(input_dict.get("roughness", 0.035)),
        representative_flow_m3_s=representative_flow,
    )


def run_model(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Run the coupled hydrodynamic and water quality model."""

    if not isinstance(input_dict, dict):
        raise TypeError("input_dict must be a dictionary")

    merged = dict(input_dict)
    config_value = merged.get("config")
    if config_value is not None:
        config_data = _load_optional_config(config_value)
        merged = {**config_data, **merged}
        merged.pop("config", None)

    input_dict = merged

    upstream_series = _validate_upstream_flow_series(input_dict["upstream_flow_series"])
    reach_length_km = float(input_dict.get("reach_length_km", 0.0))
    slope = float(input_dict.get("slope", 0.001))
    roughness = float(input_dict.get("roughness", 0.035))
    source_km = float(input_dict.get("source_km", 0.0))
    release_time_h = float(input_dict.get("release_time_h", 0.0))
    mass_kg = float(input_dict.get("mass_kg", 0.0))
    decay_rate_per_day = float(input_dict.get("decay_rate_per_day", 0.0))
    downstream_sections_km = [float(item) for item in input_dict.get("downstream_sections_km", [])]
    velocity_m_s = input_dict.get("velocity_m_s")

    if reach_length_km <= 0:
        raise ValueError("reach_length_km must be positive")
    if slope < 0:
        raise ValueError("slope must be non-negative")
    if roughness <= 0:
        raise ValueError("roughness must be positive")
    if mass_kg < 0:
        raise ValueError("mass_kg must be non-negative")
    if decay_rate_per_day < 0:
        raise ValueError("decay_rate_per_day must be non-negative")

    calibration = _build_calibration_from_input(input_dict, upstream_series)
    idz_model = IDZModel(calibration)
    downstream_flow_series = idz_model.route_series(upstream_series)

    quality_model = WaterQualityModel(
        velocity_a=float(input_dict.get("velocity_a", 0.6)),
        velocity_b=float(input_dict.get("velocity_b", 0.3)),
    )
    quality_result = quality_model.solve(
        upstream_flow_series=downstream_flow_series,
        reach_length_km=reach_length_km,
        source_km=source_km,
        release_time_h=release_time_h,
        mass_kg=mass_kg,
        decay_rate_per_day=decay_rate_per_day,
        downstream_sections_km=downstream_sections_km,
        velocity_m_s=float(velocity_m_s) if velocity_m_s is not None else None,
    )

    return {
        "downstream_sections": [
            {
                "km": item.km,
                "arrival_h": item.arrival_h,
                "peak_mgl": item.peak_mgl,
                "peak_time_h": item.peak_time_h,
            }
            for item in quality_result.sections
        ],
        "downstream_flow_series": downstream_flow_series,
    }

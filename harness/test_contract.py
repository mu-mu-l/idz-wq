"""Contract tests for the run_model interface."""

from __future__ import annotations

import math

import pytest

from model.run_model import run_model


def test_run_model_contract(constant_flow_series: list[list[float]]) -> None:
    result = run_model(
        {
            "upstream_flow_series": constant_flow_series,
            "reach_length_km": 10.0,
            "slope": 0.001,
            "roughness": 0.035,
            "source_km": 0.0,
            "release_time_h": 0.0,
            "mass_kg": 100.0,
            "decay_rate_per_day": 0.0,
            "downstream_sections_km": [5.0, 10.0],
            "velocity_m_s": 1.2,
        }
    )

    assert "downstream_sections" in result
    assert isinstance(result["downstream_sections"], list)
    assert len(result["downstream_sections"]) == 2
    for item in result["downstream_sections"]:
        assert set(item) == {"km", "arrival_h", "peak_mgl", "peak_time_h"}
        assert item["km"] >= 0.0
        assert item["peak_mgl"] >= 0.0
        assert item["peak_time_h"] >= 0.0 or math.isnan(item["peak_time_h"])


def test_negative_inputs_raise_value_error(constant_flow_series: list[list[float]]) -> None:
    with pytest.raises(ValueError):
        run_model(
            {
                "upstream_flow_series": constant_flow_series,
                "reach_length_km": 10.0,
                "slope": 0.001,
                "roughness": 0.035,
                "source_km": 0.0,
                "release_time_h": 0.0,
                "mass_kg": -1.0,
                "decay_rate_per_day": 0.0,
                "downstream_sections_km": [5.0],
            }
        )


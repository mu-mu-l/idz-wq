"""Physics-based validation tests."""

from __future__ import annotations

import math

import numpy as np

from model.run_model import run_model


def test_constant_velocity_arrival_time(constant_flow_series: list[list[float]]) -> None:
    velocity_m_s = 1.5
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
            "velocity_m_s": velocity_m_s,
        }
    )

    for section in result["downstream_sections"]:
        expected = section["km"] * 1000.0 / velocity_m_s / 3600.0
        assert expected > 0
        rel_error = abs(section["arrival_h"] - expected) / expected
        assert rel_error < 0.01


def test_zero_source_response(constant_flow_series: list[list[float]]) -> None:
    result = run_model(
        {
            "upstream_flow_series": constant_flow_series,
            "reach_length_km": 10.0,
            "slope": 0.001,
            "roughness": 0.035,
            "source_km": 0.0,
            "release_time_h": 0.0,
            "mass_kg": 0.0,
            "decay_rate_per_day": 0.0,
            "downstream_sections_km": [5.0, 10.0],
            "velocity_m_s": 1.2,
        }
    )

    for section in result["downstream_sections"]:
        assert section["peak_mgl"] == 0.0
        assert math.isnan(section["arrival_h"]) or section["arrival_h"] >= 0.0


def test_decay_monotonicity(constant_flow_series: list[list[float]]) -> None:
    base = run_model(
        {
            "upstream_flow_series": constant_flow_series,
            "reach_length_km": 10.0,
            "slope": 0.001,
            "roughness": 0.035,
            "source_km": 0.0,
            "release_time_h": 0.0,
            "mass_kg": 100.0,
            "decay_rate_per_day": 0.0,
            "downstream_sections_km": [10.0],
            "velocity_m_s": 1.0,
        }
    )
    decayed = run_model(
        {
            "upstream_flow_series": constant_flow_series,
            "reach_length_km": 10.0,
            "slope": 0.001,
            "roughness": 0.035,
            "source_km": 0.0,
            "release_time_h": 0.0,
            "mass_kg": 100.0,
            "decay_rate_per_day": 2.0,
            "downstream_sections_km": [10.0],
            "velocity_m_s": 1.0,
        }
    )

    assert decayed["downstream_sections"][0]["peak_mgl"] <= base["downstream_sections"][0]["peak_mgl"]


def test_mass_conservation_constant_flow(constant_flow_series: list[list[float]]) -> None:
    mass_kg = 100.0
    result = run_model(
        {
            "upstream_flow_series": constant_flow_series,
            "reach_length_km": 10.0,
            "slope": 0.001,
            "roughness": 0.035,
            "source_km": 0.0,
            "release_time_h": 0.0,
            "mass_kg": mass_kg,
            "decay_rate_per_day": 0.0,
            "downstream_sections_km": [10.0],
            "velocity_m_s": 1.0,
        }
    )
    from model.water_quality import WaterQualityModel

    model = WaterQualityModel()
    detailed = model.solve(
        upstream_flow_series=result["downstream_flow_series"],
        reach_length_km=10.0,
        source_km=0.0,
        release_time_h=0.0,
        mass_kg=mass_kg,
        decay_rate_per_day=0.0,
        downstream_sections_km=[10.0],
        velocity_m_s=1.0,
        return_timeseries=True,
    )
    flux_kg_s = (detailed.concentration_mgl[:, 0] / 1000.0) * detailed.flow_m3_s
    recovered_mass = float(np.trapezoid(flux_kg_s, x=detailed.time_h * 3600.0))
    rel_error = abs(recovered_mass - mass_kg) / mass_kg
    assert rel_error < 0.05

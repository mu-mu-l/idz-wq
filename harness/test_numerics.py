"""Numerical stability tests."""

from __future__ import annotations

import warnings

import numpy as np

from model.run_model import run_model


def test_large_time_step_warns_and_stays_finite() -> None:
    series = [[0.0, 20.0], [6.0, 20.0], [12.0, 20.0]]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = run_model(
            {
                "upstream_flow_series": series,
                "reach_length_km": 5.0,
                "slope": 0.001,
                "roughness": 0.035,
                "source_km": 0.0,
                "release_time_h": 0.0,
                "mass_kg": 50.0,
                "decay_rate_per_day": 0.0,
                "downstream_sections_km": [5.0],
                "velocity_m_s": 1.0,
            }
        )

    assert result["downstream_sections"][0]["peak_mgl"] >= 0.0
    assert any("internally substep" in str(item.message) for item in caught)


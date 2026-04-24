"""Shared pytest fixtures for the harness."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture()
def constant_flow_series() -> list[list[float]]:
    times = np.arange(0.0, 25.0, 1.0)
    flows = np.full_like(times, 30.0, dtype=float)
    return [[float(t), float(q)] for t, q in zip(times, flows)]


@pytest.fixture()
def synthetic_flood_series() -> list[list[float]]:
    times = np.arange(0.0, 49.0, 1.0)
    peak = 24.0
    flows = 20.0 + 35.0 * np.exp(-0.5 * ((times - peak) / 5.0) ** 2)
    return [[float(t), float(q)] for t, q in zip(times, flows)]


@pytest.fixture()
def routed_reference() -> list[list[float]]:
    times = np.arange(0.0, 49.0, 1.0)
    peak = 26.0
    flows = 18.0 + 32.0 * np.exp(-0.5 * ((times - peak) / 6.0) ** 2)
    return [[float(t), float(q)] for t, q in zip(times, flows)]


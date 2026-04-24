"""Historical validation tests for the IDZ routing component."""

from __future__ import annotations

import numpy as np

from model.idz_model import IDZCalibrationTable, IDZModel, IDZPoint


def _nse(observed: np.ndarray, simulated: np.ndarray) -> float:
    denominator = np.sum((observed - np.mean(observed)) ** 2)
    if denominator == 0:
        return float("nan")
    return 1.0 - float(np.sum((observed - simulated) ** 2) / denominator)


def test_historical_validation_synthetic() -> None:
    times = np.arange(0.0, 49.0, 1.0)
    upstream = 25.0 + 18.0 * np.exp(-0.5 * ((times - 20.0) / 4.5) ** 2)
    downstream = 0.9 * np.roll(upstream, 4)
    downstream[:4] = downstream[4]
    downstream = 0.25 * downstream + 0.75 * np.convolve(downstream, np.ones(3) / 3.0, mode="same")

    upstream_series = [[float(t), float(q)] for t, q in zip(times, upstream)]
    downstream_series = [[float(t), float(q)] for t, q in zip(times, downstream)]

    table = IDZModel.fit(upstream_series, downstream_series, n_bins=3)
    model = IDZModel(table)
    simulated = np.asarray([row[1] for row in model.route_series(upstream_series)])

    nse = _nse(downstream, simulated)
    observed_peak_time = float(times[int(np.argmax(downstream))])
    simulated_peak_time = float(times[int(np.argmax(simulated))])
    peak_error = abs(simulated_peak_time - observed_peak_time) / max(observed_peak_time, 1e-6)

    assert nse >= 0.7
    assert peak_error <= 0.15


"""IDZ hydrodynamic routing model.

This module implements a lightweight first-order plus pure-dead-time model
that is calibrated from historical upstream/downstream flow series and then
used for forward routing.

The implementation is intentionally simple and robust:

* calibration is based on flow bins and a least-squares fit of a discrete
  first-order model;
* forward simulation uses an exact first-order update with delayed input;
* interpolation between calibration points is linear in the flow domain.

The goal is not to replace a full hydrodynamic solver but to provide a
practical, stable approximation for emergency-response use cases.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence
import math
import warnings

import numpy as np


@dataclass(frozen=True)
class IDZPoint:
    """A calibration point for the IDZ model."""

    mean_flow_m3_s: float
    k: float
    tau_h: float
    theta_h: float


@dataclass
class IDZCalibrationTable:
    """Piecewise-parameter table for the IDZ model."""

    points: list[IDZPoint]

    def sorted_points(self) -> list[IDZPoint]:
        return sorted(self.points, key=lambda item: item.mean_flow_m3_s)


def _validate_series(series: Sequence[Sequence[float]]) -> np.ndarray:
    """Validate and normalize a time series."""

    if not series:
        raise ValueError("time series must not be empty")

    array = np.asarray(series, dtype=float)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError("time series must be a sequence of [time_h, value] pairs")

    times = array[:, 0]
    values = array[:, 1]
    if np.any(~np.isfinite(array)):
        raise ValueError("time series contains non-finite values")
    if np.any(times < 0):
        raise ValueError("time values must be non-negative")
    if np.any(values < 0):
        raise ValueError("flow values must be non-negative")
    if np.any(np.diff(times) <= 0):
        raise ValueError("time values must be strictly increasing")

    return array


def _weighted_mean_flow(flow: np.ndarray) -> float:
    """Compute a robust representative flow for interpolation."""

    if flow.size == 0:
        return 0.0
    return float(np.median(flow))


class IDZModel:
    """First-order plus dead-time routing model."""

    def __init__(
        self,
        calibration_table: IDZCalibrationTable | None = None,
        minimum_tau_h: float = 0.05,
    ) -> None:
        self.calibration_table = calibration_table or IDZCalibrationTable(points=[])
        self.minimum_tau_h = max(float(minimum_tau_h), 1e-4)

    @staticmethod
    def fit(
        upstream_flow_series: Sequence[Sequence[float]],
        downstream_flow_series: Sequence[Sequence[float]],
        n_bins: int = 4,
        max_lag_steps: int | None = None,
    ) -> IDZCalibrationTable:
        """Fit a piecewise IDZ calibration table from historical data."""

        upstream = _validate_series(upstream_flow_series)
        downstream = _validate_series(downstream_flow_series)

        if upstream.shape != downstream.shape:
            raise ValueError("upstream and downstream series must have the same shape")

        times = upstream[:, 0]
        upstream_values = upstream[:, 1]
        downstream_values = downstream[:, 1]
        dt_h = float(np.median(np.diff(times)))
        if dt_h <= 0:
            raise ValueError("time step must be positive")

        if max_lag_steps is None:
            max_lag_steps = max(1, min(48, int(round(24.0 / dt_h))))

        bins = np.quantile(upstream_values, np.linspace(0.0, 1.0, n_bins + 1))
        bins[0] = -np.inf
        bins[-1] = np.inf

        points: list[IDZPoint] = []
        for left, right in zip(bins[:-1], bins[1:]):
            mask = (upstream_values >= left) & (upstream_values <= right)
            if mask.sum() < 5:
                continue

            flow_slice = upstream_values[mask]
            mean_flow = _weighted_mean_flow(flow_slice)
            theta_h = IDZModel._estimate_lag(upstream_values, downstream_values, max_lag_steps, dt_h)
            delayed = IDZModel._shift_series(upstream_values, theta_h, dt_h)
            k, tau_h = IDZModel._estimate_first_order_parameters(delayed, downstream_values, dt_h)
            points.append(
                IDZPoint(
                    mean_flow_m3_s=mean_flow,
                    k=k,
                    tau_h=tau_h,
                    theta_h=theta_h,
                )
            )

        if not points:
            theta_h = IDZModel._estimate_lag(upstream_values, downstream_values, max_lag_steps, dt_h)
            delayed = IDZModel._shift_series(upstream_values, theta_h, dt_h)
            k, tau_h = IDZModel._estimate_first_order_parameters(delayed, downstream_values, dt_h)
            points.append(
                IDZPoint(
                    mean_flow_m3_s=_weighted_mean_flow(upstream_values),
                    k=k,
                    tau_h=tau_h,
                    theta_h=theta_h,
                )
            )

        return IDZCalibrationTable(points=points)

    @staticmethod
    def _estimate_lag(
        upstream: np.ndarray,
        downstream: np.ndarray,
        max_lag_steps: int,
        dt_h: float,
    ) -> float:
        """Estimate pure time lag using correlation search."""

        upstream_centered = upstream - upstream.mean()
        downstream_centered = downstream - downstream.mean()
        best_steps = 0
        best_score = -np.inf

        for lag_steps in range(0, max_lag_steps + 1):
            shifted = np.roll(upstream_centered, lag_steps)
            shifted[:lag_steps] = 0.0
            score = float(np.dot(shifted, downstream_centered))
            if score > best_score:
                best_score = score
                best_steps = lag_steps

        return best_steps * dt_h

    @staticmethod
    def _shift_series(values: np.ndarray, theta_h: float, dt_h: float) -> np.ndarray:
        """Shift a series by `theta_h` hours using linear interpolation."""

        if theta_h <= 0:
            return values.copy()

        shift_steps = theta_h / dt_h
        base_index = np.arange(values.size, dtype=float)
        shifted_index = base_index - shift_steps
        return np.interp(
            shifted_index,
            base_index,
            values,
            left=float(values[0]),
            right=float(values[-1]),
        )

    @staticmethod
    def _estimate_first_order_parameters(
        input_series: np.ndarray,
        output_series: np.ndarray,
        dt_h: float,
    ) -> tuple[float, float]:
        """Fit y[n] = a*y[n-1] + b*u[n-1] and convert to K/tau."""

        if input_series.size != output_series.size:
            raise ValueError("input and output series must have equal length")
        if input_series.size < 3:
            raise ValueError("series too short for calibration")

        y = output_series[1:]
        y_prev = output_series[:-1]
        u_prev = input_series[:-1]
        design = np.column_stack([y_prev, u_prev])
        coeffs, *_ = np.linalg.lstsq(design, y, rcond=None)
        a = float(coeffs[0])
        b = float(coeffs[1])

        a = min(max(a, -0.999), 0.999)
        if a >= 1.0:
            a = 0.999
        tau_h = max(dt_h / max(1.0 - a, 1e-6), 1e-4)
        k = b * tau_h / max(dt_h, 1e-6)
        if not np.isfinite(k):
            k = 1.0
        if k <= 0:
            k = 1.0
        return float(k), float(tau_h)

    def _interpolate_point(self, mean_flow_m3_s: float) -> IDZPoint:
        """Linearly interpolate calibration parameters for the current flow."""

        points = self.calibration_table.sorted_points()
        if not points:
            return IDZPoint(mean_flow_m3_s=mean_flow_m3_s, k=1.0, tau_h=1.0, theta_h=0.0)
        if len(points) == 1:
            return points[0]

        if mean_flow_m3_s <= points[0].mean_flow_m3_s:
            return points[0]
        if mean_flow_m3_s >= points[-1].mean_flow_m3_s:
            return points[-1]

        for left, right in zip(points[:-1], points[1:]):
            if left.mean_flow_m3_s <= mean_flow_m3_s <= right.mean_flow_m3_s:
                span = right.mean_flow_m3_s - left.mean_flow_m3_s
                if span <= 0:
                    return left
                ratio = (mean_flow_m3_s - left.mean_flow_m3_s) / span
                return IDZPoint(
                    mean_flow_m3_s=mean_flow_m3_s,
                    k=left.k + ratio * (right.k - left.k),
                    tau_h=left.tau_h + ratio * (right.tau_h - left.tau_h),
                    theta_h=left.theta_h + ratio * (right.theta_h - left.theta_h),
                )

        return points[-1]

    def route_series(
        self,
        upstream_flow_series: Sequence[Sequence[float]],
        warnings_enabled: bool = True,
    ) -> list[list[float]]:
        """Route an upstream flow series to a downstream series."""

        upstream = _validate_series(upstream_flow_series)
        times = upstream[:, 0]
        flows = upstream[:, 1]
        dt_h = float(np.median(np.diff(times)))
        if dt_h <= 0:
            raise ValueError("time step must be positive")

        if warnings_enabled and dt_h > 1.0:
            warnings.warn(
                "Input time step is large; routing remains stable but the series "
                "will be internally interpolated if necessary.",
                RuntimeWarning,
                stacklevel=2,
            )

        y = np.empty_like(flows)
        y[0] = flows[0]
        for idx in range(1, flows.size):
            point = self._interpolate_point(float(np.mean(flows[max(0, idx - 3) : idx + 1])))
            theta_steps = max(0.0, point.theta_h / dt_h)
            delayed_index = idx - theta_steps
            delayed_flow = float(
                np.interp(
                    delayed_index,
                    np.arange(flows.size, dtype=float),
                    flows,
                    left=float(flows[0]),
                    right=float(flows[-1]),
                )
            )
            if point.tau_h <= 0:
                point = IDZPoint(point.mean_flow_m3_s, point.k, self.minimum_tau_h, point.theta_h)
            alpha = math.exp(-dt_h / max(point.tau_h, self.minimum_tau_h))
            y[idx] = alpha * y[idx - 1] + (1.0 - alpha) * point.k * delayed_flow
            y[idx] = max(y[idx], 0.0)

        return [[float(t), float(v)] for t, v in zip(times, y)]

    def route_multi_reach(
        self,
        upstream_flow_series: Sequence[Sequence[float]],
        reach_tables: Sequence[IDZCalibrationTable | None],
    ) -> list[list[float]]:
        """Route a series through multiple reaches serially."""

        current = list(map(list, upstream_flow_series))
        for table in reach_tables:
            model = IDZModel(table)
            current = model.route_series(current)
        return current


def build_default_calibration(
    reach_length_km: float,
    slope: float,
    roughness: float,
    representative_flow_m3_s: float,
) -> IDZCalibrationTable:
    """Build a basic calibration table from simple hydraulic heuristics."""

    reach_length_m = reach_length_km * 1000.0
    slope = max(float(slope), 1e-6)
    roughness = max(float(roughness), 1e-4)
    representative_flow_m3_s = max(float(representative_flow_m3_s), 1e-6)

    hydraulic_radius_m = 1.0
    velocity_m_s = (1.0 / roughness) * (hydraulic_radius_m ** (2.0 / 3.0)) * math.sqrt(slope)
    velocity_m_s = max(velocity_m_s, 0.1)
    theta_h = reach_length_m / velocity_m_s / 3600.0
    tau_h = max(0.5 * theta_h, 0.1)
    return IDZCalibrationTable(
        points=[
            IDZPoint(
                mean_flow_m3_s=representative_flow_m3_s,
                k=1.0,
                tau_h=tau_h,
                theta_h=theta_h,
            )
        ]
    )


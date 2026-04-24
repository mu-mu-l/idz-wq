"""One-dimensional advection-reaction water quality model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import math
import warnings

import numpy as np


@dataclass(frozen=True)
class SectionPrediction:
    """Summary metrics for one downstream section."""

    km: float
    arrival_h: float
    peak_mgl: float
    peak_time_h: float


@dataclass
class WaterQualityResult:
    """Detailed output from the solver."""

    sections: list[SectionPrediction]
    time_h: np.ndarray
    concentration_mgl: np.ndarray
    flow_m3_s: np.ndarray
    section_indices: list[int]


def _validate_series(series: Sequence[Sequence[float]]) -> np.ndarray:
    if not series:
        raise ValueError("time series must not be empty")
    array = np.asarray(series, dtype=float)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError("time series must be a sequence of [time_h, value] pairs")
    if np.any(~np.isfinite(array)):
        raise ValueError("series contains non-finite values")
    if np.any(array[:, 0] < 0):
        raise ValueError("time values must be non-negative")
    if np.any(array[:, 1] < 0):
        raise ValueError("values must be non-negative")
    if np.any(np.diff(array[:, 0]) <= 0):
        raise ValueError("time values must be strictly increasing")
    return array


def _validate_non_negative(name: str, value: float) -> float:
    value = float(value)
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


class WaterQualityModel:
    """Simple explicit upwind solver for advection-reaction transport."""

    def __init__(
        self,
        velocity_a: float = 0.6,
        velocity_b: float = 0.3,
        cfl_target: float = 0.8,
        default_dx_km: float = 0.1,
    ) -> None:
        self.velocity_a = float(velocity_a)
        self.velocity_b = float(velocity_b)
        self.cfl_target = min(max(float(cfl_target), 0.1), 1.0)
        self.default_dx_km = max(float(default_dx_km), 0.01)

    def velocity_from_flow(
        self,
        flow_m3_s: float,
        velocity_m_s: float | None = None,
    ) -> float:
        """Estimate velocity from flow, or use an explicit override."""

        if velocity_m_s is not None:
            return max(float(velocity_m_s), 1e-6)
        flow_m3_s = max(float(flow_m3_s), 1e-6)
        return max(self.velocity_a * (flow_m3_s ** self.velocity_b), 1e-6)

    def solve(
        self,
        upstream_flow_series: Sequence[Sequence[float]],
        reach_length_km: float,
        source_km: float,
        release_time_h: float,
        mass_kg: float,
        decay_rate_per_day: float,
        downstream_sections_km: Sequence[float],
        velocity_m_s: float | None = None,
        return_timeseries: bool = False,
    ) -> WaterQualityResult:
        """Solve the 1D advection-reaction problem and summarize sections."""

        upstream = _validate_series(upstream_flow_series)
        reach_length_km = _validate_non_negative("reach_length_km", reach_length_km)
        source_km = _validate_non_negative("source_km", source_km)
        release_time_h = _validate_non_negative("release_time_h", release_time_h)
        mass_kg = _validate_non_negative("mass_kg", mass_kg)
        decay_rate_per_day = _validate_non_negative("decay_rate_per_day", decay_rate_per_day)

        if source_km > reach_length_km:
            raise ValueError("source_km must be within the reach")
        if any(section < source_km or section > reach_length_km for section in downstream_sections_km):
            raise ValueError("downstream sections must be within [source_km, reach_length_km]")

        times = upstream[:, 0]
        flows = upstream[:, 1]
        dt_h = float(np.median(np.diff(times)))
        if dt_h <= 0:
            raise ValueError("time step must be positive")

        max_flow = float(np.max(flows))
        velocity_estimate = self.velocity_from_flow(max_flow, velocity_m_s=velocity_m_s)
        dx_km = self.default_dx_km
        dx_m = dx_km * 1000.0
        internal_dt_h = min(dt_h, self.cfl_target * dx_m / velocity_estimate / 3600.0)
        if internal_dt_h <= 0:
            raise ValueError("unable to determine a stable internal time step")
        if internal_dt_h < dt_h and dt_h / internal_dt_h > 1.1:
            warnings.warn(
                "Input time step exceeds the solver's CFL target; the model "
                "will internally substep to maintain stability.",
                RuntimeWarning,
                stacklevel=2,
            )

        n_cells = max(1, int(math.ceil(reach_length_km / dx_km)))
        x_edges_km = np.linspace(0.0, reach_length_km, n_cells + 1)
        x_centers_km = 0.5 * (x_edges_km[:-1] + x_edges_km[1:])
        section_indices = [min(int(np.argmin(np.abs(x_centers_km - km))), n_cells - 1) for km in downstream_sections_km]

        total_duration_h = float(times[-1] - times[0])
        n_steps = int(math.ceil(total_duration_h / internal_dt_h)) + 1
        solver_times = np.linspace(float(times[0]), float(times[-1]), n_steps)
        flow_interp = np.interp(solver_times, times, flows)
        concentration = np.zeros(n_cells, dtype=float)
        saved = np.zeros((n_steps, n_cells), dtype=float)
        decay_per_h = decay_rate_per_day / 24.0

        source_cell = min(int(np.argmin(np.abs(x_centers_km - source_km))), n_cells - 1)
        release_index = int(np.searchsorted(solver_times, release_time_h, side="left"))
        release_spread_steps = max(1, int(round(1.0 / internal_dt_h)))
        mass_remaining_kg = mass_kg
        source_volume_m3 = None

        for step, current_time_h in enumerate(solver_times):
            q = max(float(flow_interp[step]), 1e-9)
            vel = self.velocity_from_flow(q, velocity_m_s=velocity_m_s)
            cfl = vel * 3600.0 * internal_dt_h / dx_m
            if cfl > 1.0:
                local_substeps = int(math.ceil(cfl / self.cfl_target))
                local_dt_h = internal_dt_h / local_substeps
            else:
                local_substeps = 1
                local_dt_h = internal_dt_h

            for _ in range(local_substeps):
                q_local = q
                vel_local = self.velocity_from_flow(q_local, velocity_m_s=velocity_m_s)
                cfl_local = vel_local * 3600.0 * local_dt_h / dx_m
                cell_volume_m3 = max((q_local / max(vel_local, 1e-6)) * dx_m, 1e-6)
                next_concentration = concentration.copy()
                next_concentration[0] = concentration[0] - cfl_local * concentration[0] - decay_per_h * local_dt_h * concentration[0]

                for cell in range(1, n_cells):
                    next_concentration[cell] = (
                        concentration[cell]
                        - cfl_local * (concentration[cell] - concentration[cell - 1])
                        - decay_per_h * local_dt_h * concentration[cell]
                    )
                next_concentration = np.maximum(next_concentration, 0.0)

                if step >= release_index and mass_remaining_kg > 0.0:
                    # Spread the pulse over a few internal steps for numerical stability.
                    if source_volume_m3 is None:
                        source_volume_m3 = cell_volume_m3
                    injected_kg = min(mass_remaining_kg, mass_kg / release_spread_steps)
                    delta_c_kg_m3 = injected_kg / source_volume_m3
                    next_concentration[source_cell] += delta_c_kg_m3
                    mass_remaining_kg -= injected_kg

                concentration = next_concentration

            saved[step, :] = concentration

        sections: list[SectionPrediction] = []
        for km, index in zip(downstream_sections_km, section_indices):
            profile = saved[:, index]
            peak_idx = int(np.argmax(profile))
            peak_mgl = float(profile[peak_idx] * 1000.0)
            arrival_h = self._estimate_arrival_time(
                solver_times=solver_times,
                flow_series=flow_interp,
                release_time_h=release_time_h,
                distance_km=km - source_km,
                velocity_m_s=velocity_m_s,
            )
            sections.append(
                SectionPrediction(
                    km=float(km),
                    arrival_h=arrival_h,
                    peak_mgl=peak_mgl,
                    peak_time_h=float(solver_times[peak_idx]),
                )
            )

        return WaterQualityResult(
            sections=sections,
            time_h=solver_times if return_timeseries else np.array([], dtype=float),
            concentration_mgl=saved * 1000.0 if return_timeseries else np.empty((0, 0), dtype=float),
            flow_m3_s=flow_interp if return_timeseries else np.array([], dtype=float),
            section_indices=section_indices,
        )

    def _estimate_arrival_time(
        self,
        solver_times: np.ndarray,
        flow_series: np.ndarray,
        release_time_h: float,
        distance_km: float,
        velocity_m_s: float | None,
    ) -> float:
        """Estimate the advective arrival time by integrating velocity over time."""

        if distance_km <= 0:
            return float(release_time_h)

        target_m = distance_km * 1000.0
        cumulative_m = 0.0
        start_index = int(np.searchsorted(solver_times, release_time_h, side="left"))
        if start_index >= solver_times.size:
            return float("nan")

        for idx in range(start_index, solver_times.size - 1):
            dt_h = float(solver_times[idx + 1] - solver_times[idx])
            if dt_h <= 0:
                continue
            q_now = float(flow_series[idx])
            q_next = float(flow_series[idx + 1])
            v_now = self.velocity_from_flow(q_now, velocity_m_s=velocity_m_s)
            v_next = self.velocity_from_flow(q_next, velocity_m_s=velocity_m_s)
            v_avg = 0.5 * (v_now + v_next)
            segment_m = v_avg * 3600.0 * dt_h
            if cumulative_m + segment_m >= target_m:
                remaining_m = target_m - cumulative_m
                frac = remaining_m / max(segment_m, 1e-12)
                return float(solver_times[idx] + frac * dt_h)
            cumulative_m += segment_m

        return float("nan")

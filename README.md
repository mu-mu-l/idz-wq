# Water Quality Rapid Forecast Model

This project implements a lightweight river emergency-response model:

* `model/idz_model.py` routes upstream flow to downstream flow with an IDZ-style
  first-order plus dead-time approximation.
* `model/water_quality.py` solves a one-dimensional advection-reaction problem
  with an explicit upwind scheme.
* `model/run_model.py` combines hydrodynamics and water quality into a single
  `run_model(input_dict) -> dict` entry point.
* `api/app.py` exposes the model through FastAPI at `POST /predict`.
* `harness/` contains contract, physics, numerical-stability, and historical
  validation tests.

## Install

```bash
pip install -r requirements.txt
```

## Run Tests

```bash
python -m pytest -q harness
```

or

```bash
python harness/run_harness.py
```

## Start API

```bash
uvicorn api.app:app --reload
```

## Request Example

```json
{
  "upstream_flow_series": [[0.0, 30.0], [1.0, 30.0], [2.0, 30.0]],
  "reach_length_km": 10.0,
  "slope": 0.001,
  "roughness": 0.035,
  "source_km": 0.0,
  "release_time_h": 0.0,
  "mass_kg": 100.0,
  "decay_rate_per_day": 0.0,
  "downstream_sections_km": [5.0, 10.0]
}
```

## Notes

* The model validates negative flows, negative mass, and negative decay rates
  with `ValueError`.
* Large time steps are handled by internal substepping and a warning instead of
  a crash.
* The harness uses a synthetic historical event so it can run without external
  data files.


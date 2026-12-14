"""Model v7: weather inputs for the v5 trees (built on v5, without v6's neighbour / e-bike inputs).

Weather source: Open-Meteo. Its hourly HRRR CONUS data (3 km grid, the model behind Open-Meteo's
`gfs_hrrr` / historical-forecast API for New York) is read straight from Open-Meteo's open-data bucket
(s3://openmeteo, data/ncep_hrrr_conus/<variable>/chunk_<n>.om; each chunk = 145 hours from
n * 145 hours after 1970-01-01 UTC). This is the same data the Open-Meteo API serves; the bucket is used
because the API host is not reachable from the machine the test ran on. Each dock gets the grid cell it
sits in, so a shower over Brooklyn is not applied to the Bronx.

Hourly values follow Open-Meteo's convention: the value stamped hour H is the state at H (temperature,
wind, humidity, cloud) or the total over the hour ending at H (precipitation, snowfall).

No future data: a row that starts at time T uses the latest stamp H <= T (floor of T to the hour) and
earlier stamps only. Nothing about the hour after T, and nothing about the arrival time, goes in.

Inputs (all from the dock's grid cell; the trees learn how they matter, nothing is hard coded):
  temp            air temperature at 2 m (deg C)
  temp_chg3       temperature change over the last 3 hours
  temp_anom       temperature minus the mean of the previous 7 days (warmer / colder than lately)
  precip_1h       precipitation in the last hour (mm)
  precip_3h       precipitation in the last 3 hours (mm)
  precip_24h      precipitation in the last 24 hours (mm): recent rainfall, wet streets
  precip_chg      precip_1h minus the hour before's (rain starting or stopping)
  hours_dry       hours since the last hour with >= 0.1 mm (capped at 72)
  wind            wind speed at 10 m (m/s)
  gusts           wind gusts at 10 m (m/s)
  humidity        relative humidity at 2 m (%)
  cloud           cloud cover (%)
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

BUCKET = "https://openmeteo.s3.amazonaws.com/data/ncep_hrrr_conus"
CHUNK_HOURS = 145
VARIABLES = ["temperature_2m", "precipitation", "wind_u_component_10m", "wind_v_component_10m",
             "wind_gusts_10m", "relative_humidity_2m", "cloud_cover"]
# Grid (Open-Meteo's HRRR definition): Lambert conformal on a sphere, first point 21.138123 N 122.719528 W,
# 3 km spacing, 1059 x 1799 (rows = y, columns = x).
FIRST_POINT = (21.138123, -122.719528)
DX = 3000.0
RAIN_MM = 0.1                 # an hour counts as rainy with at least this much precipitation
DRY_CAP = 72
FEATURES = ["temp", "temp_chg3", "temp_anom", "precip_1h", "precip_3h", "precip_24h", "precip_chg",
            "hours_dry", "wind", "gusts", "humidity", "cloud"]
EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


# ---------------------------------------------------------------- grid
def _transformer(meta_path: Path):
    from pyproj import CRS, Transformer

    crs = CRS.from_wkt(json.loads(Path(meta_path).read_text())["crs_wkt"])
    return Transformer.from_crs("EPSG:4326", crs, always_xy=True)


def grid_cells(lat: np.ndarray, lon: np.ndarray, meta_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(row, column) of the HRRR cell holding each point."""
    t = _transformer(meta_path)
    x0, y0 = t.transform(FIRST_POINT[1], FIRST_POINT[0])
    x, y = t.transform(np.asarray(lon, float), np.asarray(lat, float))
    return np.rint((np.asarray(y) - y0) / DX).astype(int), np.rint((np.asarray(x) - x0) / DX).astype(int)


def chunks_for(start: pd.Timestamp, end: pd.Timestamp) -> list[int]:
    h0 = int((start - EPOCH) // pd.Timedelta(hours=1))
    h1 = int((end - EPOCH) // pd.Timedelta(hours=1))
    return list(range(h0 // CHUNK_HOURS, h1 // CHUNK_HOURS + 1))


# ---------------------------------------------------------------- download + extract
def download(raw: Path, chunks: list[int], variables: list[str] = VARIABLES) -> None:
    """Fetch the chunk files (skips ones already there) and the grid's meta.json."""
    raw.mkdir(parents=True, exist_ok=True)
    jobs = [(f"{BUCKET}/static/meta.json", raw / "meta.json")]
    jobs += [(f"{BUCKET}/{v}/chunk_{c}.om", raw / f"{v}_{c}.om") for v in variables for c in chunks]
    for url, path in jobs:
        if not path.exists() or path.stat().st_size == 0:
            subprocess.run(["curl", "-sfL", "-o", str(path), url], check=True)


def extract(raw: Path, lat: np.ndarray, lon: np.ndarray, start: pd.Timestamp, end: pd.Timestamp,
            variables: list[str] = VARIABLES) -> dict:
    """Hourly series for every distinct grid cell under the docks.

    Returns {"hours": UTC stamps, "cells": (cells, 2) row/column, "cell_of": index per dock,
             variable: (hours, cells) float32}."""
    import omfiles

    r, c = grid_cells(lat, lon, raw / "meta.json")
    cells, cell_of = np.unique(np.stack([r, c], 1), axis=0, return_inverse=True)
    r0, r1, c0, c1 = cells[:, 0].min(), cells[:, 0].max() + 1, cells[:, 1].min(), cells[:, 1].max() + 1
    chunks = chunks_for(start, end)
    out = {"cells": cells, "cell_of": cell_of.ravel()}
    for v in variables:
        parts = []
        for ch in chunks:
            box = omfiles.OmFileReader(str(raw / f"{v}_{ch}.om"))[r0:r1, c0:c1, :]
            parts.append(box[cells[:, 0] - r0, cells[:, 1] - c0, :].T)        # (145, cells)
        out[v] = np.concatenate(parts).astype("float32")
    h0 = chunks[0] * CHUNK_HOURS
    out["hours"] = EPOCH + pd.to_timedelta(np.arange(h0, h0 + len(out[variables[0]])), unit="h")
    keep = (out["hours"] >= start) & (out["hours"] <= end)
    for v in variables:
        out[v] = out[v][keep]
    out["hours"] = out["hours"][keep]
    return out


def save(w: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    hours = pd.DatetimeIndex(w["hours"]).as_unit("ns").asi8
    np.savez_compressed(path, hours=hours, **{k: v for k, v in w.items() if k != "hours"})


def load(path: Path) -> dict:
    z = np.load(path)
    w = {k: z[k] for k in z.files}
    w["hours"] = pd.to_datetime(w["hours"], utc=True)
    return w


# ---------------------------------------------------------------- hourly inputs (causal)
def _lag(a: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(a, np.nan)
    out[k:] = a[:-k]
    return out


def _rolling_sum(a: np.ndarray, k: int) -> np.ndarray:
    """Sum of the last k hours including this one (NaN until k hours are known)."""
    c = np.cumsum(np.nan_to_num(a, nan=0.0), axis=0, dtype="float64")
    out = np.full(a.shape, np.nan)
    out[k - 1:] = c[k - 1:] - np.vstack([np.zeros((1, a.shape[1])), c[:-k]])
    return out


def hourly_features(w: dict) -> dict[str, np.ndarray]:
    """(hours, cells) arrays; the value at stamp H uses stamps <= H only."""
    temp, prec = w["temperature_2m"].astype("float64"), w["precipitation"].astype("float64")
    f = {"temp": temp, "temp_chg3": temp - _lag(temp, 3)}
    week = _rolling_sum(_lag(temp, 1), 7 * 24) / (7 * 24)
    f["temp_anom"] = temp - week
    f["precip_1h"] = prec
    f["precip_3h"] = _rolling_sum(prec, 3)
    f["precip_24h"] = _rolling_sum(prec, 24)
    f["precip_chg"] = prec - _lag(prec, 1)
    dry = np.zeros_like(prec)
    run = np.full(prec.shape[1], float(DRY_CAP))
    for i in range(len(prec)):
        run = np.where(prec[i] >= RAIN_MM, 0.0, np.minimum(run + 1, DRY_CAP))
        dry[i] = run
    f["hours_dry"] = dry
    f["wind"] = np.hypot(w["wind_u_component_10m"], w["wind_v_component_10m"]).astype("float64")
    f["gusts"] = w["wind_gusts_10m"].astype("float64")
    f["humidity"] = w["relative_humidity_2m"].astype("float64")
    f["cloud"] = w["cloud_cover"].astype("float64")
    assert list(f) == FEATURES
    return {k: v.astype("float32") for k, v in f.items()}


# ---------------------------------------------------------------- rows
def row_hours(P: dict, slots: np.ndarray, hours: pd.DatetimeIndex) -> np.ndarray:
    """Index into `hours` of the latest stamp at or before each row's starting moment."""
    start = P["t0"] + pd.to_timedelta(slots.astype("int64") * 5, unit="min")
    stamp = pd.DatetimeIndex(start).floor("h")
    idx = ((stamp - hours[0]) // pd.Timedelta(hours=1)).to_numpy()
    assert idx.min() >= 0 and idx.max() < len(hours), "weather does not cover the rows"
    return idx


def row_features(feats: dict[str, np.ndarray], cell: np.ndarray, hour_idx: np.ndarray) -> dict[str, np.ndarray]:
    return {k: a[hour_idx, cell].astype("float32") for k, a in feats.items()}


def rainy_rows(w: dict, cell: np.ndarray, P: dict, slots: np.ndarray) -> np.ndarray:
    """Scoring group only (never an input): rows whose starting moment falls in an hour with >= 0.1 mm
    of rain at the dock (the hour stamped ceil(T), i.e. the hour the ride starts in)."""
    start = pd.DatetimeIndex(P["t0"] + pd.to_timedelta(slots.astype("int64") * 5, unit="min"))
    stamp = start.floor("h") + pd.Timedelta(hours=1)
    idx = np.clip(((stamp - w["hours"][0]) // pd.Timedelta(hours=1)).to_numpy(), 0, len(w["hours"]) - 1)
    return w["precipitation"][idx, cell] >= RAIN_MM


def describe(w: dict) -> dict:
    p = w["precipitation"]
    local = w["hours"].tz_convert("America/New_York")
    wet_days = pd.Series((p >= RAIN_MM).mean(1) > 0.25, index=local.normalize()).groupby(level=0).sum()
    return {"hours": len(w["hours"]), "cells": int(len(w["cells"])), "first": str(w["hours"][0]),
            "last": str(w["hours"][-1]), "temp_range_c": [float(np.nanmin(w["temperature_2m"])),
                                                         float(np.nanmax(w["temperature_2m"]))],
            "share_cell_hours_rainy": float((p >= RAIN_MM).mean()),
            "days_with_rain_hours": int((wet_days > 0).sum()), "max_precip_1h_mm": float(np.nanmax(p))}

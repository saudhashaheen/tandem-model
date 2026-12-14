"""model/v7_weather.py: weather inputs use only the past, and line up with the right hour and grid cell."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from model import v7_weather as wx


def _weather(hours=200, cells=2, seed=0):
    rng = np.random.default_rng(seed)
    w = {v: rng.random((hours, cells)).astype("float32") for v in wx.VARIABLES}
    w["precipitation"] = np.where(rng.random((hours, cells)) < 0.2, rng.random((hours, cells)) * 3, 0).astype("float32")
    w["hours"] = pd.date_range("2026-11-01", periods=hours, freq="h", tz="UTC")
    return w


def test_inputs_at_an_hour_ignore_every_later_hour():
    w = _weather()
    before = wx.hourly_features(w)
    later = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in w.items()}
    for v in wx.VARIABLES:
        later[v][181:] = 999.0                          # change the future only
    after = wx.hourly_features(later)
    for k in wx.FEATURES:
        np.testing.assert_array_equal(before[k][:181], after[k][:181], err_msg=k)


def test_rain_sums_and_dry_hours():
    w = _weather(hours=30, cells=1)
    w["precipitation"][:] = 0
    w["precipitation"][[10, 11, 20], 0] = [1.0, 2.0, 0.5]
    f = wx.hourly_features(w)
    assert f["precip_3h"][12, 0] == pytest.approx(3.0)
    assert f["precip_3h"][14, 0] == pytest.approx(0.0)
    assert f["precip_24h"][25, 0] == pytest.approx(3.5)
    assert np.isnan(f["precip_24h"][22, 0])            # not 24 hours of history yet
    assert f["hours_dry"][11, 0] == 0 and f["hours_dry"][15, 0] == 4 and f["hours_dry"][20, 0] == 0
    assert f["precip_chg"][11, 0] == pytest.approx(1.0)


def test_row_uses_latest_stamp_at_or_before_its_start():
    hours = pd.date_range("2026-11-01 00:00", periods=10, freq="h", tz="UTC")
    P = {"t0": pd.Timestamp("2026-11-01 02:00", tz="UTC")}
    # slots of 5 minutes from t0: 0 -> 02:00, 11 -> 02:55, 12 -> 03:00
    idx = wx.row_hours(P, np.array([0, 11, 12]), hours)
    assert idx.tolist() == [2, 2, 3]


def test_grid_cell_of_new_york_and_denver():
    meta = Path(__file__).resolve().parents[1] / "model" / "output" / "v7" / "hrrr_meta.json"
    if not meta.exists():
        pytest.skip("grid meta not saved")
    r, c = wx.grid_cells(np.array([40.73, 39.74]), np.array([-73.99, -104.99]), meta)
    assert (r.tolist(), c.tolist()) == ([696, 584], [1553, 686])   # checked against HRRR elevation (10 m, 1602 m)

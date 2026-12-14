"""Model v7 test: do weather inputs improve the v5 trees, and do they beat Alex's v6? (model/v7_weather.py)

    TANDEM_DATA=../tandem-data .venv/bin/python model/run_v7_weather.py --weather   # Open-Meteo HRRR -> cache
    TANDEM_DATA=../tandem-data .venv/bin/python model/run_v7_weather.py --dev       # pick v7's setup (training days only)
    TANDEM_DATA=../tandem-data .venv/bin/python model/run_v7_weather.py             # the full test (resumes)
    TANDEM_DATA=../tandem-data .venv/bin/python model/run_v7_weather.py --final     # v7 trees on every day (the deliverable)
    TANDEM_DATA=../tandem-data .venv/bin/python model/run_v7_weather.py --report    # report from the saved scores

Everything except the new inputs is Alex's v6 test (model/run_v6_inputs.py), reused as is: the same panel
(Oct 14 - Dec 1), rows (v4/v5's 10% sample of 15-minute starting moments, 12 arrival times), the 10
whole-day splits and the weekly forward rounds, the same LightGBM settings, seeds and early-stopping
days, the prediction rounded toward the count now, and the same scores. Three models per split:
  v5   the shipped v5 trees (Alex's "today")
  v6   v5 + Alex's inputs: neighbours, broken docks/bikes, and e-bikes for the bikes model (Alex's "all")
  v7   v5 + weather (v6's inputs left out)
plus "docks now" (the count right now) as the baseline.

Score groups: all rows; rush-hour tight (Mon-Fri 4-7 PM, 3 or fewer now: Alex's); rainy (the ride starts in
an hour with >= 0.1 mm of rain at the dock, a scoring group only, never an input).

The v7 setup (which weather inputs, LightGBM settings) is chosen with --dev on training days only: inside
the first two day splits' training days, 20% of days are held back as dev days; the test days are not
looked at. The full test then runs once with the chosen setup.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import v3, v4_gbt, v6_inputs as v6, v7_weather as wx  # noqa: E402
from model import run_v6_inputs as r6  # noqa: E402
from model.run_v3 import HOLIDAYS  # noqa: E402
from model.v2_data import load_stations  # noqa: E402
from model.v2_situation import N_AREAS  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DATA = r6.DATA
CACHE = REPO / "model" / "cache" / "v7"
RAW = Path(os.environ.get("TANDEM_WEATHER_RAW", CACHE / "hrrr_raw"))
OUT = REPO / "model" / "output" / "v7"
WEATHER = OUT / "weather_hrrr_hourly.npz"          # committed: the extracted Open-Meteo series per grid cell
GROUP_NAMES = ["all", "rush_tight", "rainy"]
METRIC_NAMES = r6.METRIC_NAMES
MODELS = ["v5", "v6", "v7"]

# The v7 setup, fixed by --dev before the full test (model/output/v7/dev.json): "weather_all_reg" had the
# lowest average dev-day error over the 4 (model, split) dev runs (0.8338 vs v5 0.8417, all 0.8345, core 0.8343).
# "v5_reg" (v5's inputs with the same settings) checks that the gain comes from the weather, not the settings.
REG = {"feature_fraction": 0.8, "lambda_l2": 10.0}
V7_FEATURES = list(wx.FEATURES)
V7_PARAMS: dict = dict(REG)
DEV_CONFIGS = {
    "weather_all": (list(wx.FEATURES), {}),
    "weather_core": (["temp", "temp_anom", "precip_1h", "precip_3h", "precip_24h", "hours_dry", "wind", "gusts"], {}),
    "weather_all_reg": (list(wx.FEATURES), dict(REG)),
    "v5_reg": ([], dict(REG)),
}


# Improved v7 ("v7b"), chosen by --dev2 on training days only (model/output/v7/dev2.json): rain and
# temperature inputs only, same settings. Average dev error docks 0.8493 (v7 0.8502, v6 0.8499),
# bikes 0.8709 (v7 0.8716, v6 0.8681). Scored once on the full test, next to the saved v5/v6/v7 scores.
V7B_FEATURES = ["temp", "temp_anom", "precip_1h", "precip_3h", "precip_24h", "precip_chg", "hours_dry"]


def model_features(count: str, model: str) -> list[str]:
    if model == "v5":
        return []
    if model == "v6":
        return v6.variant_features(count, "all")
    if model == "v7b":
        return list(V7B_FEATURES)
    return list(V7_FEATURES)


def model_params(model: str) -> dict:
    return dict(V7_PARAMS) if model in ("v7", "v7b") else {}


# ---------------------------------------------------------------- weather
def weather(P: dict | None = None) -> dict:
    """The Open-Meteo HRRR hourly series for the docks' grid cells (committed copy if there is one)."""
    if WEATHER.exists():
        return wx.load(WEATHER)
    stations = load_stations(DATA)
    st = stations[stations["capacity"] > 0]
    start = pd.Timestamp("2026-10-06", tz="UTC")             # 8 days before the panel: the 7-day mean is known
    end = pd.Timestamp("2026-12-02 12:00", tz="UTC")
    wx.download(RAW, wx.chunks_for(start, end))
    w = wx.extract(RAW, st["lat"].to_numpy(), st["lon"].to_numpy(), start, end)
    w["station_ids"] = st["station_id"].astype(str).to_numpy().astype("U")
    wx.save(w, WEATHER)
    (OUT / "weather_summary.json").write_text(json.dumps(wx.describe(w), indent=1))
    return wx.load(WEATHER)


def add_weather(D: dict) -> dict:
    w = weather()
    cell_of = dict(zip(w["station_ids"].astype(str), w["cell_of"]))
    cell = np.array([cell_of[s] for s in D["P"]["ids"]])[D["R"]["station"]]
    slots = v6.row_slots(D["P"], D["R"])
    feats = wx.hourly_features(w)
    D["X"].update(wx.row_features(feats, cell, wx.row_hours(D["P"], slots, w["hours"])))
    D["rainy"] = wx.rainy_rows(w, cell, D["P"], slots)
    print(f"  weather: rainy share of rows {D['rainy'].mean():.1%}; missing "
          + ", ".join(f"{k} {np.isnan(D['X'][k]).mean():.1%}" for k in wx.FEATURES), flush=True)
    return D


def prepare(count: str) -> dict:
    return add_weather(r6.prepare(count, smoke=False))


# ---------------------------------------------------------------- fitting
def fit(D, H, extra, train_days, seed, max_rounds=v4_gbt.MAX_ROUNDS, params=None, val_days=None):
    """r6.fit (v4_gbt.fit with extra columns) with optional extra LightGBM settings; same early-stopping
    days as v5/v6 for the same seed unless val_days is given."""
    import lightgbm as lgb

    R, X = D["R"], D["X"]
    if val_days is None:
        rng = np.random.default_rng(seed)
        tr = np.flatnonzero(train_days & ~D["holiday_week"])
        val_days = np.zeros_like(train_days)
        val_days[rng.choice(tr, size=max(1, round(v4_gbt.VALID_SHARE * len(tr))), replace=False)] = True
    fit_m = v4_gbt.train_rows(R, train_days & ~val_days)
    val_m = v4_gbt.train_rows(R, val_days)
    target = R["y"] - R["n"]
    p = {**v4_gbt.PARAMS, "seed": seed, "num_threads": os.cpu_count() or 8, **(params or {})}
    ds = lgb.Dataset(r6.matrix(R, H, X, extra, fit_m), target[fit_m], feature_name=v4_gbt.FEATURES + extra,
                     categorical_feature=["day_type"], free_raw_data=True)
    dv = lgb.Dataset(r6.matrix(R, H, X, extra, val_m), target[val_m], reference=ds)
    return lgb.train(p, ds, num_boost_round=max_rounds, valid_sets=[dv],
                     callbacks=[lgb.early_stopping(v4_gbt.EARLY_STOP, verbose=False)])


def predict(model, D, H, extra, m):
    R = D["R"]
    return np.clip(R["n"][m] + model.predict(r6.matrix(R, H, D["X"], extra, m), num_iteration=model.best_iteration),
                   0, R["cap"][m]).astype("float64")


def habits(D, train):
    return v3.habits(D["store"], train, D["P"]["day_type"], D["area"], N_AREAS)


# ---------------------------------------------------------------- dev (training days only)
# Round 2 (after the first full test showed v7's gain sits in rainy hours and it trailed v6 overall):
# candidates that keep the trees from using dry-day weather as a stand-in for the day. Same dev protocol,
# on the training days of the first four day splits; test days still unused.
DEV2_CONFIGS = {
    "weather_all_reg": (list(wx.FEATURES), dict(REG)),
    "rain_temp_reg": (["temp", "temp_anom", "precip_1h", "precip_3h", "precip_24h", "precip_chg", "hours_dry"],
                      dict(REG)),
    "weather_all_strong": (list(wx.FEATURES), {"feature_fraction": 0.7, "lambda_l2": 10.0,
                                               "min_data_in_leaf": 2000}),
}


def dev(counts=("docks", "bikes"), splits=(0, 1), configs=None, path=None) -> dict:
    """Compare v5 and the v7 candidates on dev days held back from the training days of the first two day
    splits. Test days are never used."""
    configs = DEV_CONFIGS if configs is None else configs
    path = OUT / "dev.json" if path is None else path
    res = json.loads(path.read_text()) if path.exists() else {}
    for count in counts:
        D = prepare(count)
        R = D["R"]
        for i in splits:
            s = D["splits"][i]
            rng = np.random.default_rng(1000 + i)
            pool = np.flatnonzero(s["train"] & ~D["holiday_week"])
            dev_days = np.zeros_like(s["train"])
            dev_days[rng.choice(pool, size=round(0.2 * len(pool)), replace=False)] = True
            train = s["train"] & ~dev_days
            H = habits(D, train)
            m = np.flatnonzero(dev_days[R["day"]])
            y, n = R["y"][m].astype("float64"), R["n"][m].astype("float64")
            groups = {"all": np.ones(len(m), bool), "rush_tight": D["rush_tight"][m], "rainy": D["rainy"][m]}
            for name, (extra, params) in {"v5": ([], {}), "v6": (v6.variant_features(count, "all"), {}),
                                       **configs}.items():
                key = f"{count}/{s['name']}/{name}"
                if key in res:
                    continue
                t = time.time()
                model = fit(D, H, extra, train, seed=i, params=params)
                err = np.abs(v3.round_toward_now(predict(model, D, H, extra, m), n) - y)
                res[key] = {g: float(err[gm].mean()) for g, gm in groups.items()}
                res[key]["rounds"] = int(model.best_iteration)
                path.write_text(json.dumps(res, indent=1))
                print(f"  dev {key}: {res[key]} ({time.time() - t:.0f}s)", flush=True)
        del D
    return res


# ---------------------------------------------------------------- the test
def run_split(D: dict, i: int, models: list[str] = MODELS, baseline: bool = True):
    R, s = D["R"], D["splits"][i]
    H = habits(D, s["train"])
    test = np.flatnonzero(s["test"][R["day"]])
    y, n = R["y"][test].astype("float64"), R["n"][test].astype("float64")
    names = list(models) + (["docks_now"] if baseline else [])
    acc = np.zeros((len(names), D["n_days"], len(GROUP_NAMES), len(METRIC_NAMES)))
    day = R["day"][test].astype("int64")
    groups = [np.ones(len(test), bool), D["rush_tight"][test], D["rainy"][test]]
    info = {}
    for vi, name in enumerate(names):
        t = time.time()
        if name == "docks_now":
            pred = n
        else:
            extra = model_features(D["count"], name)
            model = fit(D, H, extra, s["train"], seed=i, params=model_params(name))
            pred = predict(model, D, H, extra, test)
            info[name] = {"rounds": int(model.best_iteration), "seconds": round(time.time() - t),
                          "importance_gain": dict(zip(v4_gbt.FEATURES + extra,
                                                      model.feature_importance("gain").round(1).tolist()))}
        S = r6.sums(y, pred, n)
        for gi, g in enumerate(groups):
            for k in range(len(METRIC_NAMES)):
                acc[vi, :, gi, k] = np.bincount(day[g], S[k][g], minlength=D["n_days"])
    return names, acc, info


def main(models: list[str] = MODELS, tag: str = ""):
    """Scores per split go to model/output/v7/scores/<count>_<split><tag>.npz (saved after every split)."""
    (OUT / "scores").mkdir(parents=True, exist_ok=True)
    fits_path = OUT / "fits.json"
    fits = json.loads(fits_path.read_text()) if fits_path.exists() else {}
    start = time.time()
    for count in ("docks", "bikes"):
        D = None
        for i in range(14):
            path = OUT / "scores" / f"{count}_{i:02d}{tag}.npz"
            if path.exists():
                continue
            if D is None:
                D = prepare(count)
            if i >= len(D["splits"]):
                continue
            t = time.time()
            names, acc, info = run_split(D, i, models, baseline=not tag)
            np.savez_compressed(path, names=np.array(names), acc=acc, kind=np.array(D["splits"][i]["kind"]),
                                split=np.array(D["splits"][i]["name"]))
            fits.setdefault(f"{count}/{D['splits'][i]['name']}", {}).update(info)
            fits_path.write_text(json.dumps(fits, indent=1))
            print(f"  {count} {D['splits'][i]['name']}: {time.time() - t:.0f}s "
                  f"({', '.join(f'{k} {v['rounds']} trees' for k, v in info.items())}); "
                  f"{(time.time() - start) / 60:.0f} min so far", flush=True)
            from model import v7_report
            v7_report.write()
        del D


# ---------------------------------------------------------------- final trees
FINAL = "v7b"      # the shipped v7 = the setup chosen on dev days (decided before its test scores were seen)


def final():
    """v7 (FINAL setup) on every day (holidays included, as v5's shipped trees), the median number of trees of the 10 day
    splits, no early-stopping days: model/output/v7/trees_<count>.txt."""
    import lightgbm as lgb

    fits = json.loads((OUT / "fits.json").read_text())
    for count in ("docks", "bikes"):
        D = prepare(count)
        R = D["R"]
        rounds = int(np.median([f[FINAL]["rounds"] for k, f in fits.items()
                                if k.startswith(f"{count}/split")]))
        train = np.ones(D["n_days"], bool)
        H = habits(D, train)
        extra = model_features(count, FINAL)
        m = v4_gbt.train_rows(R, train)
        ds = lgb.Dataset(r6.matrix(R, H, D["X"], extra, m), (R["y"] - R["n"])[m],
                         feature_name=v4_gbt.FEATURES + extra, categorical_feature=["day_type"])
        p = {**v4_gbt.PARAMS, "seed": 0, "num_threads": os.cpu_count() or 8, **model_params(FINAL)}
        model = lgb.train(p, ds, num_boost_round=rounds)
        model.save_model(str(OUT / f"trees_{count}.txt"))
        np.save(OUT / f"habit_{count}.npy", H.astype("float32"))
        meta = {"count": count, "setup": FINAL, "rounds": rounds, "features": v4_gbt.FEATURES + extra, "params": p,
                "habit_file": f"habit_{count}.npy", "stations": [str(x) for x in D["P"]["ids"]],
                "weather": "Open-Meteo HRRR (ncep_hrrr_conus), dock's 3 km cell, latest hour stamp <= start"}
        (OUT / f"meta_{count}.json").write_text(json.dumps(meta, indent=1))
        print(f"  final {count}: {rounds} trees", flush=True)
        del D


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--weather" in args:
        print(json.dumps(wx.describe(weather()), indent=1))
    elif "--dev2" in args:
        dev(splits=(0, 1, 2, 3), configs=DEV2_CONFIGS, path=OUT / "dev2.json")
    elif "--dev" in args:
        dev()
    elif "--final" in args:
        final()
    elif "--v7b" in args:
        main(models=["v7b"], tag="_v7b")
    elif "--report" in args:
        from model import v7_report
        print(v7_report.write())
    else:
        main()

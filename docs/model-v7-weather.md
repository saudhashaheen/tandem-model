# Model v7: weather inputs (Open-Meteo) vs v5 and Alex's v6

> **Team summary.** Hey guys, I finished V7, which adds weather to the model. It beats V5, but Alex's V6
> still wins overall. Weather clearly matters: on rainy hours V7 is about 9% more accurate than V6. The
> problem is we only have data from mid-Oct to Dec 1, with about 8 rainy days, so there isn't enough rain
> for it to move the overall score. Also, it only uses the weather up to the moment a ride starts (current
> and recent conditions), not forecasts for the ride itself, and we haven't tried V6 plus weather yet, which
> is probably the next thing to test. It's all on the v7-weather branch.

**Verdict: v7 does not beat Alex's v6 overall.** Weather makes the v5 trees better (about 0.5% lower
error, 8 of 10 splits), and much better when it rains (about 9% lower error than v6 on rainy rows), but
v6's neighbour / e-bike inputs help more on ordinary dry hours, which are 96% of the rows. Overall v7 is
0.4% (docks) and 0.7% (bikes) worse than v6 and wins 0 of 10 day splits against it.

## Results (measured, docks and bikes models)

V5 and V6 were refitted side by side with v7 on the same rows, splits and seeds; they reproduce Alex's
saved numbers exactly (docks 0.8302 / 0.8228, bikes 0.8477 / 0.8385, and the same tree counts per split).
"V7" is the shipped setup (rain and temperature inputs, chosen on training days only, see below).

| Metric | V5 | V6 (Alex) | V7 (ours) | V7 vs V6 |
|---|---|---|---|---|
| Dock MAE | 0.8302 | 0.8228 | 0.8262 | +0.0034 (+0.41%, worse) |
| Bike MAE | 0.8477 | 0.8385 | 0.8441 | +0.0056 (+0.67%, worse) |
| Weekly dock MAE | 0.7754 | 0.7684 | 0.7671 | -0.0013 (-0.17%, better) |
| Weekly bike MAE | 0.7916 | 0.7835 | 0.7837 | +0.0002 (+0.03%, tie) |
| Rainy-weather dock MAE | 0.4876 | 0.4725 | 0.4297 | -0.0428 (-9.05%, better) |
| Rainy-weather bike MAE | 0.5034 | 0.4932 | 0.4502 | -0.0430 (-8.73%, better) |
| Rush-hour tight-dock MAE | 0.8189 | 0.8102 | 0.8036 | -0.0067 (-0.82%, better) |
| Rush-hour tight bike MAE | 0.8227 | 0.8194 | 0.8179 | -0.0015 (-0.18%, better) |

- Day splits where V7 beats V6: **0 of 10** (docks), **0 of 10** (bikes). The first v7 setup (all 12 weather
  inputs) won 3 of 10 and 1 of 10. Weekly rounds won against V6: 2 of 4 for both models.
- V7 vs V5: -0.0040 docks (95% range -0.0084 to -0.0003), -0.0036 bikes; better in 8 of 10 splits each.
- V7 vs V6, 95% range (whole test days resampled): docks -0.0001 to +0.0064, bikes +0.0019 to +0.0087.
- Most influential weather inputs (share of the trees' gain, shipped V7): temperature 3.3%, temperature vs
  the last 7 days 2.0%, hours since rain 0.9%, rain in the last 24 hours 0.8%. Weather is 7% of the gain in
  total; habit (52%), minutes ahead (12%) and the count now (11%) still dominate. In the 12-input version,
  gusts (1.8%) and wind (1.2%) were next after temperature.

Full tables (every split and week, both v7 setups): `model/output/v7/v7_report.md`.

## What was built

- `model/v7_weather.py`: weather from Open-Meteo, per dock, without future data.
- `model/run_v7_weather.py`: the test. It imports Alex's `model/run_v6_inputs.py` and uses it unchanged
  for the panel (Oct 14 - Dec 1), rows (13,200,063: v5's 10% sample of 15-minute moments, 12 arrival times),
  the 10 whole-day splits, the 4 weekly rounds, LightGBM settings, seeds, early-stopping days, rounding toward
  the count now, MAE and the rush-hour tight group (Mon-Fri 4-7 PM, 3 or fewer now).
- `model/v7_report.py`: the scores, computed the same way as Alex's report.
- `model/output/v7/trees_docks.txt`, `trees_bikes.txt` (+ `meta_*.json`, `habit_*.npy`): the trained V7
  models, fitted on every day.
- `model/output/v7/weather_hrrr_hourly.npz`: the extracted weather series, so the test reruns without
  downloading anything.
- `tests/test_v7_weather.py`: future hours cannot change an input; rows use the latest hour at or before
  their start; rain sums and the grid cell lookup.

### Weather data

Open-Meteo's hourly HRRR (NOAA's 3 km model, which Open-Meteo serves for New York), read from Open-Meteo's
own open-data bucket (`openmeteo.s3.amazonaws.com/data/ncep_hrrr_conus`) because the Open-Meteo API host is
blocked on the machine this ran on. Each dock gets its own 3 km cell (52 cells cover all 2,490 docks). The
grid lookup was checked against the model's elevation (New York 10 m, Denver 1,602 m).

Inputs (the trees decide how they matter; nothing is hard coded): temperature, its change over 3 hours, its
difference from the previous 7 days' mean, rain in the last 1 / 3 / 24 hours, rain starting or stopping,
hours since it last rained, wind, gusts, humidity, cloud cover.

No future data: a ride starting at time T uses the latest hourly stamp at or before T (Open-Meteo stamps
rain as the total of the hour ending there), and earlier hours only. Nothing about the arrival time is used.
"Rainy" is only a scoring group (the ride starts in an hour with at least 0.1 mm of rain at the dock).

### How the V7 setup was chosen (no tuning on test days)

1. Round 1, before any test: inside the training days of day splits 1-2, 20% of days were held back as dev
   days. All 12 inputs with light regularisation (`feature_fraction` 0.8, `lambda_l2` 10) did best (dev
   error 0.8338 vs v5 0.8417). The same settings without weather gave 0.8414, so the gain was the weather.
2. Full test with that setup: better than v5, not better than v6.
3. Round 2 (allowed by the brief because v7 trailed v6), again on dev days only, splits 1-4: rain and
   temperature inputs only (7 inputs) did best for both models (docks 0.8493 vs 0.8502, bikes 0.8709 vs
   0.8716). It was fixed as the shipped V7 before its test scores were seen, then scored once. On the test it
   was no better than round 1's setup (within 0.001), so the improvement on dev days was noise.

No further tuning was done against the test days.

## Limitations

- **Little weather to learn from.** Oct 14 - Dec 1 had measurable rain on about 8 days (5 with more than 10 mm) and 3.4% of the rows; no snow,
  temperatures -1 to 27 C. The rain gain is large but rests on a handful of events (one of them
  Thanksgiving). A winter or summer of data would test this properly.
- **Weather is nearly the same across the city at a given hour**, so the trees can partly use it to tell days
  apart. That is a likely reason the dev-day gains (about 0.008) shrank on the test days (about 0.004).
- **Analysis, not forecast.** The inputs are HRRR's hourly analysis. Live, the app would read Open-Meteo's
  current conditions, which are close but not identical, and arrive with up to an hour's lag.
- **Station list pinned.** To reproduce Alex's rows exactly, the stations files are taken from tandem-data as
  of 2026-12-10 06:40 UTC (commit `aa0e92e`), the snapshot his run used; the newest files change the dock set.
- **V6 + weather was not tested**, as asked. The gains sit in different places (v6: dry, busy hours; v7:
  rain, rush-hour tight docks), so a combined model is the obvious next test.

## Rerun

    # tandem-data (stations files as of commit aa0e92e) next to this repo, or TANDEM_DATA=...
    .venv/bin/python model/run_v7_weather.py            # v5, v6, v7 on every split (about 1 hour on 4 cores; resumes)
    .venv/bin/python model/run_v7_weather.py --v7b      # the shipped v7 setup on every split (about 20 minutes)
    .venv/bin/python model/run_v7_weather.py --final    # V7 trees on every day
    .venv/bin/python model/run_v7_weather.py --report

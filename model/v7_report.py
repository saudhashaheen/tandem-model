"""Report for the v7 test (model/run_v7_weather.py): v5 vs v6 (Alex) vs v7 (weather), same rows and splits.

Scores are computed exactly as Alex's v6 report (model/run_v6_inputs.summarize): the prediction as shipped
(rounded toward the count now), errors pooled over every test row of the 10 day splits (all test days), and
the weekly score pooled over the weekly forward rounds. The 95% range resamples whole test days.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from model import run_v6_inputs as r6

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "model" / "output" / "v7"
GROUPS = ["all", "rush_tight", "rainy"]
M = r6.METRIC_NAMES
RI, AI = M.index("rows"), M.index("abs")
WEATHER = ["temp", "temp_chg3", "temp_anom", "precip_1h", "precip_3h", "precip_24h", "precip_chg",
           "hours_dry", "wind", "gusts", "humidity", "cloud"]


def load(count: str):
    day, week = [], []
    names = None
    for f in sorted((OUT / "scores").glob(f"{count}_??.npz")):
        z = np.load(f)
        names = [str(x) for x in z["names"]]
        acc = z["acc"]
        extra = f.with_name(f.stem + "_v7b.npz")          # the improved v7, scored later on the same rows
        if extra.exists():
            e = np.load(extra)
            names = names + [str(x) for x in e["names"]]
            acc = np.concatenate([acc, e["acc"]], axis=0)
        (day if str(z["kind"]) == "days" else week).append((str(z["split"]), acc))
    if day and len({a.shape[0] for _, a in day + week}) > 1:      # v7b not finished: leave it out
        k = min(a.shape[0] for _, a in day + week)
        names, day, week = names[:k], [(n, a[:k]) for n, a in day], [(n, a[:k]) for n, a in week]
    return names, day, week


def err(a, vi, gi=0):
    return float(a[..., vi, :, gi, AI].sum() / a[..., vi, :, gi, RI].sum())


def summarize(count: str) -> dict:
    names, day, week = load(count)
    if not day:
        return {}
    A = np.stack([a for _, a in day])                      # (splits, models, days, groups, metrics)
    out = {"count": count, "day_splits": len(day), "weekly_rounds": len(week), "models": {}}
    for vi, name in enumerate(names):
        v = {g: err(A, vi, gi) for gi, g in enumerate(GROUPS)}
        v["rows"] = {g: int(A[:, vi, :, gi, RI].sum()) for gi, g in enumerate(GROUPS)}
        v["within_2"] = float(A[:, vi, :, 0, M.index("within_2")].sum() / A[:, vi, :, 0, RI].sum())
        v["false_yes"] = float(A[:, vi, :, 0, M.index("false_yes")].sum() / A[:, vi, :, 0, RI].sum())
        v["per_split"] = [float(A[s, vi, :, 0, AI].sum() / A[s, vi, :, 0, RI].sum()) for s in range(len(day))]
        if week:
            W = np.stack([a for _, a in week])
            v["weekly"] = err(W, vi)
            v["weekly_rainy"] = err(W, vi, 2)
            v["weekly_rush_tight"] = err(W, vi, 1)
            v["per_week"] = {n: float(a[vi, :, 0, AI].sum() / a[vi, :, 0, RI].sum()) for n, a in week}
        out["models"][name] = v
    comp = {}
    for a_name, b_name in (("v7b", "v6"), ("v7b", "v5"), ("v7b", "v7"), ("v7", "v6"), ("v7", "v5"), ("v6", "v5")):
        if a_name not in names or b_name not in names:
            continue
        a, b = names.index(a_name), names.index(b_name)
        va, vb = out["models"][a_name], out["models"][b_name]
        diff = (A[:, a, :, 0, AI] - A[:, b, :, 0, AI]).sum(0)
        rows = A[:, b, :, 0, RI].sum(0)
        keep = rows > 0
        lo, hi = r6.bootstrap(diff[keep], rows[keep])
        c = {"change": va["all"] - vb["all"], "pct": 100 * (va["all"] - vb["all"]) / vb["all"],
             "range_95": [lo, hi],
             "splits_won": int(sum(x < y for x, y in zip(va["per_split"], vb["per_split"]))), "of": len(day),
             "rush_tight_change": va["rush_tight"] - vb["rush_tight"],
             "rainy_change": va["rainy"] - vb["rainy"]}
        if week:
            c["weekly_change"] = va["weekly"] - vb["weekly"]
            c["weeks_won"] = int(sum(va["per_week"][k] < vb["per_week"][k] for k in va["per_week"]))
        comp[f"{a_name}_vs_{b_name}"] = c
    out["compare"] = comp
    fits = json.loads((OUT / "fits.json").read_text()) if (OUT / "fits.json").exists() else {}
    for model in ("v7", "v7b"):
        shares = {}
        for key, f in fits.items():
            if key.startswith(count + "/") and model in f:
                g = f[model]["importance_gain"]
                tot = sum(g.values()) or 1.0
                for k, val in g.items():
                    shares.setdefault(k, []).append(val / tot)
        if shares:
            out[f"{model}_gain_share"] = dict(sorted(((k, float(np.mean(v))) for k, v in shares.items()),
                                                     key=lambda kv: -kv[1]))
    return out


def md(summaries: list[dict]) -> str:
    L = ["# Model v7 test: weather inputs vs v5 and Alex's v6", "",
         "Made by `model/run_v7_weather.py` (scores by `model/v7_report.py`). Same panel (Oct 14 - Dec 1), rows, "
         "10 whole-day splits, weekly forward rounds, LightGBM settings, seeds, early-stopping days, rounding "
         "toward the count now and MAE as Alex's v6 test. v5, v6 and v7 are fitted side by side on every split; v7b (the "
         "improved v7, chosen on training days only) was scored afterwards on the same rows. Rainy = the ride "
         "starts in an hour with >= 0.1 mm of rain at the dock (Open-Meteo HRRR). Lower is better.", ""]
    for s in summaries:
        if not s:
            continue
        mo = s["models"]
        what = "free docks at the drop-off" if s["count"] == "docks" else "bikes at the pick-up"
        L += [f"## {s['count'].title()} model ({what})", "",
              f"Day splits: {s['day_splits']} of 10; weekly rounds: {s['weekly_rounds']}.", "",
              "| Model | MAE (day splits) | Weekly MAE | Rainy MAE | Rush-hour tight MAE | Within 2 | Said yes, wasn't there |",
              "|---|---|---|---|---|---|---|"]
        for name in ("v5", "v6", "v7", "v7b", "docks_now"):
            if name not in mo:
                continue
            v = mo[name]
            L.append(f"| {name} | {v['all']:.4f} | {v.get('weekly', float('nan')):.4f} | {v['rainy']:.4f} | "
                     f"{v['rush_tight']:.4f} | {v['within_2']:.1%} | {v['false_yes']:.2%} |")
        L += ["", f"Rows scored (day splits): all {mo['v5']['rows']['all']:,}, rainy {mo['v5']['rows']['rainy']:,}, "
              f"rush-hour tight {mo['v5']['rows']['rush_tight']:,}.", "",
              "| Comparison | MAE change | % | 95% range (days resampled) | Splits won | Weekly change | Weeks won | "
              "Rainy change | Rush-hour tight change |", "|---|---|---|---|---|---|---|---|---|"]
        for k, c in s["compare"].items():
            L.append(f"| {k.replace('_', ' ')} | {c['change']:+.4f} | {c['pct']:+.2f}% | "
                     f"{c['range_95'][0]:+.4f} to {c['range_95'][1]:+.4f} | {c['splits_won']} of {c['of']} | "
                     f"{c.get('weekly_change', float('nan')):+.4f} | {c.get('weeks_won', '')} | "
                     f"{c['rainy_change']:+.4f} | {c['rush_tight_change']:+.4f} |")
        shown = [m for m in ("v5", "v6", "v7", "v7b") if m in mo]
        L += ["", "| Split | " + " | ".join(shown) + " |", "|---" * (len(shown) + 1) + "|"]
        L += [f"| {i + 1} | " + " | ".join(f"{mo[m]['per_split'][i]:.4f}" for m in shown) + " |"
              for i in range(len(mo["v5"]["per_split"]))]
        if "per_week" in mo["v5"]:
            L += [f"| {k} (weekly) | " + " | ".join(f"{mo[m]['per_week'][k]:.4f}" for m in shown) + " |"
                  for k in mo["v5"]["per_week"]]
        L.append("")
        for model in ("v7", "v7b"):
            sh = s.get(f"{model}_gain_share")
            if not sh:
                continue
            wsh = {k: v for k, v in sh.items() if k in WEATHER}
            L += [f"{model} share of the trees' gain: " + ", ".join(f"{k} {v:.1%}" for k, v in sh.items()), "",
                  f"{model} weather inputs together: {sum(wsh.values()):.1%} of the gain; top: "
                  + ", ".join(f"{k} {v:.1%}" for k, v in list(wsh.items())[:5]), ""]
    return "\n".join(L)


def write() -> str:
    summaries = [summarize(c) for c in ("docks", "bikes")]
    text = md(summaries)
    (OUT / "v7_report.md").write_text(text, encoding="utf-8")
    (OUT / "v7_summary.json").write_text(json.dumps(summaries, indent=1))
    return text

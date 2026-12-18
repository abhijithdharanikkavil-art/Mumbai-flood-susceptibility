r"""Step 29: ALL the scores of the frozen rain model in one place - F1, precision, recall, ROC-AUC and more.

WHAT YOU GET (test years 2021-2025, 610 days; never used in training), for three things side by side:
    persistence   copy yesterday's rain (the simple baseline to beat)
    FNO raw       the model output as it comes out
    FNO mapped    the model output after quantile mapping (curve learned on 2019-2020)
for two regions:  Mumbai (the 4 IMD cells over the city)   and   all land cells of the 16 x 16 box.

TABLE 1  - how big is the error, in mm per day:  RMSE, MAE, bias, correlation, NSE, KGE
TABLE 2  - "will it rain at least X mm today?" treated as a yes / no question (X = 10, 35, 64.5, 115.6 mm per day):
    precision  of all days the model said "yes", how many really had that rain
    recall     (= POD) of all days that really had that rain, how many the model found
    F1         the balance of precision and recall:  F1 = 2 x precision x recall / (precision + recall)
    CSI, FAR, bias, HSS, ROC-AUC, PR-AUC  (explained under the tables)
These are the same scores that XGBoost will be judged with later (F1, ROC-AUC), so you meet them here first on rain.

Reads  : data/rain/fno_rain_predictions_<tag>.nc, outputs/models/fno_rain_qm_<tag>.npz      (only reads)
Writes : outputs/tables/fno_rain_metrics_detail_<tag>.csv        (NEW name; nothing earlier is touched)

Run with no options (VS Code Run button works too): the frozen wind + humidity model (era7_windq_2001).
Option:  --tag r2b_resid     another model (model E)
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data" / "rain"
MODELS = ROOT / "outputs" / "models"
TAB = ROOT / "outputs" / "tables"

DEFAULT_TAG = "era7_windq_2001"
MUMBAI_CELLS = [(19.0, 72.75), (19.0, 73.0), (19.25, 72.75), (19.25, 73.0)]      # same list as script 15
THRESHOLDS = [10.0, 35.0, 64.5, 115.6]                                           # mm per day (64.5 = IMD "heavy", 115.6 = "very heavy")


def apply_qm(x, pq, oq):
    """Quantile mapping, same rule as script 17."""
    y = np.interp(x, pq, oq)
    hi = x > pq[-1]
    y[hi] = oq[-1] + (x[hi] - pq[-1])
    return y


def continuous(o, p):
    o, p = o.astype("float64"), p.astype("float64")
    err = p - o
    r = float(np.corrcoef(o, p)[0, 1]) if o.std() > 0 and p.std() > 0 else float("nan")
    alpha = p.std() / o.std() if o.std() > 0 else float("nan")
    beta = p.mean() / o.mean() if o.mean() != 0 else float("nan")
    return {"RMSE_mm": float(np.sqrt(np.mean(err ** 2))), "MAE_mm": float(np.mean(np.abs(err))), "bias_mm": float(err.mean()), "corr": r,
            "NSE": float(1 - np.sum(err ** 2) / np.sum((o - o.mean()) ** 2)),
            "KGE": float(1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2))}


def events(o, p, th):
    """The yes / no question 'rain >= th mm today?' for the observation o and the prediction p (same rule as scripts 15 and 17: >=)."""
    ev, pr = o >= th, p >= th
    a = int((ev & pr).sum())            # hit
    b = int((~ev & pr).sum())           # false alarm
    c = int((ev & ~pr).sum())           # miss
    d = int((~ev & ~pr).sum())          # correct "no"
    n = a + b + c + d

    def div(x, y):
        return x / y if y else float("nan")

    den_hss = (a + c) * (c + d) + (a + b) * (b + d)
    out = {"days": n, "events": a + c, "hits": a, "misses": c, "false_alarms": b,
           "precision": div(a, a + b), "recall_POD": div(a, a + c), "F1": div(2 * a, 2 * a + b + c), "CSI": div(a, a + b + c),
           "FAR": div(b, a + b), "freq_bias": div(a + b, a + c), "HSS": div(2.0 * (a * d - b * c), den_hss),
           "ROC_AUC": float("nan"), "PR_AUC": float("nan")}
    if ev.any() and (~ev).any():
        out["ROC_AUC"] = float(roc_auc_score(ev, p))              # the predicted rain itself is the score: no threshold needed
        out["PR_AUC"] = float(average_precision_score(ev, p))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=DEFAULT_TAG)
    args = ap.parse_args()
    tag = args.tag

    p = DATA / f"fno_rain_predictions_{tag}.nc"
    if not p.exists():
        raise SystemExit(f"{p.name} not found in data/rain - nothing to score. Check the tag name (default {DEFAULT_TAG}).")
    ds = xr.open_dataset(p)
    obs, fno, pers = ds["obs_mm"].values, ds["fno_mm"].values, ds["persistence_mm"].values
    split = ds["split"].values
    lat, lon = ds["lat"].values, ds["lon"].values
    ds.close()
    te = split == 2
    if te.sum() == 0:
        raise SystemExit("This prediction file has no test days (split 2) - nothing to score.")

    mi = [int(np.abs(lat - la).argmin()) for la, lo in MUMBAI_CELLS]
    mj = [int(np.abs(lon - lo).argmin()) for la, lo in MUMBAI_CELLS]
    mum = np.zeros(obs.shape[1:], bool)
    mum[mi, mj] = True
    o_te = obs[te]
    valid = np.isfinite(o_te)
    regions = {"Mumbai (4 cells)": valid & mum[None], "All land cells": valid}

    qm = MODELS / f"fno_rain_qm_{tag}.npz"
    curve = None
    if qm.exists():
        z = np.load(qm)
        curve = (z["pred_quantiles"], z["obs_quantiles"])
    else:
        print(f"Note: {qm.name} not found, so the 'FNO mapped' rows are left out.")

    rows_c, rows_e = [], []
    for rname, rm in regions.items():
        o = o_te[rm]
        versions = {"persistence": pers[te][rm], "FNO raw": fno[te][rm]}
        if curve is not None:
            versions["FNO mapped"] = apply_qm(fno[te][rm], *curve)
        for vname, arr in versions.items():
            rows_c.append({"region": rname, "version": vname, **continuous(o, arr)})
            for th in THRESHOLDS:
                rows_e.append({"region": rname, "version": vname, "threshold_mm": th, **events(o, arr, th)})
    cont, ev = pd.DataFrame(rows_c), pd.DataFrame(rows_e)

    print(f"Frozen rain model: {tag}   test years 2021-2025 ({int(te.sum())} days)\n")
    for rname in regions:
        print(f"===== {rname} =====\n")
        print("TABLE 1  size of the error (mm per day)")
        print(cont[cont.region == rname].drop(columns="region").round(3).to_string(index=False))
        print("\nTABLE 2  'will it rain at least X mm today?'  (yes / no scores)")
        t = ev[ev.region == rname].drop(columns="region")
        cols = ["threshold_mm", "version", "events", "hits", "misses", "false_alarms", "precision", "recall_POD", "F1", "CSI", "FAR",
                "freq_bias", "HSS", "ROC_AUC", "PR_AUC"]
        print(t[cols].round(3).to_string(index=False))
        print()

    TAB.mkdir(parents=True, exist_ok=True)
    out = TAB / f"fno_rain_metrics_detail_{tag}.csv"
    both = pd.concat([cont.assign(kind="error", threshold_mm=np.nan), ev.assign(kind="yes_no")], ignore_index=True)
    both.to_csv(out, index=False)

    print("HOW TO READ")
    print("  NSE   1 = perfect, 0 = no better than always guessing the average rain, below 0 = worse than that.")
    print("  KGE   1 = perfect; it mixes correlation, spread and bias (a favourite score in hydrology).")
    print("  precision / recall / F1   1 = perfect. Few events (heavy rain) make every score jump around, so look at 'events' too.")
    print("  CSI   hits / (hits + misses + false alarms).    FAR   false alarms / all 'yes' days (smaller is better).")
    print("  freq_bias   number of 'yes' days / number of real events:  1 = right amount, above 1 = too many alarms, below 1 = too few.")
    print("  HSS   skill compared with guessing by chance: 1 = perfect, 0 = no skill.")
    print("  ROC_AUC   chance that a real-event day gets a higher predicted rain than a no-event day (0.5 = coin flip, 1 = perfect).")
    print("  PR_AUC    like ROC_AUC but focused on the rare events (a coin flip scores about the event share).")
    print(f"\nSaved: outputs/tables/{out.name}")


if __name__ == "__main__":
    main()

"""Step 17 (fix 6): calibrate the FNO rain by QUANTILE MAPPING. No new training: it works on the saved predictions.

Run from the project folder (or press the Run button in VS Code - no extra words needed):
    .\.venv\Scripts\python.exe scripts\17_calibrate_fno_rain.py          (takes well under a minute)

Idea: the FNO rain has the right ORDER of wet and dry days but the wrong SIZES (for example light days predicted as 2-3 mm
instead of 0, and, for the strong-weight runs, a wet bias). Quantile mapping looks at the VALIDATION years (2019-2020, which
the model did not train on) and learns a curve that turns "the predicted value that is exceeded on x % of the days" into "the
observed value exceeded on x % of the days". The curve is then applied to the TEST years (2021-2025) and the same scores as
before are computed. The test years are never used to build the curve.

Reads  : data/rain/fno_rain_predictions_<tag>.nc     (made by scripts 15/16; split 1 = validation, split 2 = test)
Writes : outputs/models/fno_rain_qm_<tag>.npz         the mapping curve of each run (small file)
         outputs/tables/fno_rain_calibration_comparison.csv
         outputs/figures/fno_rain_calibration_qq.png  Q-Q plots on the test years, before and after
Nothing from earlier runs is changed.

Options:  --runs tag1 tag2 ...   (default: r2a_base r2b_resid r2c_strongw r2d_both = versions D, E, F, G)
"""
from __future__ import annotations

import argparse
import importlib.util
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data" / "rain"
MODELS = ROOT / "outputs" / "models"
TAB = ROOT / "outputs" / "tables"
FIG = ROOT / "outputs" / "figures"

DEFAULT = [("r2a_base", "D: 1981 + 3 models"), ("r2b_resid", "E: D + change from yesterday"),
           ("r2c_strongw", "F: D + strong weights"), ("r2d_both", "G: D + both")]
QL = np.r_[np.linspace(0.0, 0.95, 96), np.linspace(0.951, 0.999, 49), 0.9995, 1.0]       # quantile levels of the curve


def load_engine():
    spec = importlib.util.spec_from_file_location("fno_engine", HERE / "15_train_fno_rain.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fit_qm(pred_val, obs_val):
    pq = np.maximum.accumulate(np.quantile(pred_val, QL))
    pq = pq + np.arange(len(pq)) * 1e-9                                      # strictly increasing for interpolation
    oq = np.quantile(obs_val, QL)
    return pq, oq


def apply_qm(x, pq, oq):
    y = np.interp(x, pq, oq)
    hi = x > pq[-1]
    y[hi] = oq[-1] + (x[hi] - pq[-1])                                       # above the validation range: shift, do not cut
    return y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None)
    args = ap.parse_args()
    eng = load_engine()
    runs = [(t, dict(DEFAULT).get(t, t)) for t in args.runs] if args.runs else DEFAULT

    rows, qq = [], {}
    pers_rows = {}
    for tag, label in runs:
        p = DATA / f"fno_rain_predictions_{tag}.nc"
        if not p.exists():
            print(f"{label}: {p.name} not found - skipped")
            continue
        ds = xr.open_dataset(p)
        obs, fno, pers = ds["obs_mm"].values, ds["fno_mm"].values, ds["persistence_mm"].values
        split = ds["split"].values
        lat, lon = ds["lat"].values, ds["lon"].values
        ds.close()
        land = np.isfinite(obs[0])
        v, te = split == 1, split == 2
        if v.sum() == 0 or te.sum() == 0:
            print(f"{label}: needs validation and test days - skipped")
            continue
        pq, oq = fit_qm(fno[v][:, land].ravel(), obs[v][:, land].ravel())
        np.savez(MODELS / f"fno_rain_qm_{tag}.npz", pred_quantiles=pq, obs_quantiles=oq, levels=QL)
        qm = np.full_like(fno, np.nan)
        qm[:, land] = apply_qm(fno[:, land], pq, oq)

        mi = [int(np.abs(lat - la).argmin()) for la, lo in eng.MUMBAI_CELLS]
        mj = [int(np.abs(lon - lo).argmin()) for la, lo in eng.MUMBAI_CELLS]
        mum = np.zeros((16, 16), bool)
        mum[mi, mj] = True
        o_te = obs[te]
        valid = np.isfinite(o_te)
        regions = {"Mumbai 4 cells": valid & mum[None], "all land cells": valid}
        for rname, rm in regions.items():
            versions = {"raw": fno[te], "mapped": qm[te]}
            if rname not in pers_rows:
                r = {"region": rname, "run": "persistence (baseline)", "version": "-"}
                r.update(eng.continuous_scores(o_te[rm], pers[te][rm]))
                for th in (35.0, 64.5):
                    c = eng.categorical_scores(o_te[rm], pers[te][rm], th)
                    r.update({f"POD@{th:g}": c["POD"], f"CSI@{th:g}": c["CSI"], f"FAR@{th:g}": c["FAR"]})
                pers_rows[rname] = r
            for vname, arr in versions.items():
                r = {"region": rname, "run": label, "version": vname}
                r.update(eng.continuous_scores(o_te[rm], arr[rm]))
                for th in (35.0, 64.5):
                    c = eng.categorical_scores(o_te[rm], arr[rm], th)
                    r.update({f"POD@{th:g}": c["POD"], f"CSI@{th:g}": c["CSI"], f"FAR@{th:g}": c["FAR"]})
                rows.append(r)
        qq[label] = (o_te[valid], fno[te][valid], qm[te][valid], pers[te][valid])

    if not rows:
        print("Nothing to do - no saved predictions found. Run script 16 first.")
        return
    df = pd.DataFrame(rows)
    out = pd.concat([pd.DataFrame(list(pers_rows.values())), df], ignore_index=True)
    out.to_csv(TAB / "fno_rain_calibration_comparison.csv", index=False)
    cols = ["RMSE_mm", "MAE_mm", "bias_mm", "corr", "RMSE_log", "POD@35", "CSI@35", "POD@64.5", "FAR@64.5", "CSI@64.5"]
    print("\n" + "=" * 100)
    print("QUANTILE MAPPING (fix 6): curve learned on the validation years 2019-2020, scores on the test years 2021-2025")
    print("raw = as the model predicted; mapped = after the curve. Lower RMSE/MAE/RMSE_log better, bias near 0 better, higher POD/CSI better, lower FAR better.")
    print("=" * 100)
    for rname in ("Mumbai 4 cells", "all land cells"):
        t = out[out.region == rname].drop(columns=["region"]).copy()
        t["run"] = t["run"] + " " + t["version"].replace("-", "")
        print(f"\n{rname}")
        print(t[["run"] + cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    n = len(qq)
    fig, axs = plt.subplots(1, n, figsize=(5.2 * n, 5), squeeze=False)
    q = np.r_[np.linspace(0.05, 0.95, 19), 0.97, 0.98, 0.99, 0.995, 0.999]
    for ax, (label, (o, f, m, pr)) in zip(axs[0], qq.items()):
        qo = np.quantile(o, q)
        ax.plot(np.log1p(qo), np.log1p(np.quantile(pr, q)), "o-", ms=2, color="#BBBBBB", label="persistence")
        ax.plot(np.log1p(qo), np.log1p(np.quantile(f, q)), "o-", ms=3, color="#534AB7", label="FNO raw")
        ax.plot(np.log1p(qo), np.log1p(np.quantile(m, q)), "o-", ms=3, color="#D85A30", label="FNO mapped")
        lim = np.log1p(max(qo.max(), 60) * 1.1)
        ax.plot([0, lim], [0, lim], color="k", lw=0.8)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        eng.tick_axis(ax, "both")
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("observed quantile (mm/day)")
        ax.grid(alpha=0.3)
    axs[0][0].set_ylabel("predicted quantile (mm/day), test years, all land cells")
    axs[0][0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fno_rain_calibration_qq.png", dpi=130)
    plt.close(fig)
    print("\nSaved: outputs/tables/fno_rain_calibration_comparison.csv, outputs/figures/fno_rain_calibration_qq.png, outputs/models/fno_rain_qm_<run>.npz")


if __name__ == "__main__":
    main()

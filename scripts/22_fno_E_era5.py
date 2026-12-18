r"""Step 22: the FROZEN rain model E, now with ERA5 weather added as extra inputs.

WHAT IS FROZEN.  Model E = run 'r2b_resid': FNO width 32, 3 Fourier layers, 8 x 8 modes, 3 models averaged, learns only the change
from yesterday, weighted loss. Its files (outputs/models/fno_rain_best_r2b_resid.pt, data/rain/fno_rain_predictions_r2b_resid.nc,
outputs/tables/..._r2b_resid.csv) are only READ here, never changed.

WHAT THIS SCRIPT DOES.  It trains the SAME model E again, but with more information in the input, one group of ERA5 weather
variables at a time, and compares everything with a control that uses exactly the same training years:
   control        E settings, no extra input
   season         + a season number (0 on 1 June ... 1 on 30 September)                      (needs no ERA5)
   windq          + wind u, v and humidity at 850 hPa (the monsoon jet)    (needs ONLY the pressure-level download: the smallest ERA5 set)
   moistwind      + total column water vapour (TCWV) + wind u, v at 850 hPa                    (ERA5 group 1)
   msl_sst        + the above + sea-level pressure + sea-surface temperature                    (ERA5 group 1 + 2)
   all            + the above + CAPE + 850 hPa humidity + 10 m wind                              (ERA5 group 1 + 2 + 3)
   (moist and wind alone are available with --only moist wind)
The ERA5 inputs are the daily means of days t-3, t-2, t-1 only (never day t, so nothing of the day to predict leaks in), turned
into z-scores with the training years only, on the same 16 x 16 box as the rain.

THE ERA5 FILE.  The ERA5 variables must be on disk as data/era5/era5_konkan_box.nc. That file is made in two steps (both by you):
    .\.venv\Scripts\python.exe scripts\19_download_era5.py        (download, 2001-2025; the Copernicus queue can take hours)
    .\.venv\Scripts\python.exe scripts\20_prepare_era5.py         (merge the zips into the one file)
A PARTIAL file is fine: a version whose variables are not in the file is skipped with a note (for example with only the pressure-level
variables u, v, q the versions 'wind' and 'windq' run). Until that file exists, this script runs only the control and the season version and tells you what is missing; run it again
later and it does the ERA5 versions (finished versions are skipped). The training years follow the ERA5 file: if it covers 2001-2025,
all runs train on 2001-2018 (the control is then E trained on the same years); if it covers 1981-2025 the control is E itself.

HOW THE VERSIONS ARE JUDGED.  Two tables (test years 2021-2025, Mumbai 4 cells and all land cells):
   RAW      the model output as it comes
   MAPPED   after quantile mapping (the curve learned on the validation years 2019-2020, same code as script 17): this is the form
            planned for use later, because mapping gives the heavy-rain gain
A version is BETTER only if Mumbai RMSE is 2 % lower and all-land RMSE 1 % lower, or the heavy-rain CSI is 0.03 higher (one run
differs by about 2 % by chance). The mapping curve of every new run is saved as outputs/models/fno_rain_qm_<tag>.npz.

Nothing earlier is overwritten: every run gets its own name (era1_season_2001 ...), the results go to
outputs/tables/fno_E_era5_comparison.csv and outputs/figures/fno_E_era5_comparison.png.

Run with no options (VS Code Run button works too): control + season now, plus the ERA5 versions as soon as the ERA5 file exists.
About 10-15 minutes per version.   Ctrl+C is safe: finished versions are skipped next time.
Options:  --only season moistwind ...   only these      --combo season,moistwind   several together in one run
          --epochs 3  quick test        --redo  train again      --compare-only  only print the tables
          --first-year 2001  force the first training year
"""
from __future__ import annotations

import argparse
import importlib.util
import time
import traceback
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
ERA5 = ROOT / "data" / "era5" / "era5_konkan_box.nc"

E_TAG = "r2b_resid"                                   # the frozen model E
BASE = ["--seeds", "3", "--residual"]                 # E settings (the first year is added by the script)
RAIN_BOX = DATA / "imd_konkan_box.nc"
VARIANTS = [
    dict(key="season", tag="era1_season", extra="season", label="E + season number", era=False, default=True),
    dict(key="moist", tag="era2_moist", extra="moist", label="E + moisture (TCWV)", era=True, default=False),
    dict(key="wind", tag="era3_wind", extra="wind850", label="E + 850 hPa wind", era=True, default=False),
    dict(key="windq", tag="era7_windq", extra="wind850,q850", label="E + 850 hPa wind + humidity", era=True, default=True),
    dict(key="moistwind", tag="era4_moistwind", extra="moist,wind850", label="E + moisture + wind", era=True, default=True),
    dict(key="msl_sst", tag="era5_msl_sst", extra="moist,wind850,pressure,sst", label="E + moist, wind, MSLP, SST", era=True, default=True),
    dict(key="all", tag="era6_all", extra="moist,wind850,pressure,sst,cape,q850,wind10", label="E + all 9 ERA5 vars", era=True, default=True),
]
BY_KEY = {v["key"]: v for v in VARIANTS}


def load_module(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------------------------------------
# what the ERA5 file covers
# ---------------------------------------------------------------------------------------------------------
def last_rain_year():
    """Last year of the rain file (2025 in the real project)."""
    ds = xr.open_dataset(RAIN_BOX)
    try:
        return int(pd.DatetimeIndex(ds["time"].values).year.max())
    finally:
        ds.close()


def era5_status():
    """None if there is no ERA5 file, else dict(first = first year of the unbroken run of complete years that ends in the last
    rain year (None if that year is not complete), vars = variable names, years = years with any data, last = last rain year)."""
    if not ERA5.exists():
        return None
    last = last_rain_year()
    ds = xr.open_dataset(ERA5)
    try:
        names = list(ds.data_vars)
        tname = "time" if "time" in ds.coords else list(ds.dims)[0]
        t = pd.DatetimeIndex(ds[tname].values)
        ref = "tcwv" if "tcwv" in ds else names[0]
        ok = np.isfinite(ds[ref].values.reshape(len(t), -1)).any(axis=1)
    finally:
        ds.close()
    s = pd.Series(ok, index=t)
    s = s[(s.index.month >= 6) & (s.index.month <= 9)]
    cnt = s.groupby(s.index.year).sum()
    y = last
    while int(cnt.get(y, 0)) >= 120:
        y -= 1
    first = y + 1 if y < last else None
    return {"first": first, "vars": names, "years": sorted(int(k) for k, c in cnt.items() if c > 0), "last": last}


# ---------------------------------------------------------------------------------------------------------
# scores from the saved predictions (raw, and after quantile mapping), same days and cells as everywhere else
# ---------------------------------------------------------------------------------------------------------
def scores_for(eng, qm, tag, save_curve):
    p = DATA / f"fno_rain_predictions_{tag}.nc"
    if not p.exists():
        return None
    ds = xr.open_dataset(p)
    obs, fno, pers = ds["obs_mm"].values, ds["fno_mm"].values, ds["persistence_mm"].values
    split = ds["split"].values
    lat, lon = ds["lat"].values, ds["lon"].values
    ds.close()
    land = np.isfinite(obs[0])
    v, te = split == 1, split == 2
    if v.sum() == 0 or te.sum() == 0:
        return None
    pq, oq = qm.fit_qm(fno[v][:, land].ravel(), obs[v][:, land].ravel())
    if save_curve:
        np.savez(MODELS / f"fno_rain_qm_{tag}.npz", pred_quantiles=pq, obs_quantiles=oq, levels=qm.QL)
    mapped = np.full_like(fno, np.nan)
    mapped[:, land] = qm.apply_qm(fno[:, land], pq, oq)
    mi = [int(np.abs(lat - la).argmin()) for la, lo in eng.MUMBAI_CELLS]
    mj = [int(np.abs(lon - lo).argmin()) for la, lo in eng.MUMBAI_CELLS]
    mum = np.zeros(obs.shape[1:], bool)
    mum[mi, mj] = True
    o_te = obs[te]
    valid = np.isfinite(o_te)
    regions = {"mum": valid & mum[None], "all": valid}
    out = {}
    for ver, arr in (("raw", fno[te]), ("map", mapped[te]), ("pers", pers[te])):
        for reg, rm in regions.items():
            c = eng.continuous_scores(o_te[rm], arr[rm])
            k = eng.categorical_scores(o_te[rm], arr[rm], 64.5)
            out.update({f"{ver}_{reg}_RMSE": c["RMSE_mm"], f"{ver}_{reg}_bias": c["bias_mm"], f"{ver}_{reg}_corr": c["corr"],
                        f"{ver}_{reg}_POD": k["POD"], f"{ver}_{reg}_FAR": k["FAR"], f"{ver}_{reg}_CSI": k["CSI"]})
    return out


def train_summary(tag):
    p = TAB / f"fno_rain_training_history_{tag}.csv"
    if not p.exists():
        return {"best_epoch": np.nan, "gap": np.nan}
    h = pd.read_csv(p)
    if "member" not in h.columns:
        h["member"] = 0
    best = h.loc[h.groupby("member")["val_loss"].idxmin()]
    return {"best_epoch": float(best["epoch"].mean()), "gap": float((best["val_loss"] - best["train_loss"]).mean())}


def verdict(d_mum, d_all, d_csi):
    """d_mum, d_all = % change of RMSE against the control (negative = better); d_csi = change of the heavy-rain CSI."""
    if (d_mum <= -2.0 and d_all <= -1.0) or (d_csi >= 0.03 and d_all <= 1.0 and d_mum <= 1.0):
        return "BETTER"
    if d_mum >= 2.0 and d_all >= 1.0:
        return "worse"
    return "same (noise)"


# ---------------------------------------------------------------------------------------------------------
def compare(eng, qm, Y, ctrl_tag, runs, era_tags):
    """runs = list of (tag, label, extra). The control and E are added in front. era_tags = tags that use ERA5 variables."""
    rows = []
    head = []
    if ctrl_tag != E_TAG:
        head.append((E_TAG, "E (1981, frozen)", "-"))
    head.append((ctrl_tag, "CONTROL (E, same years)" if ctrl_tag != E_TAG else "CONTROL = E (1981)", "-"))
    for tag, label, extra in head + runs:
        if not (TAB / f"fno_rain_test_metrics_{tag}.csv").exists():
            continue
        sc = scores_for(eng, qm, tag, save_curve=tag.startswith("era"))
        if sc is None:
            continue
        sc.update(train_summary(tag))
        sc.update({"tag": tag, "run": label, "extra": extra})
        rows.append(sc)
    if not any(r["tag"] == ctrl_tag for r in rows):
        print(f"\nThe control run {ctrl_tag} has no saved results yet, so there is nothing to compare.")
        return
    df = pd.DataFrame(rows)
    c = df[df.tag == ctrl_tag].iloc[0]
    for ver in ("raw", "map"):
        df[f"{ver}_mum_vs"] = 100 * (df[f"{ver}_mum_RMSE"] - c[f"{ver}_mum_RMSE"]) / c[f"{ver}_mum_RMSE"]
        df[f"{ver}_all_vs"] = 100 * (df[f"{ver}_all_RMSE"] - c[f"{ver}_all_RMSE"]) / c[f"{ver}_all_RMSE"]
        df[f"{ver}_verdict"] = [
            ("(control)" if r.tag == ctrl_tag else ("" if r.tag == E_TAG else
             verdict(r[f"{ver}_mum_vs"], r[f"{ver}_all_vs"], r[f"{ver}_mum_CSI"] - c[f"{ver}_mum_CSI"])))
            for _, r in df.iterrows()]

    bar = "=" * 118
    print("\n" + bar)
    print(f"MODEL E WITH ERA5 INPUTS  (training years {Y}-2018, validation 2019-2020, test 2021-2025; same test days for every run)")
    print(bar)
    print(f"persistence baseline: RMSE Mumbai {c.pers_mum_RMSE:.2f}, all land {c.pers_all_RMSE:.2f}; heavy rain (>= 64.5 mm) in Mumbai: "
          f"POD {c.pers_mum_POD:.3f}, CSI {c.pers_mum_CSI:.3f}; all land CSI {c.pers_all_CSI:.3f}")
    fm = lambda v: f"{v:.3f}" if abs(v) < 10 else f"{v:,.2f}"
    t1 = df[["run", "raw_mum_RMSE", "raw_mum_vs", "raw_all_RMSE", "raw_all_vs", "raw_mum_corr", "raw_mum_bias", "raw_mum_POD",
             "raw_mum_CSI", "best_epoch", "gap", "raw_verdict"]].copy()
    t1.columns = ["run", "RMSE Mum", "vs ctrl %", "RMSE all", "vs ctrl %", "corr Mum", "bias Mum", "POD64.5", "CSI64.5", "best ep",
                  "val-train", "verdict"]
    print("\nA. RAW output of the model (mm/day)")
    print(t1.to_string(index=False, float_format=fm))
    t2 = df[["run", "map_mum_RMSE", "map_mum_vs", "map_all_RMSE", "map_all_vs", "map_mum_bias", "map_mum_POD", "map_mum_FAR",
             "map_mum_CSI", "map_all_CSI", "map_verdict"]].copy()
    t2.columns = ["run", "RMSE Mum", "vs ctrl %", "RMSE all", "vs ctrl %", "bias Mum", "POD64.5", "FAR64.5", "CSI64.5 Mum",
                  "CSI64.5 all", "verdict"]
    print("\nB. AFTER QUANTILE MAPPING (curve from the validation years; this is the form planned for later use)")
    print(t2.to_string(index=False, float_format=fm))
    print("\nHow to read it: RMSE, FAR, bias (nearer 0) smaller is better; corr, POD, CSI higher is better; 'vs ctrl %' = change of the RMSE")
    print("against the control (negative = better); 'val-train' = validation minus training loss at the best epoch (smaller = less overfitting).")
    print("Rule of thumb: one run differs by about +-2 % by chance, so BETTER needs Mumbai RMSE -2 % and all-land RMSE -1 % (or a CSI +0.03).")

    new = df[df.tag.str.startswith("era") & (df.tag != ctrl_tag)]
    good = [r for _, r in new.iterrows() if r.raw_verdict == "BETTER" or r.map_verdict == "BETTER"]
    print()
    if good:
        best = max(good, key=lambda r: r.map_mum_CSI + r.map_all_CSI)
        print("Better than the control: " + ", ".join(r.tag for r in good))
        print(f"Best one by the mapped heavy-rain score: {best.run}  (run name {best.tag}); its mapping curve is saved as "
              f"outputs/models/fno_rain_qm_{best.tag}.npz")
        bkey = [k for k, v in BY_KEY.items() if v["tag"] + f"_{Y}" == best.tag]
        if bkey and bkey[0] not in ("season", "moist", "wind"):
            print("The groups are cumulative (each one contains the one before), so the best one is simply the one to keep.")
        if bkey and bkey[0] != "season" and any(r.tag == f"era1_season_{Y}" for _, r in new.iterrows()):
            print("To add the season number to it as well, if you want:   .\\.venv\\Scripts\\python.exe scripts\\22_fno_E_era5.py --combo season," + bkey[0])
    elif len(new) and not any(t in era_tags for t in new.tag):
        print("The season version did not beat the control by more than the noise. The ERA5 versions have not been run yet (see below).")
    elif len(new):
        print("No input group beat the control by more than the noise. Then the frozen model E stays as it is (the ERA5 variables do not add")
        print("enough information about the rain of the next day at this grid and with this number of days).")
    df.to_csv(TAB / "fno_E_era5_comparison.csv", index=False)

    # picture
    n = len(df)
    fig, axs = plt.subplots(1, 3, figsize=(min(26, 6 + 2.0 * n), 6.2))
    x = np.arange(n)
    names = list(df.run)
    cols = ["#1D9E75" if t == ctrl_tag else ("#888888" if t == E_TAG else "#378ADD") for t in df.tag]
    ax = axs[0]
    ax.bar(x - 0.2, df.raw_mum_RMSE, 0.4, color=cols, label="Mumbai 4 cells")
    ax.bar(x + 0.2, df.raw_all_RMSE, 0.4, color=cols, alpha=0.45, label="all land cells (lighter)")
    ax.axhline(c.pers_mum_RMSE, color="black", ls="--", lw=1, label="persistence, Mumbai")
    ax.set_title("Error, raw output (lower is better)")
    ax.set_ylabel("RMSE (mm/day)")
    ax.set_ylim(min(df.raw_mum_RMSE.min(), df.raw_all_RMSE.min()) * 0.8, c.pers_mum_RMSE * 1.18)      # room for the legend
    ax.legend(fontsize=8, loc="upper right")
    ax = axs[1]
    ax.bar(x - 0.2, df.raw_mum_CSI, 0.4, color="#B3B3B3", label="raw")
    ax.bar(x + 0.2, df.map_mum_CSI, 0.4, color="#534AB7", label="after quantile mapping")
    ax.axhline(c.pers_mum_CSI, color="#D85A30", ls="--", label="persistence")
    ax.set_title("Heavy rain >= 64.5 mm, Mumbai: CSI (higher is better)")
    ax.set_ylim(0, max(df.map_mum_CSI.max(), df.raw_mum_CSI.max(), c.pers_mum_CSI) * 1.3)              # room for the legend
    ax.legend(fontsize=8, loc="upper right")
    ax = axs[2]
    ax.bar(x, df.gap, color=cols)
    ax.set_title("Validation minus training loss (smaller = less overfitting)")
    for a in axs:
        a.set_xticks(x)
        a.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
        a.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    png = FIG / "fno_E_era5_comparison.png"
    try:
        fig.savefig(png, dpi=130)
    except OSError as err:                                                # e.g. the old picture is open in another program
        png = FIG / f"fno_E_era5_comparison_{time.strftime('%H%M%S')}.png"
        print(f"\nNote: the picture fno_E_era5_comparison.png could not be written ({err.__class__.__name__}: {err}); "
              f"it may be open in another program. Saved under a new name instead.")
        fig.savefig(png, dpi=130)
    plt.close(fig)
    print(f"\nSaved: outputs/tables/fno_E_era5_comparison.csv and outputs/figures/{png.name}")


# ---------------------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", default=None, help="names: " + " ".join(BY_KEY))
    ap.add_argument("--combo", default="", help="comma separated names used together, e.g. season,moistwind")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--compare-only", action="store_true")
    ap.add_argument("--first-year", type=int, default=None)
    args = ap.parse_args()

    eng = load_module("fno_engine", "15_train_fno_rain.py")
    qm = load_module("fno_qm", "17_calibrate_fno_rain.py")

    if not (TAB / f"fno_rain_test_metrics_{E_TAG}.csv").exists():
        print(f"The frozen model E (run {E_TAG}, script 16 round 2) has no results on disk, so nothing can be compared. Nothing was changed.")
        return

    # ---- which years, is there ERA5? ---------------------------------------------------------------------------------------
    st = era5_status()
    if args.first_year:
        Y = args.first_year
    elif st and st["first"]:
        Y = max(1981, st["first"])
    else:
        Y = 2001
    have_era = bool(st and st["first"] and st["first"] <= Y)
    print("=" * 100)
    print("Step 22: frozen model E + ERA5 weather inputs")
    if st is None:
        print(f"ERA5 file: NOT FOUND ({ERA5.relative_to(ROOT)}).  Only the control and the season version can run now.")
        print("   To add the ERA5 variables (you run both, the first one takes hours in the Copernicus queue):")
        print("      .\\.venv\\Scripts\\python.exe scripts\\19_download_era5.py")
        print("      .\\.venv\\Scripts\\python.exe scripts\\20_prepare_era5.py")
    elif not st["first"]:
        print(f"ERA5 file found, but it does not cover the monsoon of {st['last']} completely (years with data: {st['years'][:3]} ... {st['years'][-3:]}).")
        print("   Run scripts 19 and 20 again to complete it. Only the control and the season version can run now.")
    elif not have_era:
        print(f"ERA5 file covers {st['first']}-{st['last']}, but --first-year {Y} is earlier. The ERA5 versions need training years {st['first']} or later.")
    else:
        print(f"ERA5 file: found, complete monsoon years {st['first']}-{st['last']}; variables: {', '.join(st['vars'])}")
    ctrl_tag = E_TAG if Y == 1981 else f"era0_ctrl_{Y}"
    print(f"Training years {Y}-2018, validation 2019-2020, test 2021-2025.  Control run: {ctrl_tag}" +
          ("  (= the frozen E itself)" if ctrl_tag == E_TAG else "  (E settings on the same years as the ERA5 versions)"))
    print("=" * 100)

    # ---- what to run -------------------------------------------------------------------------------------------------------
    if args.combo:
        keys = [k.strip() for k in args.combo.split(",") if k.strip()]
        bad = [k for k in keys if k not in BY_KEY]
        if bad or len(keys) < 2:
            raise SystemExit(f"--combo needs two or more names from: {' '.join(BY_KEY)}  (got: {args.combo})")
        extras = []
        for k in keys:
            extras += [e for e in BY_KEY[k]["extra"].split(",") if e not in extras]
        todo = [dict(key="+".join(keys), tag="era9_combo_" + "_".join(keys), extra=",".join(extras),
                     label="E + " + " + ".join(keys), era=any(BY_KEY[k]["era"] for k in keys))]
    elif args.only:
        bad = [k for k in args.only if k not in BY_KEY]
        if bad:
            raise SystemExit(f"Unknown name(s): {' '.join(bad)}. Choose from: {' '.join(BY_KEY)}")
        todo = [BY_KEY[k] for k in args.only]
    else:
        todo = [v for v in VARIANTS if v["default"]]
    runs = [(f"{v['tag']}_{Y}", v["label"], v["extra"]) for v in todo]

    if not args.compare_only:
        jobs = []
        if ctrl_tag != E_TAG:
            jobs.append((ctrl_tag, "control (E, same years)", ""))
        skipped = []
        for v, (tag, label, extra) in zip(todo, runs):
            if v["era"] and not have_era:
                skipped.append(label)
                continue
            if v["era"]:                                                        # a partial ERA5 file: skip what it cannot feed
                need, _ = eng.parse_extra(extra)
                gone = [n for n in need if n not in st["vars"]]
                if gone:
                    skipped.append(f"{label} (the ERA5 file has no {', '.join(gone)})")
                    continue
            jobs.append((tag, label, extra))
        if skipped:
            print("Skipped for now (ERA5 data missing): " + "; ".join(skipped))
        t0 = time.time()
        failed = []
        for tag, label, extra in jobs:
            if eng.out_paths(tag)["model"].exists() and not args.redo:
                print(f"\n--- {label}: already done ({tag}), skipped ---")
                continue
            print("\n" + "#" * 100)
            print(f"# {label}   (run name {tag})   extra inputs: {extra or 'none'}")
            print("#" * 100)
            argv = list(BASE) + ["--train-first", str(Y), "--tag", tag]
            if extra:
                argv += ["--extra", extra]
            if args.epochs:
                argv += ["--epochs", str(args.epochs)]
            if args.redo:
                argv.append("--force")
            try:
                eng.main(argv)
            except SystemExit as e:
                print(f"\n!! {label} stopped: {e}")
                failed.append(tag)
            except Exception as e:                                              # one failing version must not stop the others
                print(f"\n!! {label} failed with {type(e).__name__}: {e}")
                traceback.print_exc(limit=3)
                failed.append(tag)
        print(f"\nAll runs finished in {(time.time() - t0) / 60:.1f} minutes." + (f"  Failed: {', '.join(failed)}" if failed else ""))

    # the table shows every version of these years that has results, not only the ones asked for in this call
    show = [(f"{v['tag']}_{Y}", v["label"], v["extra"]) for v in VARIANTS]
    era_tags = {f"{v['tag']}_{Y}" for v in VARIANTS if v["era"]}
    for p in sorted(TAB.glob(f"fno_rain_test_metrics_era9_combo_*_{Y}.csv")):
        t = p.stem.replace("fno_rain_test_metrics_", "")
        show.append((t, "COMBO " + t.replace("era9_combo_", "").rsplit("_", 1)[0], "(several)"))
        if any(BY_KEY[k]["era"] for k in BY_KEY if "_" + k + "_" in "_" + t.replace("era9_combo_", "") + "_"):
            era_tags.add(t)
    compare(eng, qm, Y, ctrl_tag, show, era_tags)
    if not have_era:
        print("\nThe ERA5 versions are still to do: get the ERA5 file (scripts 19 and 20), then run this script again.")


if __name__ == "__main__":
    main()

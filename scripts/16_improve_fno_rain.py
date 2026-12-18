"""Step 16: try improvements of the FNO rain model one round at a time, and compare every run with the original.

Run from the project folder (or press the Run button in VS Code - no extra words needed):
    .\.venv\Scripts\python.exe scripts\16_improve_fno_rain.py

It calls the training engine (script 15) once for each version listed in VARIANTS below. Each version writes its own
files (names end in _<tag>), so the ORIGINAL results (files without a tag) and every earlier version stay untouched.
A version whose files already exist is skipped, so you can press Run again after adding a new version.
At the end it prints one comparison table of all runs, and saves it as a CSV and a bar chart.

Round 1 (fixes 1-3 from the improvement list), each version adds one thing to the one before:
    A  fix 1  train from 1981 instead of 2001 (about twice as many training samples)
    B  fix 2  A + smaller Fourier part (6 x 6 modes instead of 8 x 8) + stronger weight decay (0.01 instead of 0.0001)
    C  fix 3  B + average of 3 models started from different random numbers
Round 2 (fixes 4 and 5), all with 1981 + average of 3 models and the original model size:
    D  control: nothing else changed (needed because round 1 B did not help, so C is not the right starting point)
    E  fix 4  the network learns only the CHANGE from yesterday's rain (prediction = yesterday + network)
    F  fix 5  heavy rain counts much more in the loss (weight squared)
    G  fixes 4 + 5 together
Round 3 (fix 7, extra inputs). Base = the best round-2 setting (3 models + change from yesterday), trained from 2001 because the
ERA5 weather file starts in 2001. Each version adds one thing to the control H:
    H  control (no extra input)
    I  a season number (day of the monsoon season; no download needed)
    J  5 past rain days instead of 3 (no download needed)
    K  ERA5 total column water vapour + 850 hPa wind (needs ERA5: scripts 19 and 20)
    L  K + sea level pressure + sea surface temperature
    M  L + CAPE + 850 hPa humidity + 10 m wind
Versions that need the ERA5 file are skipped (with a message) until it exists, so H, I and J can be run first.
Heavy-rain scores of these runs are best judged after the quantile mapping of script 17 (use its --runs option).

Options:  --compare-only (just print the table)   --redo (run the versions again)   --epochs N (only for quick tests)
"""
from __future__ import annotations

import argparse
import importlib.util
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TAB = ROOT / "outputs" / "tables"
FIG = ROOT / "outputs" / "figures"

# (tag, engine options, short label for tables and charts)
VARIANTS = [
    ("r1a_from1981", ["--train-first", "1981"], "A: from 1981"),
    ("r1b_small", ["--train-first", "1981", "--modes", "6", "--weight-decay", "0.01"], "B: A + small model"),
    ("r1c_avg3", ["--train-first", "1981", "--modes", "6", "--weight-decay", "0.01", "--seeds", "3"], "C: B + 3 models"),
]
# Round 2 (fixes 4 and 5). Round 1 showed: fix 1 harmless, fix 2 (smaller model) did not help, fix 3 (average of 3 models) helped a little.
# So round 2 keeps fixes 1 + 3 and goes back to the original model size (8 x 8 modes, weight decay 0.0001).
BASE2 = ["--train-first", "1981", "--seeds", "3"]
VARIANTS += [
    ("r2a_base", BASE2, "D: 1981 + 3 models"),
    ("r2b_resid", BASE2 + ["--residual"], "E: D + change from yesterday"),
    ("r2c_strongw", BASE2 + ["--weight-power", "2"], "F: D + strong weights"),
    ("r2d_both", BASE2 + ["--residual", "--weight-power", "2"], "G: D + both"),
]
# Round 3 (fix 7). Base = 2001 start (the ERA5 file starts there) + 3 models + change from yesterday (round-2 version E).
BASE3 = ["--train-first", "2001", "--seeds", "3", "--residual"]
VARIANTS += [
    ("r3a_ctrl", BASE3, "H: control 2001"),
    ("r3b_season", BASE3 + ["--extra", "season"], "I: H + season"),
    ("r3c_lags5", BASE3 + ["--rain-lags", "5"], "J: H + 5 rain days"),
    ("r3d_moistwind", BASE3 + ["--extra", "moist,wind850"], "K: H + moisture, wind"),
    ("r3e_plus_msl_sst", BASE3 + ["--extra", "moist,wind850,pressure,sst"], "L: K + pressure, sst"),
    ("r3f_all", BASE3 + ["--extra", "moist,wind850,pressure,sst,cape,q850,wind10"], "M: L + cape, q, wind10"),
]
REFERENCES = ["r2a_base", "r3a_ctrl"]     # later versions of the same round are compared with these controls
LABELS = {"v1_original": "v1 original"}
LABELS.update({t: lab for t, _, lab in VARIANTS})


def needs_era5(opts):
    """True if the engine options ask for an extra input that comes from the ERA5 file (everything except 'season')."""
    if "--extra" not in opts:
        return False
    return any(i.strip() not in ("", "season") for i in opts[opts.index("--extra") + 1].split(","))


def load_engine():
    spec = importlib.util.spec_from_file_location("fno_engine", HERE / "15_train_fno_rain.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def find_runs():
    runs = []
    if (TAB / "fno_rain_test_metrics.csv").exists():
        runs.append(("v1_original", ""))
    found = {p.stem.replace("fno_rain_test_metrics_", "") for p in TAB.glob("fno_rain_test_metrics_*.csv")}
    for t, _, _ in VARIANTS:
        if t in found:
            runs.append((t, "_" + t))
            found.discard(t)
    for t in sorted(found):
        runs.append((t, "_" + t))
    return runs


def train_summary(suffix):
    p = TAB / f"fno_rain_training_history{suffix}.csv"
    if not p.exists():
        return None
    h = pd.read_csv(p)
    if "member" not in h.columns:
        h["member"] = 0
    best = h.loc[h.groupby("member")["val_loss"].idxmin()]
    last = h.groupby("member")["epoch"].max()
    return {"models": int(h["member"].nunique()), "best_epoch": float(best["epoch"].mean()),
            "epochs_run": float(last.mean()), "best_val_loss": float(best["val_loss"].mean()),
            "train_loss_at_best": float(best["train_loss"].mean())}


def compare():
    runs = find_runs()
    if not runs:
        print("No finished runs found.")
        return
    mets, cats = {}, {}
    for tag, suf in runs:
        mets[tag] = pd.read_csv(TAB / f"fno_rain_test_metrics{suf}.csv")
        cats[tag] = pd.read_csv(TAB / f"fno_rain_categorical_scores{suf}.csv")
    first = runs[0][0]
    lab = lambda t: LABELS.get(t, t)

    print("\n" + "=" * 100)
    print("COMPARISON OF ALL RUNS  (test years, same days for every run; FNO rows are the runs, baselines shown once)")
    print("=" * 100)
    out_rows = []
    for region in ("Mumbai 4 cells", "all land cells"):
        rows = []
        base = mets[first][mets[first].region == region]
        for m in ("persistence", "climatology"):
            r = base[base.method == m].iloc[0]
            rows.append({"run": m + " (baseline)", **{k: r[k] for k in ("RMSE_mm", "MAE_mm", "bias_mm", "corr", "RMSE_log")}})
        for tag, _ in runs:
            r = mets[tag][(mets[tag].region == region) & (mets[tag].method == "FNO")].iloc[0]
            rows.append({"run": "FNO " + lab(tag), **{k: r[k] for k in ("RMSE_mm", "MAE_mm", "bias_mm", "corr", "RMSE_log")}})
            c = cats[tag][(cats[tag].region == region) & (cats[tag].method == "FNO")].set_index("threshold_mm")
            out_rows.append({"region": region, "run": lab(tag), **{k: r[k] for k in ("RMSE_mm", "MAE_mm", "bias_mm", "corr", "RMSE_log")},
                             **{f"{s}_{int(th) if th == int(th) else th}": c.loc[th, s] for th in c.index for s in ("POD", "FAR", "CSI")}})
        print(f"\n{region}: RMSE, MAE, bias in mm/day (lower RMSE and MAE better, bias near 0 better), corr higher better, RMSE_log lower better")
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    for region in ("Mumbai 4 cells", "all land cells"):
        rows = []
        pers = cats[first][(cats[first].region == region) & (cats[first].method == "persistence")].set_index("threshold_mm")
        line = {"run": "persistence (baseline)"}
        for th in (10.0, 35.0, 64.5):
            line[f"POD@{th:g}"], line[f"CSI@{th:g}"] = pers.loc[th, "POD"], pers.loc[th, "CSI"]
        line["FAR@64.5"] = pers.loc[64.5, "FAR"]
        rows.append(line)
        for tag, _ in runs:
            c = cats[tag][(cats[tag].region == region) & (cats[tag].method == "FNO")].set_index("threshold_mm")
            line = {"run": "FNO " + lab(tag)}
            for th in (10.0, 35.0, 64.5):
                line[f"POD@{th:g}"], line[f"CSI@{th:g}"] = c.loc[th, "POD"], c.loc[th, "CSI"]
            line["FAR@64.5"] = c.loc[64.5, "FAR"]
            rows.append(line)
        print(f"\n{region}: hit rate (POD, higher better), false-alarm ratio (FAR, lower better), CSI (higher better) for days at or above 10, 35, 64.5 mm")
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print("\nTRAINING (where the overfitting shows): best epoch, validation loss at that epoch, training loss at that epoch")
    trows = []
    for tag, suf in runs:
        s = train_summary(suf)
        if s:
            trows.append({"run": lab(tag), "models": s["models"], "epochs_run": round(s["epochs_run"], 1),
                          "best_epoch": round(s["best_epoch"], 1), "train_loss": s["train_loss_at_best"], "val_loss": s["best_val_loss"],
                          "gap (val - train)": s["best_val_loss"] - s["train_loss_at_best"]})
    print(pd.DataFrame(trows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("   (for 'C' the loss numbers are averages over its models; the averaged model itself has its own validation loss, printed in its run)")

    print("   (validation losses are only comparable between runs that use the same loss weights; judge by the test tables above)")

    def change_block(ref_tag, title, tags):
        print(f"\n{title}, Mumbai 4 cells (all land cells in the second line of each run)")
        out = {}
        for rg in ("Mumbai 4 cells", "all land cells"):
            out[rg] = (mets[ref_tag][(mets[ref_tag].region == rg) & (mets[ref_tag].method == "FNO")].iloc[0],
                       cats[ref_tag][(cats[ref_tag].region == rg) & (cats[ref_tag].method == "FNO")].set_index("threshold_mm"))
        for tag in tags:
            for rg in ("Mumbai 4 cells", "all land cells"):
                v1, v1c = out[rg]
                r = mets[tag][(mets[tag].region == rg) & (mets[tag].method == "FNO")].iloc[0]
                c = cats[tag][(cats[tag].region == rg) & (cats[tag].method == "FNO")].set_index("threshold_mm")
                name = lab(tag) if rg == "Mumbai 4 cells" else ""
                short = "Mumbai" if rg == "Mumbai 4 cells" else "all land"
                print(f"   {name:<30} {short:<9} RMSE {r.RMSE_mm:6.2f} ({100 * (r.RMSE_mm - v1.RMSE_mm) / v1.RMSE_mm:+5.1f} %)  corr {r['corr']:.3f} ({r['corr'] - v1['corr']:+.3f})  "
                      f"bias {r.bias_mm:+.2f}  POD@64.5 {c.loc[64.5, 'POD']:.3f} ({c.loc[64.5, 'POD'] - v1c.loc[64.5, 'POD']:+.3f})  "
                      f"CSI@64.5 {c.loc[64.5, 'CSI']:.3f} ({c.loc[64.5, 'CSI'] - v1c.loc[64.5, 'CSI']:+.3f})")

    tags_all = [t for t, _ in runs]
    change_block(first, "CHANGE AGAINST THE ORIGINAL RUN (v1)", tags_all[1:])
    for ref in REFERENCES:
        if ref in tags_all:
            later = [t for t in tags_all[tags_all.index(ref) + 1:] if t.startswith(ref[:2])]
            if later:
                change_block(ref, f"CHANGE AGAINST THE CONTROL ({lab(ref)})", later)

    pd.DataFrame(out_rows).to_csv(TAB / "fno_rain_run_comparison.csv", index=False)

    # chart (round 1 is left out of the picture to keep it readable; it stays in the tables)
    runs = [r for r in runs if not r[0].startswith("r1")]
    fig, axs = plt.subplots(1, 3, figsize=(min(30, 4 + 2.4 * len(runs)), 6.5))
    names = [lab(t) for t, _ in runs]
    cols = ["#888888" if t == first else ("#1D9E75" if t.startswith("r3") else "#534AB7") for t, _ in runs]
    mum = [mets[t][(mets[t].region == "Mumbai 4 cells") & (mets[t].method == "FNO")].iloc[0] for t, _ in runs]
    base = mets[first][mets[first].region == "Mumbai 4 cells"].set_index("method")
    ax = axs[0]
    ax.bar(names, [r.RMSE_mm for r in mum], color=cols)
    ax.axhline(base.loc["persistence", "RMSE_mm"], color="#D85A30", ls="--", label="persistence")
    ax.axhline(base.loc["climatology", "RMSE_mm"], color="#1D9E75", ls="--", label="climatology")
    ax.set_ylabel("RMSE (mm/day), Mumbai 4 cells")
    ax.set_title("Error (lower is better)")
    ax.set_ylim(min(r.RMSE_mm for r in mum) * 0.8, base.loc["climatology", "RMSE_mm"] * 1.03)
    ax.legend()
    ax.tick_params(axis="x", rotation=35, labelsize=8)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    ax = axs[1]
    w = 0.38
    xs = np.arange(len(runs))
    pod = [cats[t][(cats[t].region == "Mumbai 4 cells") & (cats[t].method == "FNO") & (cats[t].threshold_mm == 64.5)].iloc[0] for t, _ in runs]
    ax.bar(xs - w / 2, [p.POD for p in pod], w, color="#534AB7", label="POD (hit rate)")
    ax.bar(xs + w / 2, [p.CSI for p in pod], w, color="#B3B3B3", label="CSI")
    pp = cats[first][(cats[first].region == "Mumbai 4 cells") & (cats[first].method == "persistence") & (cats[first].threshold_mm == 64.5)].iloc[0]
    ax.axhline(pp.POD, color="#D85A30", ls="--", label="persistence POD")
    ax.axhline(pp.CSI, color="#D85A30", ls=":", label="persistence CSI")
    ax.set_xticks(xs)
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    ax.set_title("Heavy rain, at least 64.5 mm (higher is better)")
    ax.legend(fontsize=8)
    ax = axs[2]
    ts = [(lab(t), train_summary(s)) for t, s in runs]
    ts = [(n, s) for n, s in ts if s]
    ax.bar([n for n, _ in ts], [s["best_val_loss"] for _, s in ts], color="#D85A30", alpha=0.85, label="validation loss")
    ax.bar([n for n, _ in ts], [s["train_loss_at_best"] for _, s in ts], color="#534AB7", alpha=0.6, width=0.5, label="training loss")
    ax.set_title("Loss at the best epoch (smaller gap = less overfitting)")
    ax.set_ylim(0, max(s["best_val_loss"] for _, s in ts) * 1.35)
    ax.legend(loc="upper left")
    ax.tick_params(axis="x", rotation=35, labelsize=8)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    for a in axs:
        a.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG / "fno_rain_run_comparison.png", dpi=130)
    plt.close(fig)
    print("\nSaved: outputs/tables/fno_rain_run_comparison.csv and outputs/figures/fno_rain_run_comparison.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare-only", action="store_true")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()

    if not args.compare_only:
        if not (TAB / "fno_rain_test_metrics.csv").exists():
            print("The original results (outputs/tables/fno_rain_test_metrics.csv) are missing - run script 15 first.")
            return
        eng = load_engine()
        t0 = time.time()
        for tag, opts, label in VARIANTS:
            if eng.out_paths(tag)["model"].exists() and not args.redo:
                print(f"\n--- {label}: already done ({tag}), skipped ---")
                continue
            if needs_era5(opts) and not eng.ERA5.exists():
                print(f"\n--- {label}: needs the ERA5 file ({eng.ERA5.name}); run scripts 19 and 20 first - skipped for now ---")
                continue
            print("\n" + "#" * 100)
            print(f"# {label}   (run name {tag})")
            print("#" * 100)
            argv = list(opts) + ["--tag", tag]
            if args.epochs:
                argv += ["--epochs", str(args.epochs)]
            if args.redo:
                argv.append("--force")
            eng.main(argv)
        print(f"\nAll versions finished in {(time.time() - t0) / 60:.1f} minutes.")
    compare()


if __name__ == "__main__":
    main()

"""Step 21: the FNO rain model improved with the recipe of the PDF
"Fourier Neural Operators Explained: A Practical Perspective" (Duruisseaux, Kossaifi, Anandkumar, arXiv 2512.01421, 2026).
The PDF describes the NeuralOperator 2.0.0 library that our model is built on.

WHY.  Our model overfits: the best epoch is 4-6 of 200 (training loss keeps falling, validation loss rises).
The PDF says what to do (page numbers = the printed page numbers of the PDF):
   p.53       widening gap between training and validation error = overfitting. Remedies: more data, SMALLER architecture,
              STRONGER regularisation (weight decay and dropout "remain reliable tools").
   p.47       FNO assumes a periodic domain. Our 16 x 16 box is NOT periodic (the west edge wraps round to the east edge).
              Fix: DOMAIN PADDING (pad the box with zeros, compute the loss on the original box only).
   p.54-56    number of Fourier modes: keep it BELOW half the grid size (here 16 / 2 = 8), because the nonlinearities create
              higher frequencies that fold back (aliasing). Too many modes = learning noise.
   p.63       training with a little NOISE on the inputs makes the model robust (and acts against overfitting).
   p.37-40    ChannelMLP (+ dropout) mixes the channels point by point and restores fine detail.
   p.74-75    TFNO: the spectral weights are stored as a low-rank Tucker tensor, 5-20 times fewer numbers to learn;
              the PDF says plain FNOs "have a tendency to overfit due to over-parameterization".
   p.58       normalisation layers can stabilise training and improve generalisation.

WHAT THIS SCRIPT DOES.  It reuses the engine (script 15: same data, same years, same loss, same scores) and trains the
control run E (r2b_resid: 1981 start, 3 models, learn the change from yesterday) again with ONE PDF change at a time:
   P1 pad      domain padding 25 %                     P5 mlp      channel MLP + dropout 0.1
   P2 modes4   4 x 4 modes instead of 8 x 8            P6 tucker   TFNO, Tucker factorisation, rank 0.1
   P3 wd       weight decay 0.5 instead of 0.0001      P7 norm     group normalisation (only if asked: --only norm)
   P4 noise    noise 0.1 on the rain inputs while training (not at test time)
Then it prints one table that compares every version with v1, D and the control E (test years 2021-2025, raw mm, no
quantile mapping) and says in plain words which ones are better. Everything is saved under a new name (p1_pad ...), so earlier
runs are never touched. A version that already exists is skipped.

Run with no options = P1 to P6 (about 10 minutes each on this PC, about 1 hour in all). You can stop it with Ctrl+C and start it
again later: finished versions are skipped, only the one that was running starts again.
Options:  --only pad modes4 ...   run only these (names above)
          --combo pad,modes4,noise  one run that uses several of the changes together (do this AFTER you saw which ones helped)
          --epochs 5   a quick test run     --redo   train again even if it exists     --compare-only   only print the table
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
import traceback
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
NUMBERS_JSON = TAB / "fno_pdf_recipe_numbers.json"

BASE = ["--train-first", "1981", "--seeds", "3", "--residual"]        # exactly run E (r2b_resid): the control
CONTROL = "r2b_resid"
EARLIER = [("v1_original", "", "v1 original"), ("r2a_base", "_r2a_base", "D (1981, 3 models)"),
           ("r2b_resid", "_r2b_resid", "E CONTROL")]

OFF = {"pad": 0.0, "noise": 0.0, "mlp": False, "dropout": 0.0, "factor": None, "rank": 0.1, "norm": None}
VARIANTS = [
    dict(key="pad", tag="p1_pad", opts=[], recipe={"pad": 0.25}, label="P1 padding 25 %", default=True),
    dict(key="modes4", tag="p2_modes4", opts=["--modes", "4"], recipe={}, label="P2 4x4 modes", default=True),
    dict(key="wd", tag="p3_wd", opts=["--weight-decay", "0.5"], recipe={}, label="P3 weight decay 0.5", default=True),
    dict(key="noise", tag="p4_noise", opts=[], recipe={"noise": 0.1}, label="P4 input noise 0.1", default=True),
    dict(key="mlp", tag="p5_mlp_drop", opts=[], recipe={"mlp": True, "dropout": 0.1}, label="P5 channel MLP+dropout", default=True),
    dict(key="tucker", tag="p6_tucker", opts=[], recipe={"factor": "tucker", "rank": 0.1}, label="P6 TFNO Tucker 0.1", default=True),
    dict(key="norm", tag="p7_norm", opts=[], recipe={"norm": "group_norm"}, label="P7 group norm", default=False),
]
BY_KEY = {v["key"]: v for v in VARIANTS}
RECIPE = dict(OFF)                                  # the changes switched on for the run that is training right now


# ---------------------------------------------------------------------------------------------------------
# the engine, with a model builder that knows the PDF options
# ---------------------------------------------------------------------------------------------------------
def load_engine():
    spec = importlib.util.spec_from_file_location("fno_engine", HERE / "15_train_fno_rain.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def install(E):
    """Replace the engine's model builder by one that reads RECIPE. Nothing else of the engine changes."""
    import torch

    class PdfModel(E.Residual):
        """FNO (+ 'change from yesterday' if base=True) (+ noise on the land rain inputs, only while training)."""

        def __init__(self, net, hist, base, sigma):
            super().__init__(net, hist)
            self.base = base
            self.sigma = sigma

        def forward(self, x):
            xin = x
            if self.training and self.sigma > 0:
                land = x[:, self.hist:self.hist + 1]                       # the land-mask channel (1 on land)
                xin = x.clone()
                xin[:, :self.hist] = xin[:, :self.hist] + self.sigma * torch.randn_like(xin[:, :self.hist]) * land
            out = self.net(xin)
            return out + x[:, self.hist - 1:self.hist] if self.base else out      # clean yesterday is the base

    def make_model(cfg):
        from neuralop.models import FNO

        r = RECIPE
        hist = cfg.get("hist", E.HIST)
        kw = dict(n_modes=(cfg["modes"], cfg["modes"]), hidden_channels=cfg["width"],
                  in_channels=cfg.get("in_channels", hist + 1), out_channels=1, n_layers=cfg["layers"],
                  use_channel_mlp=bool(r["mlp"]))
        if r["pad"]:
            kw["domain_padding"] = float(r["pad"])
        if r["mlp"]:
            kw["channel_mlp_dropout"] = float(r["dropout"])
        if r["factor"]:
            kw["factorization"] = r["factor"]
            kw["rank"] = float(r["rank"])
        if r["norm"]:
            kw["norm"] = r["norm"]
        net = FNO(**kw)
        cfg["recipe"] = dict(r)                                              # saved inside the checkpoint with the config
        return PdfModel(net, hist, bool(cfg.get("residual")), float(r["noise"]))

    E.make_model = make_model


def count_for(E, opts, recipe):
    """Numbers to learn of the model a run would build (complex number = 2 numbers)."""
    RECIPE.clear()
    RECIPE.update(OFF)
    RECIPE.update(recipe)
    g = lambda name, d: int(opts[opts.index(name) + 1]) if name in opts else d
    cfg = {"width": g("--width", 32), "layers": g("--layers", 3), "modes": g("--modes", 8), "residual": True,
           "hist": 3, "in_channels": 4}
    return E.count_numbers(E.make_model(cfg))


# ---------------------------------------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------------------------------------
def train_summary(suf):
    p = TAB / f"fno_rain_training_history{suf}.csv"
    if not p.exists():
        return None
    h = pd.read_csv(p)
    if "member" not in h.columns:
        h["member"] = 0
    best = h.loc[h.groupby("member")["val_loss"].idxmin()]
    return {"best_epoch": float(best["epoch"].mean()), "gap": float((best["val_loss"] - best["train_loss"]).mean())}


def verdict(row, ctrl):
    """Rule of thumb (a single run differs by about +-2 % just by chance): better / worse / same."""
    d_m = 100 * (row["RMSE_mum"] - ctrl["RMSE_mum"]) / ctrl["RMSE_mum"]
    d_a = 100 * (row["RMSE_all"] - ctrl["RMSE_all"]) / ctrl["RMSE_all"]
    d_csi = row["CSI645_mum"] - ctrl["CSI645_mum"]
    if (d_m <= -2.0 and d_a <= -1.0) or (d_csi >= 0.03 and d_a <= 1.0 and d_m <= 1.0):
        return "BETTER"
    if d_m >= 2.0 and d_a >= 1.0:
        return "worse"
    return "same (noise)"


def compare(E):
    runs = [(t, s, lab) for t, s, lab in EARLIER if (TAB / f"fno_rain_test_metrics{s}.csv").exists()]
    for v in VARIANTS:
        if (TAB / f"fno_rain_test_metrics_{v['tag']}.csv").exists():
            runs.append((v["tag"], "_" + v["tag"], v["label"]))
    for p in sorted(TAB.glob("fno_rain_test_metrics_p9_combo_*.csv")):
        t = p.stem.replace("fno_rain_test_metrics_", "")
        runs.append((t, "_" + t, "COMBO " + t.replace("p9_combo_", "")))
    if CONTROL not in [r[0] for r in runs]:
        print(f"The control run {CONTROL} is missing - run script 16 first (round 2).")
        return
    numbers = json.loads(NUMBERS_JSON.read_text()) if NUMBERS_JSON.exists() else {}
    base_n = count_for(E, [], {})
    rows, pers = [], None
    for tag, suf, lab in runs:
        met = pd.read_csv(TAB / f"fno_rain_test_metrics{suf}.csv")
        cat = pd.read_csv(TAB / f"fno_rain_categorical_scores{suf}.csv")
        m = met[met.method == "FNO"].set_index("region")
        c = cat[cat.method == "FNO"]
        cm = c[(c.region == "Mumbai 4 cells") & (c.threshold_mm == 64.5)].iloc[0]
        ca = c[(c.region == "all land cells") & (c.threshold_mm == 64.5)].iloc[0]
        if pers is None:
            pm = met[(met.method == "persistence") & (met.region == "Mumbai 4 cells")].iloc[0]
            pa = met[(met.method == "persistence") & (met.region == "all land cells")].iloc[0]
            pc = cat[(cat.method == "persistence") & (cat.region == "Mumbai 4 cells") & (cat.threshold_mm == 64.5)].iloc[0]
            pers = {"RMSE_mum": pm.RMSE_mm, "RMSE_all": pa.RMSE_mm, "POD645_mum": pc.POD, "CSI645_mum": pc.CSI}
        ts = train_summary(suf) or {"best_epoch": np.nan, "gap": np.nan}
        rows.append({"tag": tag, "run": lab, "numbers": numbers.get(tag, base_n),
                     "RMSE_mum": m.loc["Mumbai 4 cells", "RMSE_mm"], "RMSE_all": m.loc["all land cells", "RMSE_mm"],
                     "corr_mum": m.loc["Mumbai 4 cells", "corr"], "bias_mum": m.loc["Mumbai 4 cells", "bias_mm"],
                     "POD645_mum": cm.POD, "FAR645_mum": cm.FAR, "CSI645_mum": cm.CSI, "CSI645_all": ca.CSI,
                     "best_epoch": ts["best_epoch"], "gap": ts["gap"]})
    df = pd.DataFrame(rows)
    ctrl = df[df.tag == CONTROL].iloc[0]
    df["RMSE_mum_vs_E_%"] = 100 * (df.RMSE_mum - ctrl.RMSE_mum) / ctrl.RMSE_mum
    df["RMSE_all_vs_E_%"] = 100 * (df.RMSE_all - ctrl.RMSE_all) / ctrl.RMSE_all
    df["verdict"] = [("(control)" if r.tag == CONTROL else ("" if not r.tag[0] == "p" else verdict(r, ctrl)))
                     for _, r in df.iterrows()]

    print("\n" + "=" * 118)
    print("PDF RECIPE VERSUS EARLIER RUNS  (test years 2021-2025, raw FNO output in mm/day; same days for every run)")
    print("=" * 118)
    print(f"persistence baseline: RMSE Mumbai {pers['RMSE_mum']:.2f}, all land {pers['RMSE_all']:.2f}; "
          f"heavy rain (>= 64.5 mm) in Mumbai: POD {pers['POD645_mum']:.3f}, CSI {pers['CSI645_mum']:.3f}")
    show = df[["run", "numbers", "RMSE_mum", "RMSE_mum_vs_E_%", "RMSE_all", "RMSE_all_vs_E_%", "corr_mum", "bias_mum",
               "POD645_mum", "FAR645_mum", "CSI645_mum", "best_epoch", "gap", "verdict"]].copy()
    show.columns = ["run", "numbers", "RMSE Mum", "vs E %", "RMSE all", "vs E %", "corr Mum", "bias Mum", "POD64.5", "FAR64.5",
                    "CSI64.5", "best ep", "val-train", "verdict"]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}" if abs(v) < 10 else f"{v:,.2f}"))
    print("\nHow to read it: RMSE, FAR, bias smaller (or nearer 0) is better; corr, POD, CSI higher is better; 'vs E %' is the change")
    print("against the control E (negative = better). 'val-train' is the validation-minus-training loss at the best epoch: a")
    print("smaller gap means less overfitting. 'numbers' = numbers the model has to learn. Rule of thumb for the verdict: one run")
    print("differs by about +-2 % by chance, so BETTER needs Mumbai RMSE -2 % and all-land RMSE -1 % (or a clearly higher CSI at 64.5 mm).")

    good = [r.tag for _, r in df.iterrows() if r.verdict == "BETTER"]
    print()
    if good:
        keys = [v["key"] for v in VARIANTS if v["tag"] in good]
        print("Better than the control: " + ", ".join(good))
        if len(keys) >= 2:
            print("Next step: put them together in one run:   .\\.venv\\Scripts\\python.exe scripts\\21_fno_pdf_recipe.py --combo " + ",".join(keys))
        elif keys:
            print("Next step: calibrate it with script 17:   .\\.venv\\Scripts\\python.exe scripts\\17_calibrate_fno_rain.py --runs " + good[0])
    elif any(t.startswith("p") for t in df.tag):
        print("No PDF change beat the control E by more than the noise. This suggests that the limit is the amount of information in the")
        print("data (about 120 monsoon days a year, 4 independent rain cells over Mumbai), not the size or set-up of the model.")
        print("The next lever is then more information (the ERA5 weather inputs, which need the multi-year download).")

    df.to_csv(TAB / "fno_pdf_recipe_comparison.csv", index=False)

    # picture
    fig, axs = plt.subplots(1, 3, figsize=(min(30, 5 + 2.2 * len(df)), 6.5))
    names = list(df.run)
    cols = ["#888888" if t == "v1_original" else ("#1D9E75" if t == CONTROL else ("#534AB7" if t.startswith("r2") else "#D85A30")) for t in df.tag]
    x = np.arange(len(df))
    ax = axs[0]
    ax.bar(x - 0.2, df.RMSE_mum, 0.4, color=cols, label="Mumbai 4 cells")
    ax.bar(x + 0.2, df.RMSE_all, 0.4, color=cols, alpha=0.45, label="all land cells (lighter)")
    ax.axhline(pers["RMSE_mum"], color="black", ls="--", lw=1, label="persistence, Mumbai")
    ax.set_ylabel("RMSE (mm/day)")
    ax.set_title("Error (lower is better)")
    ax.legend(fontsize=8)
    ax = axs[1]
    ax.bar(x - 0.2, df.POD645_mum, 0.4, color="#534AB7", label="POD (hit rate)")
    ax.bar(x + 0.2, df.CSI645_mum, 0.4, color="#B3B3B3", label="CSI")
    ax.axhline(pers["POD645_mum"], color="#D85A30", ls="--", label="persistence POD")
    ax.axhline(pers["CSI645_mum"], color="#D85A30", ls=":", label="persistence CSI")
    ax.set_title("Heavy rain >= 64.5 mm, Mumbai (higher is better)")
    ax.legend(fontsize=8)
    ax = axs[2]
    ax.bar(x, df.gap, color=cols)
    ax.set_title("Validation minus training loss (smaller = less overfitting)")
    for a in axs:
        a.set_xticks(x)
        a.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
        a.grid(alpha=0.3, axis="y")
    axs[0].set_ylim(min(df.RMSE_mum.min(), df.RMSE_all.min()) * 0.8, pers["RMSE_mum"] * 1.05)
    fig.tight_layout()
    fig.savefig(FIG / "fno_pdf_recipe_comparison.png", dpi=130)
    plt.close(fig)
    print("\nSaved: outputs/tables/fno_pdf_recipe_comparison.csv and outputs/figures/fno_pdf_recipe_comparison.png")


# ---------------------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", default=None, help="names: " + " ".join(BY_KEY))
    ap.add_argument("--combo", default="", help="comma separated names to use together, e.g. pad,modes4,noise")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--compare-only", action="store_true")
    args = ap.parse_args()

    E = load_engine()
    install(E)

    todo = []
    if args.combo:
        keys = [k.strip() for k in args.combo.split(",") if k.strip()]
        bad = [k for k in keys if k not in BY_KEY]
        if bad or len(keys) < 2:
            raise SystemExit(f"--combo needs two or more names from: {' '.join(BY_KEY)}  (got: {args.combo})")
        rec, opts = {}, []
        for k in keys:
            rec.update(BY_KEY[k]["recipe"])
            opts += BY_KEY[k]["opts"]
        todo.append(dict(key="+".join(keys), tag="p9_combo_" + "_".join(keys), opts=opts, recipe=rec,
                         label="COMBO " + "+".join(keys)))
    elif args.only:
        bad = [k for k in args.only if k not in BY_KEY]
        if bad:
            raise SystemExit(f"Unknown name(s): {' '.join(bad)}. Choose from: {' '.join(BY_KEY)}")
        todo = [BY_KEY[k] for k in args.only]
    else:
        todo = [v for v in VARIANTS if v["default"]]

    if not args.compare_only:
        if not (TAB / f"fno_rain_test_metrics_{CONTROL}.csv").exists():
            print(f"The control run {CONTROL} (round 2, script 16) is missing, so there is nothing to compare with. Nothing was changed.")
            return
        numbers = json.loads(NUMBERS_JSON.read_text()) if NUMBERS_JSON.exists() else {}
        t0 = time.time()
        failed = []
        for v in todo:
            tag = v["tag"]
            if E.out_paths(tag)["model"].exists() and not args.redo:
                print(f"\n--- {v['label']}: already done ({tag}), skipped ---")
                continue
            print("\n" + "#" * 100)
            print(f"# {v['label']}   (run name {tag})   changes: " + (", ".join(f"{k}={val}" for k, val in v["recipe"].items()) or "engine options only")
                  + ("  " + " ".join(v["opts"]) if v["opts"] else ""))
            print("#" * 100)
            RECIPE.clear()
            RECIPE.update(OFF)
            RECIPE.update(v["recipe"])
            try:
                n_now = count_for(E, v["opts"], v["recipe"])
                numbers[tag] = n_now
                print(f"numbers to learn: {n_now:,}  (control E: {count_for(E, [], {}):,})")
                RECIPE.clear()
                RECIPE.update(OFF)
                RECIPE.update(v["recipe"])
                argv = list(BASE) + list(v["opts"]) + ["--tag", tag]
                if args.epochs:
                    argv += ["--epochs", str(args.epochs)]
                if args.redo:
                    argv.append("--force")
                E.main(argv)
                NUMBERS_JSON.write_text(json.dumps(numbers, indent=1))
            except SystemExit as e:
                print(f"\n!! {v['label']} stopped: {e}")
                failed.append(tag)
            except Exception as e:                                              # one failing version must not stop the others
                print(f"\n!! {v['label']} failed with {type(e).__name__}: {e}")
                traceback.print_exc(limit=3)
                failed.append(tag)
        print(f"\nAll versions finished in {(time.time() - t0) / 60:.1f} minutes." + (f"  Failed: {', '.join(failed)}" if failed else ""))
    compare(E)


if __name__ == "__main__":
    main()

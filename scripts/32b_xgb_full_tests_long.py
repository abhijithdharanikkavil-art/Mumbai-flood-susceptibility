"""Step 32 (XGBoost, part 2): train XGBoost on the table from step 31 and test it honestly.

Run from the project folder (or press the Run button in VS Code - no extra words needed):
    .\.venv\Scripts\python.exe scripts\32_train_xgb_susceptibility.py

Two honest tests (the model never sees the test part while learning)
  TEST 1  HELD-OUT YEARS : learn on 2017-2021, choose the cut point on 2022, test on 2023-2025.
  TEST 2  HELD-OUT PLACES: cut Mumbai into 2 km squares; learn on some squares, test on squares
                           the model never saw (4 rounds, so every square is tested once).
Three things are compared in each test
  terrain + rain   all 13 columns (9 terrain + 4 FNO rain)
  terrain only     the 9 terrain columns (does the FNO rain add anything?)
  memory guess     (TEST 1 only) "flooded in a past year = flooded again" - no model at all.
                   If XGBoost cannot beat this, it only remembers places.
Scores: ROC-AUC, PR-AUC, F1 (cut point chosen on the validation part, never on the test part).

It makes (nothing existing is changed or deleted; a name that exists gets a time stamp)
    outputs/tables/xgb_eval_scores.csv          all scores
    outputs/tables/xgb_eval_shap_mean.csv       how much each column pushes the answer (SHAP)
    outputs/figures/xgb_eval_overview.png       curves, bars and SHAP in one picture
    outputs/models/xgb_yearsplit_terrain_rain.json   the model of TEST 1 (terrain + rain)
"""
from __future__ import annotations

import argparse
import os
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "data" / "processed" / "xgb_table_yearly_rain.npz"
TAB, FIG, MOD = ROOT / "outputs" / "tables", ROOT / "outputs" / "figures", ROOT / "outputs" / "models"
for d in (TAB, FIG, MOD):
    d.mkdir(parents=True, exist_ok=True)

GRID_W = 720                                     # cells per row of the 30 m grid
TRAIN_YEARS, VAL_YEARS, TEST_YEARS = [2017, 2018, 2019, 2020, 2021], [2022], [2023, 2024, 2025]
BLOCK_CELLS = 66                                 # 66 cells x 30 m = about 2 km squares
K_FOLDS = 4
TERRAIN = ["elevation_m", "slope_deg", "twi", "dist_coast_m", "dist_river_m", "dist_road_m",
           "landcover", "building_fraction", "building_count"]
RAIN = ["rain_season_total_mm", "rain_max_1day_mm", "rain_max_3day_mm", "rain_days_ge_64mm"]
ALL_COLS = TERRAIN + RAIN
PLAIN = {"elevation_m": "Elevation", "slope_deg": "Slope", "twi": "TWI (wetness)",
         "dist_coast_m": "Distance to coast", "dist_river_m": "Distance to river",
         "dist_road_m": "Distance to road", "landcover": "Land cover",
         "building_fraction": "Building fraction", "building_count": "Building count",
         "rain_season_total_mm": "Rain: season total", "rain_max_1day_mm": "Rain: wettest day",
         "rain_max_3day_mm": "Rain: wettest 3 days", "rain_days_ge_64mm": "Rain: days >= 64.5 mm"}
PARAMS = dict(objective="binary:logistic", eval_metric="aucpr", eta=0.05, max_depth=6, subsample=0.8,
              colsample_bytree=0.8, min_child_weight=5, tree_method="hist", seed=0)
BLUE, ORANGE, GREY, GREEN, RED = "#0072B2", "#E69F00", "#666666", "#009E73", "#D55E00"


def new_name(path: Path) -> Path:
    """Never overwrite: if the file exists, add a time stamp."""
    return path if not path.exists() else path.with_name(f"{path.stem}_{time.strftime('%H%M%S')}{path.suffix}")


# ------------------------------------------------------------------ small helpers
def best_threshold(y, p):
    """Cut point that gives the best F1 on the VALIDATION part."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    return float(thr[int(np.argmax(f1))])


def scores(y, p, hit):
    tp, fp, fn = int((hit & (y == 1)).sum()), int((hit & (y == 0)).sum()), int((~hit & (y == 1)).sum())
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(rows=len(y), flood_rows=int(y.sum()), roc_auc=roc_auc_score(y, p),
                pr_auc=average_precision_score(y, p), f1=2 * prec * rec / max(prec + rec, 1e-12),
                precision=prec, recall=rec)


def fit(X, y, tr, va, cols, neg_frac, seed=0):
    """Train on the training rows (all flood rows + a share of the no-flood rows)."""
    idx = np.nonzero(tr)[0]
    keep = (y[idx] == 1) | (np.random.default_rng(seed).random(len(idx)) < neg_frac)
    idx = idx[keep]
    dtr = xgb.DMatrix(X[idx][:, cols], label=y[idx])
    dva = xgb.DMatrix(X[va][:, cols], label=y[va])
    return xgb.train(PARAMS, dtr, 600, evals=[(dva, "val")], early_stopping_rounds=40, verbose_eval=False)


def predict(bst, X, cols):
    return bst.predict(xgb.DMatrix(X[:, cols]), iteration_range=(0, bst.best_iteration + 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--neg-frac", type=float, default=0.10, help="share of no-flood training rows used")
    args = ap.parse_args()
    t0 = time.time()
    if not TABLE.exists():
        raise SystemExit(f"Missing {TABLE.relative_to(ROOT)} - run scripts\\31_build_xgb_table.py first.")

    z = np.load(TABLE)
    y, year = z["label"].astype("uint8"), z["year"].astype("int32")
    row, col = z["row"].astype("int32"), z["col"].astype("int32")
    cell = row * GRID_W + col                                    # id of the 30 m cell
    X = np.column_stack([z[c] for c in ALL_COLS]).astype("float32")
    c_all, c_ter = list(range(len(ALL_COLS))), list(range(len(TERRAIN)))
    print(f"Table: {len(y):,} rows, {int(y.sum()):,} flood rows, 13 columns. "
          f"Training uses all flood rows + {args.neg_frac:.0%} of the no-flood rows.")
    rows_out = []

    # ================================================== TEST 1: held-out years
    print("\n=== TEST 1: held-out YEARS  (learn 2017-2021, cut point on 2022, test 2023-2025) ===")
    tr, va, te = np.isin(year, TRAIN_YEARS), np.isin(year, VAL_YEARS), np.isin(year, TEST_YEARS)
    n_cells = GRID_W * 1392
    seen = np.zeros(n_cells, "int16")                            # memory guess: in how many learn-years was the cell flood
    for yr in TRAIN_YEARS:
        seen[cell[(year == yr) & (y == 1)]] += 1
    for yr in TEST_YEARS:
        pos = cell[(year == yr) & (y == 1)]
        print(f"   {yr}: {100 * (seen[pos] > 0).mean():.0f} % of its flood cells were ALSO flood cells in 2017-2021")

    models = {}
    for name, cols in (("terrain + rain", c_all), ("terrain only", c_ter)):
        t1 = time.time()
        bst = fit(X, y, tr, va, cols, args.neg_frac)
        thr = best_threshold(y[va], predict(bst, X[va], cols))
        p = predict(bst, X[te], cols)
        models[name] = (bst, cols, p)
        print(f"   trained '{name}': {bst.best_iteration + 1} trees, {time.time() - t1:.0f} s")
        rows_out += [dict(test="held-out years", model=name, part=str(yr), threshold=thr,
                          **scores(y[te][year[te] == yr], p[year[te] == yr], p[year[te] == yr] >= thr))
                     for yr in TEST_YEARS]
        rows_out.append(dict(test="held-out years", model=name, part="2023-2025 pooled", threshold=thr,
                             **scores(y[te], p, p >= thr)))
    # memory guess (no model)
    s_va, s_te = seen[cell[va]].astype("float32"), seen[cell[te]].astype("float32")
    thr = best_threshold(y[va], s_va)
    models["memory guess"] = (None, None, s_te)
    for yr in TEST_YEARS:
        m = year[te] == yr
        rows_out.append(dict(test="held-out years", model="memory guess", part=str(yr), threshold=thr,
                             **scores(y[te][m], s_te[m], s_te[m] >= thr)))
    rows_out.append(dict(test="held-out years", model="memory guess", part="2023-2025 pooled", threshold=thr,
                         **scores(y[te], s_te, s_te >= thr)))

    # ================================================== TEST 2: held-out places
    print(f"\n=== TEST 2: held-out PLACES  (2 km squares, {K_FOLDS} rounds, every square tested once) ===")
    blk = (row // BLOCK_CELLS) * 1000 + (col // BLOCK_CELLS)
    ub = np.unique(blk)
    fold = (np.random.default_rng(1).permutation(len(ub)) % K_FOLDS)[np.searchsorted(ub, blk)]
    print(f"   {len(ub)} squares of 2 km; flood rows per round: "
          + ", ".join(str(int(y[fold == f].sum())) for f in range(K_FOLDS)))
    for name, cols in (("terrain + rain", c_all), ("terrain only", c_ter)):
        t1 = time.time()
        p_oof, hit = np.zeros(len(y), "float32"), np.zeros(len(y), bool)
        for f in range(K_FOLDS):
            te_f, va_f = fold == f, fold == (f + 1) % K_FOLDS
            bst = fit(X, y, ~(te_f | va_f), va_f, cols, args.neg_frac)
            thr = best_threshold(y[va_f], predict(bst, X[va_f], cols))
            p_oof[te_f] = predict(bst, X[te_f], cols)
            hit[te_f] = p_oof[te_f] >= thr
        print(f"   trained '{name}' ({K_FOLDS} rounds): {time.time() - t1:.0f} s")
        rows_out.append(dict(test="held-out places", model=name, part="all squares pooled", threshold=np.nan,
                             **scores(y, p_oof, hit)))

    # ================================================== save and print the scores
    res = pd.DataFrame(rows_out)
    base = res.groupby("test")["flood_rows"].first()
    out_scores = new_name(TAB / "xgb_eval_scores.csv")
    res.round(4).to_csv(out_scores, index=False)
    show = res[["test", "model", "part", "flood_rows", "roc_auc", "pr_auc", "f1", "precision", "recall"]].round(3)
    print("\nSCORES (ROC-AUC: 0.5 = coin toss, 1 = perfect | PR-AUC, F1: higher is better)")
    print(show.to_string(index=False))
    prev = float(y[te].mean())
    print(f"\nFor comparison, a coin toss gets ROC-AUC 0.5 and PR-AUC about {prev:.4f} (the share of flood rows).")

    # ================================================== SHAP of the TEST 1 model (terrain + rain)
    bst, cols, _ = models["terrain + rain"]
    samp = np.random.default_rng(2).choice(np.nonzero(te)[0], 100_000, replace=False)
    contrib = bst.predict(xgb.DMatrix(X[samp][:, cols]), pred_contribs=True,
                          iteration_range=(0, bst.best_iteration + 1))[:, :-1]
    shap_mean = pd.Series(np.abs(contrib).mean(0), index=ALL_COLS).sort_values(ascending=False)
    shap_out = new_name(TAB / "xgb_eval_shap_mean.csv")
    shap_mean.rename("mean_abs_shap").round(4).to_csv(shap_out, header=True)
    print("\nWHICH COLUMNS MATTER MOST (SHAP, mean size of push on 100,000 test rows)")
    for k, v in shap_mean.items():
        print(f"   {PLAIN[k]:24s} {v:.3f}  {'#' * int(round(40 * v / shap_mean.iloc[0]))}")
    model_out = new_name(MOD / "xgb_yearsplit_terrain_rain.json")
    bst.save_model(str(model_out))

    # ================================================== the picture
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 10))
    colour = {"terrain + rain": BLUE, "terrain only": ORANGE, "memory guess": GREY}
    ytest = y[te]
    for name, (_, _, p) in models.items():
        fpr, tpr, _ = roc_curve(ytest, p)
        pr, rc, _ = precision_recall_curve(ytest, p)
        ax[0, 0].plot(fpr, tpr, color=colour[name], lw=2, label=f"{name}  (AUC {roc_auc_score(ytest, p):.3f})")
        ax[0, 1].plot(rc, pr, color=colour[name], lw=2, label=f"{name}  (AUC {average_precision_score(ytest, p):.3f})")
    ax[0, 0].plot([0, 1], [0, 1], ls="--", color="#aaaaaa", label="coin toss")
    ax[0, 0].set(xlabel="False alarms (share of no-flood cells flagged)", ylabel="Hits (share of flood cells found)",
                 title="(a) ROC curve - years 2023-2025 (never seen)")
    ax[0, 1].axhline(prev, ls="--", color="#aaaaaa", label="coin toss")
    ax[0, 1].set(xlabel="Recall (share of flood cells found)", ylabel="Precision (share of flags that are flood)",
                 title="(b) Precision-recall curve - years 2023-2025")
    for a in ax[0]:
        a.legend(loc="lower right" if a is ax[0, 0] else "upper right", fontsize=9, frameon=False)
        a.grid(alpha=0.25)

    labels = ["Held-out YEARS\n(2023-2025)", "Held-out PLACES\n(2 km squares)"]
    pool = {("held-out years", n): float(res[(res.test == "held-out years") & (res.model == n)
                                              & (res.part == "2023-2025 pooled")].roc_auc.iloc[0])
            for n in colour}
    for n in ("terrain + rain", "terrain only"):
        pool[("held-out places", n)] = float(res[(res.test == "held-out places") & (res.model == n)].roc_auc.iloc[0])
    w = 0.26
    for k, n in enumerate(colour):
        vals = [pool.get(("held-out years", n), np.nan), pool.get(("held-out places", n), np.nan)]
        xs = np.arange(2) + (k - 1) * w
        bars = ax[1, 0].bar(xs, vals, w * 0.92, color=colour[n], label=n)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax[1, 0].text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)
    ax[1, 0].axhline(0.5, ls="--", color="#aaaaaa")
    ax[1, 0].set_xticks(range(2), labels)
    ax[1, 0].set(ylim=(0.4, 1.05), ylabel="ROC-AUC", title="(c) ROC-AUC: the two tests (higher is better)")
    ax[1, 0].legend(loc="upper right", fontsize=9, frameon=False)
    ax[1, 0].grid(axis="y", alpha=0.25)

    order = shap_mean.index[::-1]
    ax[1, 1].barh([PLAIN[k] for k in order], shap_mean[order].values,
                  color=[RED if k in RAIN else GREEN for k in order])
    ax[1, 1].set(xlabel="Mean size of push on the answer (SHAP)", title="(d) Which columns matter most")
    ax[1, 1].text(0.97, 0.06, "green = terrain / buildings\nred = FNO rain", transform=ax[1, 1].transAxes,
                  ha="right", fontsize=9, color="#333333")
    ax[1, 1].grid(axis="x", alpha=0.25)
    for a in ax.ravel():
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("XGBoost flood test - Mumbai, 30 m cells, radar flood labels 2017-2025", fontsize=14, y=0.995)
    fig.text(0.5, 0.005, "HOW TO READ: the model is tested only on years or places it never saw. "
             "Blue above orange = the FNO rain helps. Blue not above grey (memory guess) = the model only remembers old flood spots.",
             ha="center", fontsize=9, color="#444444", wrap=True)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig_out = new_name(FIG / "xgb_eval_overview.png")
    fig.savefig(fig_out, dpi=150)

    print(f"\nSaved: {out_scores.relative_to(ROOT)}\nSaved: {shap_out.relative_to(ROOT)}"
          f"\nSaved: {fig_out.relative_to(ROOT)}\nSaved: {model_out.relative_to(ROOT)}")
    print("\nHOW TO READ")
    print(" - ROC-AUC: 0.5 is a coin toss, 1.0 is perfect. Look at the pooled lines.")
    print(" - 'terrain + rain' better than 'terrain only' = the FNO rain adds skill.")
    print(" - 'terrain + rain' not better than 'memory guess' = the model mostly remembers old flood places.")
    print(" - Held-out PLACES is the harder test: it asks if the model finds flood in areas it never saw.")
    print("RESULT: XGBOOST TESTED")
    print(f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()

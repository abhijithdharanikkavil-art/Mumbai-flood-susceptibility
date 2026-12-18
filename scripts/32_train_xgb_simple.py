"""Step 32: train XGBoost (simple). Run: .\.venv\Scripts\python.exe scripts\32_train_xgb_simple.py
Learn on 2017-2021, choose the cut point on 2022, test on 2023-2025 (years the model never saw).
Two models: terrain + FNO rain, and terrain only (does the rain help?).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
z = np.load(ROOT / "data/processed/xgb_table_yearly_rain.npz")
d = {k: z[k] for k in z.files}
terrain = ["elevation_m", "slope_deg", "twi", "dist_coast_m", "dist_river_m", "dist_road_m",
           "landcover", "building_fraction", "building_count"]
rain = ["rain_season_total_mm", "rain_max_1day_mm", "rain_max_3day_mm", "rain_days_ge_64mm"]
y, year = d["label"], d["year"]
train, val, test = (np.isin(year, g) for g in ([2017, 2018, 2019, 2020, 2021], [2022], [2023, 2024, 2025]))

# do the test years flood in the same places as the training years?
cell = d["row"].astype("int32") * 720 + d["col"]
seen = np.zeros(720 * 1392, bool)
seen[cell[train & (y == 1)]] = True
print(f"{100 * seen[cell[test & (y == 1)]].mean():.0f} % of the test-year flood cells were also flood cells in 2017-2021\n")

params = dict(objective="binary:logistic", eval_metric="aucpr", eta=0.05, max_depth=6,
              subsample=0.8, colsample_bytree=0.8, tree_method="hist")
keep = train & ((y == 1) | (np.random.default_rng(0).random(len(y)) < 0.1))   # all flood rows + 10 % of the rest

rows = []
for name, cols in {"terrain + rain": terrain + rain, "terrain only": terrain}.items():
    X = np.column_stack([d[c] for c in cols])
    bst = xgb.train(params, xgb.DMatrix(X[keep], y[keep]), 600, early_stopping_rounds=40, verbose_eval=False,
                    evals=[(xgb.DMatrix(X[val], y[val]), "val")])
    p = lambda m: bst.predict(xgb.DMatrix(X[m]), iteration_range=(0, bst.best_iteration + 1))
    prec, rec, thr = precision_recall_curve(y[val], p(val))
    cut = thr[np.argmax(2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12))]   # best F1 on 2022
    pt, hit = p(test), p(test) >= cut
    tp = (hit & (y[test] == 1)).sum()
    P, R = tp / max(hit.sum(), 1), tp / y[test].sum()
    rows.append(dict(model=name, trees=bst.best_iteration + 1, roc_auc=roc_auc_score(y[test], pt),
                     pr_auc=average_precision_score(y[test], pt), f1=2 * P * R / (P + R + 1e-12), precision=P, recall=R))
    if name == "terrain + rain":                               # SHAP: which columns matter most
        s = bst.predict(xgb.DMatrix(X[np.random.default_rng(2).choice(np.nonzero(test)[0], 100000, replace=False)]),
                        pred_contribs=True, iteration_range=(0, bst.best_iteration + 1))[:, :-1]
        shap = pd.Series(np.abs(s).mean(0), index=cols).sort_values(ascending=False)
        bst.save_model(str(ROOT / "outputs/models/xgb_simple_terrain_rain.json"))

res = pd.DataFrame(rows).round(3)
res.to_csv(ROOT / "outputs/tables/xgb_simple_scores.csv", index=False)
print("TEST YEARS 2023-2025 (never seen while learning)\n", res.to_string(index=False))
print("\nWHICH COLUMNS MATTER MOST (SHAP)\n", shap.round(3).to_string())
print("\nHOW TO READ: ROC-AUC 0.5 = coin toss, 1 = perfect. Rain helps if 'terrain + rain' beats 'terrain only'.")
print("RESULT: XGBOOST TESTED")

"""Step 33: flood SUSCEPTIBILITY map from the terrain-only XGBoost model.
Run: .\.venv\Scripts\python.exe scripts\33_susceptibility_map_terrain.py     (about 2 minutes)
  1. train the final model on ALL years 2017-2025 (9 terrain columns; the tests showed rain adds nothing)
  2. give every 30 m cell a probability = chance that radar flags it as flooded in a monsoon
  3. cut it into 5 classes; save two GeoTIFFs, a map with bar charts and a class table
Nothing existing is overwritten (a name that exists gets a time stamp).
"""
import time
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import xgboost as xgb
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
for sub in ("maps", "models", "tables"):
    (ROOT / "outputs" / sub).mkdir(parents=True, exist_ok=True)
stamp = lambda p: p if not p.exists() else p.with_name(f"{p.stem}_{time.strftime('%H%M%S')}{p.suffix}")

TERRAIN = ["elevation_m", "slope_deg", "twi", "dist_coast_m", "dist_river_m", "dist_road_m",
           "landcover", "building_fraction", "building_count"]
NEG_FRAC, TREES, CUTS = 0.10, 450, [0.001, 0.005, 0.02, 0.10]       # CUTS = class borders (probability)
NAMES = ["Very low", "Low", "Moderate", "High", "Very high"]
RANGES = ["< 0.1 %", "0.1 - 0.5 %", "0.5 - 2 %", "2 - 10 %", ">= 10 %"]
COLORS = ["#ffffb2", "#fecc5c", "#fd8d3c", "#f03b20", "#bd0026"]

z = np.load(ROOT / "data/processed/xgb_table_yearly_rain.npz")
d = {k: z[k] for k in z.files}
y, year = d["label"], d["year"]
X = np.column_stack([d[c] for c in TERRAIN])
cell = d["row"].astype("int32") * 720 + d["col"]

# 1. train on all years (all flood rows + 10 % of the no-flood rows)
keep = (y == 1) | (np.random.default_rng(0).random(len(y)) < NEG_FRAC)
params = dict(objective="binary:logistic", eta=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
              tree_method="hist", seed=0)
bst = xgb.train(params, xgb.DMatrix(X[keep], y[keep]), TREES)
bst.save_model(str(stamp(ROOT / "outputs/models/xgb_terrain_final.json")))

# 2. one probability per cell (the 430,646 cells once = rows of the first year)
one = year == year.min()
p = np.clip(bst.predict(xgb.DMatrix(X[one])), 1e-7, 1 - 1e-7)
o = NEG_FRAC * p / (1 - p)
p = o / (1 + o)                                            # undo the "only 10 % of no-flood rows" shortcut
cls = np.digitize(p, CUTS) + 1                             # class 1..5
rows, cols = d["row"][one].astype(int), d["col"][one].astype(int)

with rasterio.open(ROOT / "data/processed/train_domain_30m.tif") as s:
    prof, tf = s.profile, s.transform
H, W = prof["height"], prof["width"]
prob_map = np.full((H, W), -9999, "float32")
prob_map[rows, cols] = p
cls_map = np.zeros((H, W), "uint8")
cls_map[rows, cols] = cls
for name, arr, nodata in (("flood_susceptibility_terrain_30m", prob_map, -9999), ("flood_susceptibility_class_30m", cls_map, 0)):
    prof.update(dtype=arr.dtype.name, count=1, nodata=nodata, compress="deflate")
    with rasterio.open(stamp(ROOT / f"data/processed/{name}.tif"), "w", **prof) as s:
        s.write(arr, 1)

# 3. class table: area and how many of the radar-flagged flood cells each class holds
nflag = np.bincount(cell[y == 1], minlength=720 * 1392)[cell[one]]        # years each cell was flagged
n_cls = np.bincount(cls, minlength=6)[1:]
n_fl = np.bincount(cls, weights=nflag, minlength=6)[1:]
tab = pd.DataFrame({"class": NAMES, "probability": RANGES, "cells": n_cls, "area_km2": (n_cls * 900 / 1e6).round(1),
                    "pct_of_area": (100 * n_cls / len(p)).round(2),
                    "pct_of_flagged_flood_cells": (100 * n_fl / nflag.sum()).round(1),
                    "flagged_rate_pct": (100 * n_fl / np.maximum(n_cls * len(np.unique(year)), 1)).round(2)})
tab.to_csv(stamp(ROOT / "outputs/tables/flood_susceptibility_classes.csv"), index=False)
print(tab.to_string(index=False))
print("\nprobability of the 430,646 cells: median %.4f %% | 90th %.3f %% | 99th %.2f %% | max %.1f %%"
      % tuple(100 * np.percentile(p, [50, 90, 99, 100])))

# 4. picture: map (left) + two bar charts (right)
fig = plt.figure(figsize=(13, 9.5))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.5])
ax = fig.add_subplot(gs[:, 0])
ext = (tf.c, tf.c + W * tf.a, tf.f + H * tf.e, tf.f)
edge = gpd.read_file(ROOT / "data/raw/mumbai_boundary.gpkg").to_crs(32643)
edge.plot(ax=ax, color="#d9d9d9", edgecolor="none")                        # grey = inside Mumbai but not modelled
ax.imshow(np.ma.masked_equal(cls_map, 0), cmap=ListedColormap(COLORS), vmin=0.5, vmax=5.5, extent=ext,
          interpolation="nearest", zorder=2)                               # zorder 2 = drawn above the grey shape
edge.boundary.plot(ax=ax, color="black", lw=0.8, zorder=3)
ax.set_xlim(ext[0], ext[1])
ax.set_ylim(ext[2], ext[3])
ax.axis("off")
ax.set_title("Flood susceptibility (terrain-only XGBoost, 30 m)", fontsize=12)
ax.legend(handles=[Patch(color=c, label=f"{n}  ({r})") for n, r, c in zip(NAMES, RANGES, COLORS)][::-1]
          + [Patch(color="#d9d9d9", label="Not modelled")],
          loc="lower right", fontsize=8, frameon=False, title="Chance of a radar flood flag\nin one monsoon", title_fontsize=8)
for k, (col, title) in enumerate((("pct_of_area", "Share of Mumbai's modelled area (%)"),
                                  ("pct_of_flagged_flood_cells", "Share of the radar-flagged flood cells (%)"))):
    a = fig.add_subplot(gs[k, 1])
    a.barh(NAMES, tab[col], color=COLORS, edgecolor="#555555")             # Very low at the bottom, Very high on top
    for i, v in enumerate(tab[col]):
        a.text(v, i, f"  {v:.1f} %", va="center", fontsize=9)
    a.set_xlim(0, tab[col].max() * 1.18)
    a.set_title(title, fontsize=11)
    a.spines[["top", "right"]].set_visible(False)
fig.suptitle("Flood susceptibility map of Greater Mumbai", fontsize=15, y=0.98)
fig.text(0.5, 0.01, "HOW TO READ: each 30 m cell gets the chance that radar flags it as flooded in one monsoon, from terrain only.\n"
         "Good map = the dark classes cover a small area (top bar chart) but hold many flagged flood cells (bottom bar chart).\n"
         "Grey = water, wetland, mangrove (not modelled). Radar flood labels 2017-2025 are a proxy, not a flood survey.\n"
         "The model was trained on all these years, so the shares are in-sample; in the unseen-places test the ranking scored ROC-AUC 0.96.",
         ha="center", fontsize=8, color="#444444")
fig.tight_layout(rect=(0, 0.07, 1, 0.96))
out = stamp(ROOT / "outputs/maps/flood_susceptibility_terrain_map.png")
fig.savefig(out, dpi=200)
print(f"\nSaved the map: {out.relative_to(ROOT)}\nRESULT: MAP READY")

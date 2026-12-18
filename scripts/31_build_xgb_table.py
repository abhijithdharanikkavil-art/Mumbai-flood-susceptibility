"""Step 31 (XGBoost, part 1): build ONE simple table for XGBoost. No training here.

Run from the project folder (or press the Run button in VS Code - no extra words needed):
    .\.venv\Scripts\python.exe scripts\31_build_xgb_table.py

What one row of the table is
    one 30 m cell  x  one flood year (2017-2025)
What the columns are
    label        1 = radar saw flood in that cell in that monsoon, 0 = no flood
    9 terrain    elevation, slope, TWI, distance to coast / river / road, land cover,
                 building fraction, building count   (same every year)
    4 rain       made from the FROZEN FNO rain (raw output) for Jun-Sep of that year:
                 season total, wettest day, wettest 3 days in a row, number of days >= 64.5 mm
                 (the 4 IMD blocks over Mumbai each get their own numbers)
    year, row, col, block   only for bookkeeping (not used as model inputs)
Why rain is a yearly summary: our flood labels are ONE map per monsoon (the darkest radar
value of Jun-Sep), not one map per date. So the rain must also be one summary per monsoon.

It makes (nothing existing is changed or deleted)
    data/processed/xgb_table_yearly_rain.npz            the table (read by the next script)
    outputs/tables/xgb_table_yearly_rain_summary.csv    per year and IMD block: rain + flood counts
Options:  --tag era7_windq_2001 (rain run, default = the frozen one)   --force (rebuild; old copy kept)
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from pyproj import Transformer

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
LABELS = ROOT / "data" / "labels"
RAIN = ROOT / "data" / "rain"
TAB = ROOT / "outputs" / "tables"
TAB.mkdir(parents=True, exist_ok=True)

YEARS = list(range(2017, 2026))                 # years with cleaned radar labels
HEAVY = 64.5                                    # IMD "heavy rain" line, mm per day
RAIN_VAR = "fno_mm"                             # raw FNO output (better season totals than the mapped one)
SPLIT_NAME = {0: "train (in-sample)", 1: "validation", 2: "test"}
TERRAIN = [("elevation_m", "elevation_30m"), ("slope_deg", "slope_deg_30m"), ("twi", "twi_30m"),
           ("dist_coast_m", "dist_coast_m_30m"), ("dist_river_m", "dist_river_m_30m"),
           ("dist_road_m", "dist_road_m_30m"), ("landcover", "landcover_30m"),
           ("building_fraction", "building_fraction_30m"), ("building_count", "building_count_30m")]
RAIN_COLS = ["rain_season_total_mm", "rain_max_1day_mm", "rain_max_3day_mm", "rain_days_ge_64mm"]


def read_layer(path: Path):
    if not path.exists():
        raise SystemExit(f"Missing {path.relative_to(ROOT)} - run the earlier steps first.")
    with rasterio.open(path) as src:
        return src.read(1), src.transform


def season_features(r):
    """r = daily rain (days, 16, 16) -> four 16 x 16 maps."""
    r = np.nan_to_num(r)
    cs = np.concatenate([np.zeros((1,) + r.shape[1:]), np.cumsum(r, axis=0)], axis=0)
    roll3 = cs[3:] - cs[:-3]                    # rain of 3 days in a row
    return {"rain_season_total_mm": r.sum(0), "rain_max_1day_mm": r.max(0),
            "rain_max_3day_mm": roll3.max(0), "rain_days_ge_64mm": (r >= HEAVY).sum(0)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="era7_windq_2001")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_npz = PROC / "xgb_table_yearly_rain.npz"
    out_csv = TAB / "xgb_table_yearly_rain_summary.csv"
    if out_npz.exists() and not args.force:
        raise SystemExit(f"{out_npz.relative_to(ROOT)} already exists - nothing changed.\n"
                         "Use --force only if you want to build it again (the old file is kept).")

    # ---- 1. which cells are used
    dom_arr, tf = read_layer(PROC / "train_domain_30m.tif")
    rows, cols = np.nonzero(dom_arr == 1)
    n_cells = len(rows)
    print(f"Training area: {n_cells:,} cells of 30 m (land, without water / wetland / mangrove)")

    # ---- 2. terrain columns (same for every year)
    terrain = {}
    for col, fname in TERRAIN:
        a, _ = read_layer(PROC / f"{fname}.tif")
        a = a.astype("float32")
        a[a <= -9990] = np.nan                  # nodata of slope / TWI
        if col == "landcover":
            a[a == 0] = np.nan
        terrain[col] = a[rows, cols]

    # ---- 3. which IMD block each 30 m cell belongs to (nearest block centre)
    x = tf.c + (cols + 0.5) * tf.a
    y = tf.f + (rows + 0.5) * tf.e
    lon, lat = Transformer.from_crs("EPSG:32643", "EPSG:4326", always_xy=True).transform(x, y)
    pred_path = RAIN / f"fno_rain_predictions_{args.tag}.nc"
    if not pred_path.exists():
        raise SystemExit(f"Missing {pred_path.relative_to(ROOT)} - wrong --tag?")
    ds = xr.open_dataset(pred_path)
    ilat = np.abs(lat[:, None] - ds.lat.values[None, :]).argmin(axis=1)
    ilon = np.abs(lon[:, None] - ds.lon.values[None, :]).argmin(axis=1)
    block = (ilat * len(ds.lon) + ilon).astype("int16")
    blocks = sorted(set(block.tolist()))
    print(f"IMD blocks that cover Mumbai: {len(blocks)}")
    for b in blocks:
        i, j = divmod(b, len(ds.lon))
        print(f"   block {b:3d}: lat {ds.lat.values[i]:.2f}  lon {ds.lon.values[j]:.2f}  ->  {int((block == b).sum()):,} cells")

    # ---- 4. one block of rows per year
    years_of_time = ds.time.dt.year.values
    split_of_time = ds["split"].values
    parts, summary = [], []
    print("\nYear | rows     | flood cells | rate %  | FNO rain status")
    for yr in YEARS:
        lab_arr, _ = read_layer(LABELS / f"flood_clean_{yr}.tif")
        lab = lab_arr[rows, cols]
        keep = lab != 255                       # 255 = not modelled
        sel = years_of_time == yr
        if sel.sum() == 0:
            raise SystemExit(f"No rain days for {yr} in {pred_path.name}")
        r_fno = ds[RAIN_VAR].values[sel]
        r_obs = ds["obs_mm"].values[sel]
        f_fno, f_obs = season_features(r_fno), season_features(r_obs)
        status = SPLIT_NAME[int(np.bincount(split_of_time[sel].astype(int)).argmax())]
        n_flood = int((lab[keep] == 1).sum())
        print(f"{yr} | {int(keep.sum()):8,} | {n_flood:11,} | {100 * n_flood / keep.sum():6.3f}  | {status} ({int(sel.sum())} days)")

        part = {"year": np.full(keep.sum(), yr, "int16"), "row": rows[keep].astype("int16"),
                "col": cols[keep].astype("int16"), "block": block[keep], "label": lab[keep].astype("uint8")}
        for col, _ in TERRAIN:
            part[col] = terrain[col][keep]
        for col in RAIN_COLS:
            part[col] = f_fno[col][ilat, ilon][keep].astype("float32")
        parts.append(part)

        for b in blocks:                        # one summary line per year and block
            i, j = divmod(b, len(ds.lon))
            m = keep & (block == b)
            summary.append({"year": yr, "fno_status": status, "block": b, "lat": float(ds.lat.values[i]),
                            "lon": float(ds.lon.values[j]), "cells": int(m.sum()),
                            "flood_cells": int((lab[m] == 1).sum()),
                            **{c: round(float(f_fno[c][i, j]), 1) for c in RAIN_COLS},
                            "imd_season_total_mm": round(float(f_obs["rain_season_total_mm"][i, j]), 1),
                            "imd_max_1day_mm": round(float(f_obs["rain_max_1day_mm"][i, j]), 1)})

    table = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    n_rows = len(table["label"])

    # ---- 5. checks printed for you
    print(f"\nTable: {n_rows:,} rows, {int(table['label'].sum()):,} flood rows "
          f"({100 * table['label'].mean():.3f} %)")
    n_missing = {k: int(np.isnan(table[k]).sum()) for k in [c for c, _ in TERRAIN] + RAIN_COLS}
    n_missing = {k: v for k, v in n_missing.items() if v}
    if n_missing:
        print("Missing values (XGBoost can handle them):")
        for k, v in n_missing.items():
            print(f"   {k}: {v:,} missing")
    else:
        print("Missing values: none in any column")
    rain_part = np.stack([table[c] for c in RAIN_COLS], axis=1)
    n_distinct = len(np.unique(rain_part, axis=0))
    print(f"Rain columns take only {n_distinct} different combinations "
          f"({len(YEARS)} years x {len(blocks)} blocks), because IMD has few cells over Mumbai.")

    sm = pd.DataFrame(summary)
    print("\nRain of each year (mean of the 4 blocks), FNO raw vs IMD measured:")
    g = sm.groupby("year").agg(status=("fno_status", "first"), fno_total=("rain_season_total_mm", "mean"),
                               imd_total=("imd_season_total_mm", "mean"), fno_max1=("rain_max_1day_mm", "mean"),
                               imd_max1=("imd_max_1day_mm", "mean"), heavy_days=("rain_days_ge_64mm", "mean"))
    print(g.round(0).to_string())

    # ---- 6. save (an older table is renamed, never deleted)
    for old in (out_npz, out_csv):
        if old.exists():
            old.rename(old.with_name(old.name + time.strftime(".bak_%Y%m%d_%H%M%S")))
    np.savez_compressed(out_npz, **table)
    sm.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_npz.relative_to(ROOT)}  ({out_npz.stat().st_size / 1e6:.0f} MB)")
    print(f"Saved: {out_csv.relative_to(ROOT)}")
    print("\nHOW TO READ")
    print(" - Each row = one 30 m cell in one year. label = 1 means the radar saw flood there that monsoon.")
    print(" - Flood cells are very rare (a small fraction of one percent), so accuracy alone would be useless;")
    print("   the next step judges the model with ROC-AUC and F1 on a year it never saw.")
    print(" - FNO status: 2017-2018 are inside the years the FNO was trained on (in-sample), 2019-2020 are")
    print("   its validation years, 2021-2025 are its test years. We keep this in mind when we test XGBoost.")
    print("RESULT: TABLE READY")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"({time.time() - t0:.0f} s)")

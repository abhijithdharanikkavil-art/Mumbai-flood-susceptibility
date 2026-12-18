"""Step 11: clean the radar flood labels (no internet needed, runs in about 10 seconds).

Run from the project folder (or press the Run button in VS Code - no extra words needed):
    .\.venv\Scripts\python.exe scripts\10_clean_labels.py

What it does, in plain words
  1. Uses the monsoons 2017-2025 (2016 is dropped: only 1 radar image before and 1 after).
  2. Takes WATER, WETLAND and MANGROVE cells out of the training area. The radar flags
     seasonal ponds and creek mud in these classes, so the model would only learn "this is a pond".
  3. Prints how much that changes and WHERE the remaining flood squares are.
  4. Prints how rare the flood squares are (class balance) - needed for XGBoost later.

It makes
    data/processed/train_domain_30m.tif        1 = cell can be used for training, 0 = not used
    data/labels/flood_clean_<year>.tif         1 flood, 0 no flood, 255 = not modelled
    data/labels/flood_years_flagged_clean_30m.tif   in how many years each cell was flagged
    outputs/tables/flood_labels_clean_by_year.csv
    outputs/maps/flood_labels_clean_map.png    ONE map over Mumbai of the cleaned squares
Nothing already made is changed or deleted (the raw files flood_raw_<year>.tif stay as they are).
"""
from __future__ import annotations

import argparse
import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
LABELS = ROOT / "data" / "labels"
TAB = ROOT / "outputs" / "tables"
CRS = "EPSG:32643"
CELL = 30.0
CELL_KM2 = CELL * CELL / 1e6
for d in (LABELS, TAB):
    d.mkdir(parents=True, exist_ok=True)

USE_YEARS = list(range(2017, 2026))                    # 2016 dropped (1 + 1 radar images)
REMOVE = {80: "Water", 90: "Herbaceous wetland", 95: "Mangroves"}
WORLDCOVER = {10: "Tree cover", 20: "Shrubland", 30: "Grassland", 40: "Cropland", 50: "Built-up",
              60: "Bare / sparse", 70: "Snow / ice", 80: "Water", 90: "Herbaceous wetland",
              95: "Mangroves", 100: "Moss / lichen"}


def read_band(path: Path):
    if not path.exists():
        raise SystemExit(f"Missing {path.relative_to(ROOT)} - run the earlier steps first.")
    with rasterio.open(path) as src:
        return src.read(1), src.transform


def write_u8(path: Path, arr, transform, nodata=None) -> None:
    profile = dict(driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1, dtype="uint8",
                   crs=CRS, transform=transform, compress="deflate", nodata=nodata)
    with rasterio.open(path, "w", **profile) as out:
        out.write(arr.astype("uint8"), 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="*", type=int, default=USE_YEARS)
    args = ap.parse_args()

    land_raw, transform = read_band(PROC / "land_mask_30m.tif")
    land = land_raw == 1
    landcover, _ = read_band(PROC / "landcover_30m.tif")
    shape = land.shape

    years = [y for y in args.years if (LABELS / f"flood_raw_{y}.tif").exists()]
    missing = [y for y in args.years if y not in years]
    if missing:
        print(f"Label files not found for: {missing} (run 09_export_flood_labels.py first)")
    if not years:
        raise SystemExit("No label files found.")
    flood = {}
    for y in years:
        with rasterio.open(LABELS / f"flood_raw_{y}.tif") as src:
            flood[y] = src.read(1) == 1
    any_flood = np.any([flood[y] for y in years], axis=0)
    ever_land = any_flood & land

    remove = np.isin(landcover, list(REMOVE))
    train = land & ~remove

    # ---- 1. what is taken out
    print(f"\nYears used: {years[0]}-{years[-1]} ({len(years)} monsoons)")
    print(f"Model area (land, no tidal water): {land.sum():,} cells = {land.sum() * CELL_KM2:.0f} km2")
    print("\n1. Taken out of the training area")
    print("   land cover            cells    flagged in any year   share of all flagged cells")
    removed_flagged = 0
    for code, name in REMOVE.items():
        sel = land & (landcover == code)
        n_flag = int((sel & any_flood).sum())
        removed_flagged += n_flag
        print(f"   {name:<20} {int(sel.sum()):>8,} {n_flag:>12,} {100 * n_flag / max(1, ever_land.sum()):>20.1f} %")
    print(f"   -> training area: {train.sum():,} cells = {train.sum() * CELL_KM2:.0f} km2 "
          f"({100 * train.sum() / land.sum():.1f} % of the model area); "
          f"{100 * removed_flagged / max(1, ever_land.sum()):.1f} % of the flagged cells are removed")

    # ---- 2. per year
    rows = []
    for y in years:
        raw_n, clean_n = int((flood[y] & land).sum()), int((flood[y] & train).sum())
        rows.append(dict(year=y, raw_km2=round(raw_n * CELL_KM2, 2), clean_km2=round(clean_n * CELL_KM2, 2),
                         positive_cells=clean_n, positive_rate_pct=round(100 * clean_n / train.sum(), 3)))
    table = pd.DataFrame(rows)
    table.to_csv(TAB / "flood_labels_clean_by_year.csv", index=False)
    print("\n2. Flooded area per monsoon, before and after cleaning")
    print(table.to_string(index=False))

    # ---- 3. where are the remaining squares
    freq = np.sum([flood[y] & train for y in years], axis=0).astype("uint8")
    ever = (freq > 0) & train
    print(f"\n3. Remaining flagged cells: {int(ever.sum()):,} in any year, "
          f"{int(((freq >= 3) & train).sum()):,} in 3 or more years, "
          f"{int(((freq >= len(years)) & train).sum()):,} in every year")
    print("   land cover            flagged    all training cells    (flagged / all)")
    for code in sorted(WORLDCOVER):
        if code in REMOVE:
            continue
        a = float((landcover[ever] == code).mean() * 100) if ever.any() else 0.0
        b = float((landcover[train] == code).mean() * 100)
        if a > 0 or b > 0.05:
            print(f"   {WORLDCOVER[code]:<20} {a:8.1f} % {b:12.1f} %        x{(a / b if b else 0):.1f}")

    # ---- 4. class balance
    pos = int(sum((flood[y] & train).sum() for y in years))
    total = int(train.sum()) * len(years)
    print("\n4. How rare are flood squares (every cell in every year is one example)")
    print(f"   examples: {total:,}   flood: {pos:,} ({100 * pos / total:.3f} %)   "
          f"no flood per flood: {(total - pos) / max(1, pos):.0f}")
    print("   -> XGBoost needs class weights; judge it with ROC-AUC, PR-AUC and F1, never plain accuracy.")

    # ---- save
    write_u8(PROC / "train_domain_30m.tif", train.astype("uint8"), transform)
    for y in years:
        out = np.where(train, flood[y].astype("uint8"), 255)
        write_u8(LABELS / f"flood_clean_{y}.tif", out, transform, nodata=255)
    write_u8(LABELS / "flood_years_flagged_clean_30m.tif", np.where(train, freq, 0), transform)
    print(f"\nsaved: {PROC / 'train_domain_30m.tif'}")
    print(f"saved: {len(years)} files flood_clean_<year>.tif and flood_years_flagged_clean_30m.tif in {LABELS}")
    print(f"saved: {TAB / 'flood_labels_clean_by_year.csv'}")

    # ---- one map over Mumbai (re-uses the map function of script 09)
    try:
        spec = importlib.util.spec_from_file_location("export09", Path(__file__).with_name("09_export_flood_labels.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        out_map = mod.make_map(years, freq, train, shape, transform, name="flood_labels_clean_map.png",
                               note="after cleaning: water, wetland and mangrove removed")
        print(f"saved: {out_map}")
    except Exception as err:
        print(f"(the map could not be made: {' '.join(str(err).split())[:300]})")


if __name__ == "__main__":
    main()

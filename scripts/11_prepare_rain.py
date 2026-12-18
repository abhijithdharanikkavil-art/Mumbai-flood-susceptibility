"""Step 12: cut the Mumbai-Konkan rain box out of the IMD daily rain files (no download needed).

Run from the project folder (or press the Run button in VS Code - no extra words needed):
    .\.venv\Scripts\python.exe scripts\11_prepare_rain.py

The IMD 0.25 degree daily rain files (1981-2023, one .grd file per year, all India) are already on
your PC from your earlier projects. This script only READS them (it never changes or moves them).
It looks in these folders, in this order, and takes each year from the first folder that has it:
    data/rain/raw_imd/rain                                  (this project - for files you add later)
    F:/CAT_MODELING/Extended_project/Data/raw_imd/rain
    F:/CAT_MODELING/Mumbai_CAT_flood project_FNO/Data/rainfall/rain

It makes
    data/rain/imd_konkan_box.nc               daily rain (mm) on a 16 x 16 grid of 0.25 degree cells
    outputs/tables/rain_mumbai_by_year.csv    Jun-Sep total, biggest 1-day and 3-day rain, heavy days
    outputs/figures/rain_box_overview.png     the box map and the Jun-Sep rain of each year at Mumbai

IMD file format: float32, days x 129 latitudes (6.5 to 38.5) x 135 longitudes (66.5 to 100.0), step 0.25,
-999 = no data. IMD rain is measured over land only, so the sea cells of the box are empty.
IMD "day D" = the 24 hours ending 08:30 IST of day D (so the 26 July 2005 deluge shows on 27 July).
"""
from __future__ import annotations

import argparse
import calendar
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.patches import Rectangle

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RAIN = ROOT / "data" / "rain"
TAB = ROOT / "outputs" / "tables"
FIG = ROOT / "outputs" / "figures"
for d in (RAIN, TAB, FIG):
    d.mkdir(parents=True, exist_ok=True)

SRC_DIRS = [RAIN / "raw_imd" / "rain",
            Path(r"F:\CAT_MODELING\Extended_project\Data\raw_imd\rain"),
            Path(r"F:\CAT_MODELING\Mumbai_CAT_flood project_FNO\Data\rainfall\rain")]
NLAT, NLON, LAT0, LON0, STEP = 129, 135, 6.5, 66.5, 0.25      # the IMD 0.25 degree grid
BOX_LON0, BOX_LAT0, N = 72.0, 17.25, 16                       # centres of the first cell of the box
MUMBAI = (72.766, 18.882, 72.992, 19.280)                     # lon min, lat min, lon max, lat max
LABEL_YEARS = list(range(2017, 2026))                         # years that have radar flood labels
HEAVY, VERY_HEAVY = 64.5, 115.6                               # IMD "heavy" and "very heavy" rain, mm/day


def find_year_file(year: int, dirs: list[Path]):
    for d in dirs:
        f = d / f"{year}.grd"
        if f.exists():
            return f
    return None


def read_box(path: Path, year: int):
    """The 16 x 16 box of one year as (days, 16, 16) float32, or None if the file looks wrong."""
    days = 366 if calendar.isleap(year) else 365
    if path.stat().st_size != days * NLAT * NLON * 4:
        print(f"   {year}: {path} has an unexpected size - skipped")
        return None
    i0, j0 = round((BOX_LAT0 - LAT0) / STEP), round((BOX_LON0 - LON0) / STEP)
    raw = np.memmap(path, dtype="<f4", mode="r", shape=(days, NLAT, NLON))
    box = np.array(raw[:, i0:i0 + N, j0:j0 + N], dtype="float32")
    box[box < -900] = np.nan
    return box


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, default=1981)
    ap.add_argument("--last", type=int, default=2025)
    ap.add_argument("--src", nargs="*", help="folder(s) with <year>.grd files (replaces the default list)")
    args = ap.parse_args()
    dirs = [Path(p) for p in args.src] if args.src else SRC_DIRS

    print("Looking for IMD files in:")
    for d in dirs:
        print(f"   {'found  ' if d.exists() else 'missing'}  {d}")
    pieces, times, used = [], [], []
    for year in range(args.first, args.last + 1):
        f = find_year_file(year, dirs)
        if f is None:
            continue
        box = read_box(f, year)
        if box is None:
            continue
        pieces.append(box)
        times.append(pd.date_range(f"{year}-01-01", periods=len(box)))
        used.append(year)
    if not used:
        raise SystemExit("No IMD .grd files found. Put <year>.grd files in data\\rain\\raw_imd\\rain "
                         "or pass --src FOLDER.")
    data = np.concatenate(pieces)
    time = times[0].append(times[1:]) if len(times) > 1 else times[0]
    lat = BOX_LAT0 + STEP * np.arange(N)
    lon = BOX_LON0 + STEP * np.arange(N)
    print(f"\nYears read: {used[0]}-{used[-1]} ({len(used)} years, {len(time):,} days)")
    gaps = [y for y in range(used[0], used[-1] + 1) if y not in used]
    if gaps:
        print(f"Years missing inside that range: {gaps}")
    no_rain_file = [y for y in LABEL_YEARS if y not in used]
    if no_rain_file:
        print(f"Flood-label years with NO rain file yet: {no_rain_file}")

    ds = xr.Dataset({"rain": (("time", "lat", "lon"), data)},
                    coords={"time": time, "lat": lat, "lon": lon})
    ds["rain"].attrs = {"units": "mm/day", "long_name": "IMD gridded daily rainfall 0.25 deg",
                        "note": "NaN = no data (IMD covers land only). Day D = 24 h ending 08:30 IST of D."}
    out_nc = RAIN / "imd_konkan_box.nc"
    ds.to_netcdf(out_nc)
    print(f"saved: {out_nc}  ({out_nc.stat().st_size / 1e6:.1f} MB)")

    mean_field = np.nanmean(data, axis=0)
    has_data = np.isfinite(data).mean(axis=0)
    print(f"Box: lon {lon[0]}-{lon[-1]}, lat {lat[0]}-{lat[-1]} (cell centres), 16 x 16 = {N * N} cells; "
          f"{100 * (has_data < 0.5).mean():.0f} % of the cells have no data (sea)")

    # ---- the IMD cells that cover Mumbai
    lon_ok = (lon + STEP / 2 > MUMBAI[0]) & (lon - STEP / 2 < MUMBAI[2])
    lat_ok = (lat + STEP / 2 > MUMBAI[1]) & (lat - STEP / 2 < MUMBAI[3])
    cells = [(la, lo) for la in lat[lat_ok] for lo in lon[lon_ok]]
    print(f"\nMumbai is covered by {len(cells)} IMD cells (centres lat, lon): "
          + ", ".join(f"({a:.2f}, {b:.2f})" for a, b in cells))
    print("   -> the whole city gets almost the same rain number; the 30 m features, not the rain, "
          "separate one street from another.")
    mum = np.nanmean(data[:, lat_ok][:, :, lon_ok].reshape(len(time), -1), axis=1)
    mum = pd.Series(mum, index=time, name="mumbai_mm")

    # ---- per-year numbers
    rows = []
    for year in used:
        s = mum[str(year)]
        monsoon = s[f"{year}-06-01":f"{year}-09-30"]
        three = monsoon.rolling(3).sum()
        rows.append(dict(year=year, junsep_total_mm=round(float(monsoon.sum()), 0),
                         max_1day_mm=round(float(monsoon.max()), 1), max_1day_date=str(monsoon.idxmax().date()),
                         max_3day_mm=round(float(three.max()), 1),
                         days_heavy_64mm=int((monsoon >= HEAVY).sum()),
                         days_very_heavy_116mm=int((monsoon >= VERY_HEAVY).sum()),
                         has_flood_labels=year in LABEL_YEARS))
    table = pd.DataFrame(rows)
    table.to_csv(TAB / "rain_mumbai_by_year.csv", index=False)
    print("\nMumbai rain (average of its IMD cells) in June-September of each year with flood labels:")
    show = table[table["has_flood_labels"]]
    print((show if len(show) else table.tail(9)).drop(columns="has_flood_labels").to_string(index=False))
    print(f"\nAll {len(table)} years: Jun-Sep total median {table['junsep_total_mm'].median():.0f} mm, "
          f"range {table['junsep_total_mm'].min():.0f}-{table['junsep_total_mm'].max():.0f} mm")
    top = mum.sort_values(ascending=False).head(5)
    print("Five wettest days in the record at Mumbai: "
          + ", ".join(f"{d.date()} {v:.0f} mm" for d, v in top.items()))
    print(f"saved: {TAB / 'rain_mumbai_by_year.csv'}")

    # ---- picture
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.6), dpi=130, gridspec_kw={"width_ratios": [1, 1.5]})
    mon = data[(time.month >= 6) & (time.month <= 9)]
    field = np.nanmean(mon, axis=0) * 122                     # average Jun-Sep total, mm
    ext = (lon[0] - STEP / 2, lon[-1] + STEP / 2, lat[0] - STEP / 2, lat[-1] + STEP / 2)
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#d9d9d9")
    im = a1.imshow(np.ma.masked_invalid(field), origin="lower", extent=ext, cmap=cmap)
    a1.add_patch(Rectangle((MUMBAI[0], MUMBAI[1]), MUMBAI[2] - MUMBAI[0], MUMBAI[3] - MUMBAI[1],
                           fill=False, edgecolor="#d7191c", lw=2))
    a1.annotate("Mumbai", (MUMBAI[0], MUMBAI[3]), (MUMBAI[0] - 0.9, MUMBAI[3] + 0.8), color="#d7191c",
                arrowprops=dict(arrowstyle="-", color="#d7191c"), fontsize=10)
    a1.set_title("Average June-September rain, mm  (grey = no data, sea)", fontsize=10)
    a1.set_xlabel("longitude")
    a1.set_ylabel("latitude")
    fig.colorbar(im, ax=a1, fraction=0.046, pad=0.03)
    colours = ["#2b6cb0" if lab else "#bcc9d9" for lab in table["has_flood_labels"]]
    a2.bar(table["year"], table["junsep_total_mm"], color=colours)
    a2.axhline(table["junsep_total_mm"].median(), color="#444444", ls="--", lw=1)
    a2.set_title("Mumbai June-September rain per year, mm  (dark = years with flood labels)", fontsize=10)
    a2.set_xlabel("year")
    a2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "rain_box_overview.png")
    plt.close(fig)
    print(f"saved: {FIG / 'rain_box_overview.png'}")


if __name__ == "__main__":
    main()

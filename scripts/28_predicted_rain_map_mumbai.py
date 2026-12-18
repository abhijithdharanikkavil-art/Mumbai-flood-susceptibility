r"""Step 28: MAP of the rain PREDICTED by the frozen FNO over Greater Mumbai (same style as the earlier IMD rain map).

WHAT YOU GET.  One picture, two panels, on the same Mumbai map as before (outline, building density, roads, rivers, names):
    left  : average June-September rain, predicted by the FNO for the test years 2021-2025
    right : the single wettest day the FNO predicted in 2021-2025, with its date
Each IMD cell (0.25 degree, about 27 km) is one coloured block, because the FNO predicts on that grid:
    yellow = less rain,  teal = moderate rain,  dark blue = more rain      (lowest / middle / highest third of Mumbai's own range)
The bold number in a block is the PREDICTED rain (mm). The small grey number under it is what IMD actually measured
for the same years / the same day, so you can see how close the prediction is.

TWO PICTURES (both made in one run):
    raw      the FNO output as it comes out of the model
    mapped   after quantile mapping (the curve of the frozen model, learned on 2019-2020)

Reads  : data/rain/fno_rain_predictions_<tag>.nc, outputs/models/fno_rain_qm_<tag>.npz, and the Mumbai layers made by earlier steps
         (data/raw/mumbai_boundary.gpkg, data/processed/building_fraction_30m.tif, osm_for_qgis.gpkg, osm/mumbai_osm.gpkg).  Only reads.
Writes : outputs/maps/fno_predicted_rain_map_<tag>_raw.png   and   ..._mapped.png      (NEW names, nothing earlier is touched)

Run with no options (VS Code Run button works too): the frozen wind + humidity model (era7_windq_2001).
Options:  --tag r2b_resid     another model          --only raw  /  --only mapped     one picture only
"""
from __future__ import annotations

import argparse
import importlib.util
import textwrap
import time
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from shapely.geometry import box

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
_spec = importlib.util.spec_from_file_location("rain13", HERE / "13_rain_over_mumbai_map.py")      # reuse the base-map helpers of step 13
r13 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r13)

DATA = ROOT / "data" / "rain"
MODELS = ROOT / "outputs" / "models"
MAPS = ROOT / "outputs" / "maps"
DEFAULT_TAG = "era7_windq_2001"
COLOURS = ["#F6E7A3", "#62C4C1", "#4B4AA8"]          # less / moderate / more  (yellow, teal, dark blue - like the earlier block map)
NAMES = {
    "era7_windq_2001": "frozen FNO + ERA5 wind and humidity at 850 hPa (trained 2001-2018)",
    "era0_ctrl_2001": "control FNO, no extra input (trained 2001-2018)",
    "r2b_resid": "model E, rain history only (trained 1981-2018)",
}


def apply_qm(x, pq, oq):
    """Quantile mapping, same rule as script 17."""
    y = np.interp(x, pq, oq)
    hi = x > pq[-1]
    y[hi] = oq[-1] + (x[hi] - pq[-1])
    return y


def save_png(fig, name):
    png = MAPS / name
    try:
        fig.savefig(png, dpi=140)
    except OSError as err:                                                       # e.g. the old picture is open in another program
        png = MAPS / f"{Path(name).stem}_{time.strftime('%H%M%S')}.png"
        print(f"  Note: {name} could not be written ({err.__class__.__name__}); saved as {png.name} instead.")
        fig.savefig(png, dpi=140)
    return png


def draw(gdf, city, frac, frac_ext, roads, water, places, tag, kind, years, day_label, fname):
    fig, axes = plt.subplots(1, 2, figsize=(14, 12.6))
    panels = [("pred_mean", "true_mean", f"Average June-September rain predicted by the FNO, {years}"),
              ("pred_day", "true_day", f"Wettest day predicted by the FNO ({day_label})")]
    for ax, (pc, tc, title) in zip(axes, panels):
        r13.draw_base(ax, city, frac, frac_ext, roads, water, places)
        cls = r13.classify(gdf[pc].to_numpy())
        for (_, r), c in zip(gdf.iterrows(), cls):
            gpd.GeoSeries([r.geometry], crs=r13.CRS).plot(ax=ax, color=COLOURS[c], alpha=0.8, zorder=1.5)       # under the building shading
            gpd.GeoSeries([r.geometry], crs=r13.CRS).boundary.plot(ax=ax, color="#222222", linewidth=0.8, linestyle="--", zorder=7.5)
            p = r.geometry.representative_point()
            ax.text(p.x, p.y, f"{r[pc]:,.0f} mm", fontsize=11, fontweight="bold", ha="center", va="center", zorder=9, path_effects=r13.halo())
            ax.text(p.x, p.y - 2300, f"(IMD measured: {r[tc]:,.0f} mm)", fontsize=7.5, color="#444444", ha="center", va="center",
                    zorder=9, path_effects=r13.halo())
        handles = []
        for k in range(3):
            vals = sorted({round(float(v)) for v, c in zip(gdf[pc], cls) if c == k})
            if vals:
                handles.append(Patch(facecolor=COLOURS[k], edgecolor="#777777", label=f"{r13.NAMES[k]}: {', '.join(f'{v:,}' for v in vals)} mm"))
        handles += [Line2D([0], [0], color="#b0a58f", lw=1.2, label="Main roads"),
                    Line2D([0], [0], color="#3b8bc2", lw=1.2, label="Rivers and drains"),
                    Patch(facecolor="#8c8c8c", label="Built-up (building density)"),
                    Line2D([0], [0], color="#222222", lw=1, ls="--", label="IMD cell edge")]
        ax.legend(handles=handles, loc="lower right", fontsize=8, framealpha=0.93)
        ax.set_xlim(frac_ext[0], frac_ext[1])
        ax.set_ylim(frac_ext[2], frac_ext[3])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_title(title, fontsize=11)
    fig.suptitle("Where the FNO predicts more and less rain over Greater Mumbai", fontsize=14, fontweight="bold", y=0.995)
    fig.text(0.5, 0.962, f"{NAMES.get(tag, tag)}   |   {'raw model output' if kind == 'raw' else 'after quantile mapping'}   |   test years, never used in training",
             ha="center", fontsize=10.5)
    note = ("Bold number = predicted rain; small grey number = what IMD measured (same years / same day). IMD has only a few 0.25 degree cells "
            "(about 27 km) over Mumbai, so the straight block edges are the data grid, not real changes. Colours = lowest / middle / highest "
            "third of Mumbai's own predicted range.")
    fig.text(0.5, 0.012, "\n".join(textwrap.wrap(note, 190)), ha="center", fontsize=8, color="#444444", linespacing=1.4)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.05, wspace=0.04)
    png = save_png(fig, fname)
    plt.close(fig)
    return png


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--only", choices=["raw", "mapped"], default=None)
    args = ap.parse_args()
    tag = args.tag
    MAPS.mkdir(parents=True, exist_ok=True)

    p = DATA / f"fno_rain_predictions_{tag}.nc"
    if not p.exists():
        raise SystemExit(f"{p.name} not found in data/rain - nothing to draw. Check the tag name (default {DEFAULT_TAG}).")
    for need in (r13.BOUNDARY, r13.PROC / "building_fraction_30m.tif"):
        if not need.exists():
            raise SystemExit(f"Missing {need.relative_to(ROOT)} - run the earlier steps first.")

    ds = xr.open_dataset(p)
    obs, fno = ds["obs_mm"].values, ds["fno_mm"].values
    split = ds["split"].values
    when = pd.DatetimeIndex(ds["time"].values)
    lat, lon = ds["lat"].values, ds["lon"].values
    ds.close()
    te = split == 2
    if te.sum() == 0:
        raise SystemExit("This prediction file has no test days (split 2) - nothing to draw.")
    dates = when[te]
    yrs = sorted(set(dates.year))
    n_years = len(yrs)
    years = f"{yrs[0]}-{yrs[-1]}"
    if len(dates) != 122 * n_years:
        print(f"Note: {len(dates)} test days for {n_years} years (122 per year expected); the averages use the days that exist.")

    # ---- the IMD cells that touch Mumbai (same rule as step 13)
    cells = [(i, j) for i, la in enumerate(lat) for j, lo in enumerate(lon)
             if (lo + r13.STEP / 2 > r13.MUMBAI[0] and lo - r13.STEP / 2 < r13.MUMBAI[2] and la + r13.STEP / 2 > r13.MUMBAI[1]
                 and la - r13.STEP / 2 < r13.MUMBAI[3] and np.isfinite(obs[0, i, j]))]
    if not cells:
        raise SystemExit("No rain cells over Mumbai found in the prediction file.")
    ii, jj = [c[0] for c in cells], [c[1] for c in cells]
    o_te = obs[te][:, ii, jj]                                                   # (days, cells)

    versions = {"raw": fno[te][:, ii, jj]}
    qm = MODELS / f"fno_rain_qm_{tag}.npz"
    if qm.exists():
        z = np.load(qm)
        versions["mapped"] = apply_qm(versions["raw"], z["pred_quantiles"], z["obs_quantiles"])
    else:
        print(f"Note: {qm.name} not found, so the 'mapped' picture is skipped.")
    if args.only:
        versions = {k: v for k, v in versions.items() if k == args.only}
        if not versions:
            raise SystemExit(f"--only {args.only}: that version is not available for {tag}.")

    # ---- Mumbai outline, cells cut to the outline, base layers
    city = gpd.read_file(r13.BOUNDARY).to_crs(r13.CRS)
    city_geom = city.union_all()
    blocks = []
    for i, j in cells:
        cell = gpd.GeoSeries([box(lon[j] - r13.STEP / 2, lat[i] - r13.STEP / 2, lon[j] + r13.STEP / 2, lat[i] + r13.STEP / 2)],
                             crs="EPSG:4326").to_crs(r13.CRS).iloc[0]
        blocks.append(cell.intersection(city_geom))
    with rasterio.open(r13.PROC / "building_fraction_30m.tif") as src:
        frac = src.read(1)
        b = src.bounds
    frac_ext = (b.left, b.right, b.bottom, b.top)
    osm = r13.PROC / "osm_for_qgis.gpkg"
    roads, water = r13.read_layer(osm, "roads_major"), r13.read_layer(osm, "waterways")
    places = r13.read_layer(r13.RAW / "osm" / "mumbai_osm.gpkg", "places")
    if places is not None and "place" in places:
        places = places[places["place"].isin(["suburb", "town", "city"])]

    true_mean = o_te.sum(axis=0) / n_years
    for kind, pred in versions.items():
        k = int(np.argmax(pred.mean(axis=1)))                                   # the day with the most predicted rain (average of the cells)
        day = dates[k]
        gdf = gpd.GeoDataFrame(
            {"lat": [float(lat[i]) for i, _ in cells], "lon": [float(lon[j]) for _, j in cells],
             "pred_mean": pred.sum(axis=0) / n_years, "true_mean": true_mean, "pred_day": pred[k], "true_day": o_te[k]},
            geometry=blocks, crs=r13.CRS)
        gdf = gdf[~gdf.geometry.is_empty].reset_index(drop=True)
        gdf["share_pct"] = gdf.geometry.area / city_geom.area * 100
        print(f"=== {kind.upper()} ({'model output as it is' if kind == 'raw' else 'after quantile mapping'}) ===")
        show = gdf.drop(columns="geometry").rename(columns={"pred_mean": "pred_Jun-Sep_mm", "true_mean": "IMD_Jun-Sep_mm",
                                                           "pred_day": f"pred_{day.date()}_mm", "true_day": f"IMD_{day.date()}_mm"})
        print(show.round({"lat": 2, "lon": 2, "share_pct": 0, "pred_Jun-Sep_mm": 0, "IMD_Jun-Sep_mm": 0,
                          f"pred_{day.date()}_mm": 0, f"IMD_{day.date()}_mm": 0}).to_string(index=False))
        png = draw(gdf, city, frac, frac_ext, roads, water, places, tag, kind, years, str(day.date()), f"fno_predicted_rain_map_{tag}_{kind}.png")
        print(f"  Saved: outputs/maps/{png.name}\n")


if __name__ == "__main__":
    main()

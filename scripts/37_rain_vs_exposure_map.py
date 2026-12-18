r"""Step 37: rain PREDICTED by the FNO next to rain MEASURED by IMD, over the Mumbai map, with the most exposed buildings as red dots.
Run: .\.venv\Scripts\python.exe scripts\37_rain_vs_exposure_map.py       (about 1 minute; the VS Code Run button works too)
Options: --date 2025-08-20   any June-September day (default = the wettest day the FNO predicted in the test years 2021-2025)
         --average           average June-September rain of 2021-2025 instead of one day

LEFT  panel = rain PREDICTED by the frozen FNO      RIGHT panel = rain MEASURED by IMD (same colour scale)
Both panels: the 4 IMD rain blocks over Mumbai (yellow = less rain, dark blue = more), ward lines and names,
and red dots = the buildings most exposed by terrain (top 10 %, step 36), darker red = more severe ward.
The red dots are the same in both panels: the flood model uses terrain only, so they do not change with the rain.
Only reads earlier files; writes ONE new picture: outputs/maps/rain_vs_exposure_map_<day or average>.png
"""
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
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from shapely.geometry import box

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location("rain13", HERE / "13_rain_over_mumbai_map.py")      # base-map helpers of step 13
r13 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r13)
stamp = lambda p: p if not p.exists() else p.with_name(f"{p.stem}_{time.strftime('%H%M%S')}{p.suffix}")
latest = lambda pat: max((ROOT / "data/processed").glob(pat), key=lambda p: p.stat().st_mtime)

TAG = "era7_windq_2001"                                                   # the frozen FNO
CMAP = LinearSegmentedColormap.from_list("rain", ["#F6E7A3", "#62C4C1", "#4B4AA8"])      # yellow - teal - dark blue
SEV = ["Low", "Moderate", "High", "Very high"]
SEV_RED = ["#fcae91", "#fb6a4a", "#de2d26", "#a50f15"]
STATUS = {0: "train year (in-sample)", 1: "validation year", 2: "test year (never used in training)"}

ap = argparse.ArgumentParser()
ap.add_argument("--date", default=None)
ap.add_argument("--average", action="store_true")
args = ap.parse_args()

# ---- rain: predicted and measured on the IMD cells that touch Mumbai
ds = xr.open_dataset(ROOT / f"data/rain/fno_rain_predictions_{TAG}.nc")
fno, obs, split = ds["fno_mm"].values, ds["obs_mm"].values, ds["split"].values
when, lat, lon = pd.DatetimeIndex(ds["time"].values), ds["lat"].values, ds["lon"].values
ds.close()
S, M = r13.STEP / 2, r13.MUMBAI
cells = [(i, j) for i, la in enumerate(lat) for j, lo in enumerate(lon)
         if lo + S > M[0] and lo - S < M[2] and la + S > M[1] and la - S < M[3] and np.isfinite(obs[0, i, j])]
ii, jj = [c[0] for c in cells], [c[1] for c in cells]
te = split == 2
if args.average:
    n_years = len(set(when[te].year))
    pred, true = fno[te][:, ii, jj].sum(0) / n_years, obs[te][:, ii, jj].sum(0) / n_years
    what, status, unit, fname = f"Average June-September rain, {when[te].year.min()}-{when[te].year.max()}", "test years (never used in training)", \
        "Rain per June-September season (mm)", "rain_vs_exposure_map_average"
else:
    if args.date:
        hit = np.nonzero(when == pd.Timestamp(args.date))[0]
        if len(hit) == 0:
            raise SystemExit(f"{args.date} is not in the file (only June-September days of 2001-2025).")
        k = int(hit[0])
    else:
        k = int(np.nonzero(te)[0][np.argmax(fno[te][:, ii, jj].mean(1))])     # wettest predicted test day
    pred, true = fno[k, ii, jj], obs[k, ii, jj]
    what, status, unit, fname = f"Rain on {when[k].date()}", STATUS[int(split[k])], "Rain on that day (mm)", f"rain_vs_exposure_map_{when[k].date()}"

# ---- Mumbai layers
city = gpd.read_file(r13.BOUNDARY).to_crs(r13.CRS)
city_geom = city.union_all()
blocks = [gpd.GeoSeries([box(lon[j] - S, lat[i] - S, lon[j] + S, lat[i] + S)], crs="EPSG:4326").to_crs(r13.CRS).iloc[0].intersection(city_geom)
          for i, j in cells]
keep = [n for n, b in enumerate(blocks) if not b.is_empty]
blocks, pred, true = [blocks[n] for n in keep], pred[keep], true[keep]
lat_b, lon_b = [lat[cells[n][0]] for n in keep], [lon[cells[n][1]] for n in keep]
with rasterio.open(r13.PROC / "building_fraction_30m.tif") as src:
    frac, b = src.read(1), src.bounds
frac_ext = (b.left, b.right, b.bottom, b.top)
osm = r13.PROC / "osm_for_qgis.gpkg"
roads, water = r13.read_layer(osm, "roads_major"), r13.read_layer(osm, "waterways")
places = r13.read_layer(r13.RAW / "osm" / "mumbai_osm.gpkg", "places")
if places is not None and "place" in places:
    places = places[places["place"].isin(["suburb", "town", "city"])]
wards = gpd.read_file(latest("wards_relative_exposure*.gpkg")).to_crs(r13.CRS)
pts = gpd.read_file(latest("buildings_most_exposed_points*.gpkg")).to_crs(r13.CRS)
pts["severity"] = pts["ward"].map(dict(zip(wards["ward"], wards["severity"])))

print(f"{what}   |   FNO status: {status}")
print(pd.DataFrame({"lat": lat_b, "lon": lon_b, "FNO_mm": pred.round(0), "IMD_mm": true.round(0),
                    "FNO_minus_IMD": (pred - true).round(0)}).to_string(index=False))
print(f"{len(pts):,} red dots = most exposed buildings")

# ---- picture
norm = Normalize(0, max(pred.max(), true.max()) * 1.05)
fig, axes = plt.subplots(1, 2, figsize=(14, 12.6))
for ax, vals, title in zip(axes, (pred, true), ("Rain PREDICTED by the FNO", "Rain MEASURED by IMD")):
    r13.draw_base(ax, city, frac, frac_ext, roads, water, places)
    for blk, v in zip(blocks, vals):
        gpd.GeoSeries([blk], crs=r13.CRS).plot(ax=ax, color=CMAP(norm(v)), alpha=0.85, zorder=1.5)
        gpd.GeoSeries([blk], crs=r13.CRS).boundary.plot(ax=ax, color="#222222", linewidth=0.8, linestyle="--", zorder=7.5)
        q = blk.representative_point()
        ax.text(q.x, q.y, f"{v:,.0f} mm", fontsize=12, fontweight="bold", ha="center", va="center", zorder=9, path_effects=r13.halo())
    wards.boundary.plot(ax=ax, color="#555555", linewidth=0.5, zorder=7)
    for _, w in wards.iterrows():
        q = w.geometry.representative_point()
        ax.text(q.x, q.y, w["ward"], fontsize=6.5, color="#333333", ha="center", va="center", zorder=8.5, path_effects=r13.halo())
    for s, c in zip(SEV, SEV_RED):                                              # light red first, dark red on top
        sub = pts[pts["severity"] == s]
        ax.scatter(sub.geometry.x, sub.geometry.y, s=1.4, color=c, linewidths=0, alpha=0.9, zorder=8)
    ax.set_xlim(frac_ext[0], frac_ext[1])
    ax.set_ylim(frac_ext[2], frac_ext[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title(f"{title}\n{what}", fontsize=11)
axes[1].legend(handles=[Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=7, label=f"Most exposed building, ward severity {s}")
                        for s, c in zip(SEV[::-1], SEV_RED[::-1])]
               + [Line2D([0], [0], color="#222222", lw=1, ls="--", label="IMD rain block edge"),
                  Line2D([0], [0], color="#555555", lw=0.7, label="Ward lines (24 wards)")],
               loc="lower right", fontsize=8, framealpha=0.93)
cax = fig.add_axes([0.32, 0.105, 0.36, 0.012])
fig.colorbar(ScalarMappable(norm, CMAP), cax=cax, orientation="horizontal", label=f"{unit}  (same scale in both maps)")
fig.suptitle("Rain over Mumbai and the buildings most exposed to flooding", fontsize=14, fontweight="bold", y=0.995)
fig.text(0.5, 0.965, f"Frozen FNO + ERA5 wind and humidity   |   FNO status for this rain: {status}", ha="center", fontsize=10.5)
note = ("Left: rain predicted by the FNO. Right: rain measured by IMD. IMD has only a few 0.25 degree blocks (about 27 km) over Mumbai, so the "
        "straight block edges are the data grid, not real changes. Red dots (same in both maps) = the 39,354 buildings most exposed by terrain "
        "(top 10 % of Mumbai, step 36), darker red = more severe ward. The flood model uses terrain only, so the dots do not change with the rain: "
        "the map shows where rain and exposed buildings meet. Relative terrain exposure, not flooded buildings.")
fig.text(0.5, 0.012, "\n".join(textwrap.wrap(note, 190)), ha="center", fontsize=8, color="#444444", linespacing=1.4)
fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.14, wspace=0.04)
out = stamp(ROOT / "outputs/maps" / f"{fname}.png")
fig.savefig(out, dpi=140)
print(f"\nSaved: {out.relative_to(ROOT)}\nRESULT: RAIN AND EXPOSURE MAP READY")

"""Step 14: rain drawn OVER the Mumbai map as COLOURED DOTS (yellow = less rain, green, blue = more rain).

Run after 11_prepare_rain.py. Press Run in VS Code or:
    .\.venv\Scripts\python.exe scripts\13_rain_over_mumbai_map.py
Option:  --flat   every dot takes the value of its own IMD cell (4 flat colour patches, no blending)

It makes (nothing existing is changed)
    outputs/maps/rain_over_mumbai_map.png
        left : average June-September rain (1981-last year in the file)
        right: highest one-day rain ever recorded
        one dot every 800 m over Greater Mumbai, coloured yellow -> green -> blue by rainfall (mm),
        on the same Mumbai map as the flood map (outline, building density, roads, rivers, names).
        Dashed lines = edges of the IMD cells, the bold numbers = the IMD value of each cell.
    data/rain/rain_mumbai_dots.gpkg      the dots as a point layer for QGIS (columns mean_mm, max_mm)
    data/rain/rain_mumbai_blocks.gpkg    the IMD cells cut to the Mumbai outline (QGIS polygon layer)

Important: IMD has only a few 0.25 degree cells over Mumbai (each about 27 km wide). By default the dot colours
are blended smoothly between the centres of those cells. This is an estimate between the IMD values,
not a rain gauge reading at every dot.
"""
from __future__ import annotations

import argparse
import warnings
from collections import Counter
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import shapely
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from pyproj import Transformer
from scipy.interpolate import RegularGridInterpolator
from shapely.geometry import box

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
RAIN = ROOT / "data" / "rain"
MAPS = ROOT / "outputs" / "maps"
BOUNDARY = RAW / "mumbai_boundary.gpkg"
CRS = "EPSG:32643"
STEP = 0.25
MUMBAI = (72.766, 18.882, 72.992, 19.280)            # lon min, lat min, lon max, lat max
SPACING = 800.0                                      # metres between dots
CMAP = "YlGnBu"                                      # yellow = less, green = middle, blue = more
NAMES = ["Less rain", "Moderate rain", "More rain"]
MAPS.mkdir(parents=True, exist_ok=True)


def halo():
    return [pe.withStroke(linewidth=2.2, foreground="white")]


def classify(values: np.ndarray) -> np.ndarray:
    """0 = lowest third of the range, 1 = middle third, 2 = highest third."""
    lo, hi = float(values.min()), float(values.max())
    if hi - lo < 1e-6:
        return np.ones(len(values), dtype=int)
    return np.digitize(values, [lo + (hi - lo) / 3, lo + 2 * (hi - lo) / 3])


def read_layer(path: Path, layer: str | None = None):
    try:
        gdf = gpd.read_file(path, layer=layer).to_crs(CRS)
        return gdf if len(gdf) else None
    except Exception:
        return None


def make_sampler(cells: pd.DataFrame, column: str, smooth: bool):
    """Function (lon, lat) -> value. Smooth = linear blend between the IMD cell centres (flat outside them);
    flat = the value of the IMD cell that contains the point."""
    lons, lats = np.sort(cells["lon"].unique()), np.sort(cells["lat"].unique())
    full = len(lons) >= 2 and len(lats) >= 2 and len(lons) * len(lats) == len(cells)
    if smooth and full:
        table = cells.pivot(index="lat", columns="lon", values=column).loc[lats, lons].to_numpy()
        interp = RegularGridInterpolator((lats, lons), table, method="linear")

        def blend(lon, lat):
            return interp(np.column_stack([np.clip(lat, lats[0], lats[-1]), np.clip(lon, lons[0], lons[-1])]))
        return blend

    def nearest(lon, lat):
        d = (lon[:, None] - cells["lon"].to_numpy()[None]) ** 2 + (lat[:, None] - cells["lat"].to_numpy()[None]) ** 2
        return cells[column].to_numpy()[d.argmin(axis=1)]
    return nearest


def draw_base(ax, city, frac, frac_ext, roads, water, places) -> None:
    ax.set_facecolor("#cfe3f0")
    city.plot(ax=ax, facecolor="#f4f1ea", edgecolor="none", zorder=1)
    cmap = LinearSegmentedColormap.from_list("b", [(0.3, 0.3, 0.3, 0.0), (0.3, 0.3, 0.3, 0.55)])
    if frac is not None:
        ax.imshow(np.ma.masked_where(frac <= 0, frac), cmap=cmap, vmin=0, vmax=0.6, extent=frac_ext,
                  interpolation="nearest", zorder=2)
    if roads is not None:
        roads.plot(ax=ax, color="#b0a58f", linewidth=0.4, zorder=3)
    if water is not None:
        water.plot(ax=ax, color="#3b8bc2", linewidth=0.6, zorder=3)
    city.boundary.plot(ax=ax, color="#333333", linewidth=0.8, zorder=6)
    if places is not None:
        x0, x1, y0, y1 = frac_ext
        kept = []
        for _, r in places.iterrows():
            nm, x, y = r["name"], r.geometry.x, r.geometry.y
            if not isinstance(nm, str) or not nm.strip() or not (x0 < x < x1 and y0 < y < y1):
                continue
            if all((x - px) ** 2 + (y - py) ** 2 > 4500.0 ** 2 for px, py in kept):
                kept.append((x, y))
                ax.text(x, y, nm, fontsize=5.5, color="#222222", ha="center", va="center", zorder=8,
                        path_effects=halo())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flat", action="store_true", help="no blending: each dot takes its own IMD cell's value")
    args = ap.parse_args()
    smooth = not args.flat

    nc = RAIN / "imd_konkan_box.nc"
    if not nc.exists():
        raise SystemExit("data\\rain\\imd_konkan_box.nc is missing - run scripts\\11_prepare_rain.py first.")
    for need in (BOUNDARY, PROC / "building_fraction_30m.tif"):
        if not need.exists():
            raise SystemExit(f"Missing {need.relative_to(ROOT)} - run the earlier steps first.")
    ds = xr.open_dataset(nc)
    rain = ds["rain"].load()
    ds.close()
    time = pd.DatetimeIndex(rain["time"].values)
    lat, lon, data = rain["lat"].values, rain["lon"].values, rain.values
    n_years = len(set(time.year))
    monsoon = (time.month >= 6) & (time.month <= 9)
    years = f"{time[0].year}-{time[-1].year}"

    # ---- the IMD cells that touch Mumbai and their numbers
    rows = []
    for i, la in enumerate(lat):
        for j, lo in enumerate(lon):
            if not (lo + STEP / 2 > MUMBAI[0] and lo - STEP / 2 < MUMBAI[2]
                    and la + STEP / 2 > MUMBAI[1] and la - STEP / 2 < MUMBAI[3]):
                continue
            series = data[:, i, j]
            if not np.isfinite(series).any():
                continue
            k = int(np.nanargmax(series))
            rows.append(dict(lat=float(la), lon=float(lo),
                             mean_junsep_mm=float(np.nansum(series[monsoon]) / n_years),
                             max_1day_mm=float(np.nanmax(series)), max_1day_date=str(time[k].date())))
    cells = pd.DataFrame(rows)
    if cells.empty:
        raise SystemExit("No rain cells over Mumbai found in the rain file.")
    cells["class_mean"] = classify(cells["mean_junsep_mm"].to_numpy())
    cells["class_max"] = classify(cells["max_1day_mm"].to_numpy())

    # ---- cells cut to the Mumbai outline (UTM 43N)
    city = gpd.read_file(BOUNDARY).to_crs(CRS)
    city_geom = city.union_all()
    blocks = []
    for _, r in cells.iterrows():
        cell = gpd.GeoSeries([box(r.lon - STEP / 2, r.lat - STEP / 2, r.lon + STEP / 2, r.lat + STEP / 2)],
                             crs="EPSG:4326").to_crs(CRS).iloc[0]
        blocks.append(cell.intersection(city_geom))
    gdf = gpd.GeoDataFrame(cells, geometry=blocks, crs=CRS)
    gdf = gdf[~gdf.geometry.is_empty].reset_index(drop=True)
    gdf["share_of_mumbai_pct"] = (gdf.geometry.area / city_geom.area * 100).round(1)
    out_gpkg = RAIN / "rain_mumbai_blocks.gpkg"
    gdf.to_file(out_gpkg, layer="rain_blocks", driver="GPKG")

    print(f"Mumbai touches {len(gdf)} IMD cells:")
    show = gdf.drop(columns="geometry").copy()
    show["mean"] = show["class_mean"].map(dict(enumerate(NAMES)))
    show["max_day"] = show["class_max"].map(dict(enumerate(NAMES)))
    print(show[["lat", "lon", "share_of_mumbai_pct", "mean_junsep_mm", "mean", "max_1day_mm", "max_1day_date",
                "max_day"]].round({"share_of_mumbai_pct": 0, "mean_junsep_mm": 0, "max_1day_mm": 0})
          .to_string(index=False))

    # ---- the dots: a regular grid over Mumbai land
    minx, miny, maxx, maxy = city_geom.bounds
    gx, gy = np.meshgrid(np.arange(minx + SPACING / 2, maxx, SPACING), np.arange(miny + SPACING / 2, maxy, SPACING))
    gx, gy = gx.ravel(), gy.ravel()
    inside = shapely.contains_xy(city_geom, gx, gy)
    gx, gy = gx[inside], gy[inside]
    to_ll = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    dlon, dlat = to_ll.transform(gx, gy)
    dlon, dlat = np.asarray(dlon), np.asarray(dlat)
    dots = pd.DataFrame({"x": gx, "y": gy})
    dots["mean_mm"] = make_sampler(cells, "mean_junsep_mm", smooth)(dlon, dlat)
    dots["max_mm"] = make_sampler(cells, "max_1day_mm", smooth)(dlon, dlat)
    out_dots = RAIN / "rain_mumbai_dots.gpkg"
    gpd.GeoDataFrame(dots.round(1), geometry=gpd.points_from_xy(dots["x"], dots["y"]), crs=CRS).to_file(
        out_dots, layer="rain_dots", driver="GPKG")
    print(f"\n{len(dots)} dots, one every {SPACING:.0f} m; colours {'blended between cell centres' if smooth else 'flat per IMD cell'}")

    # ---- base layers
    with rasterio.open(PROC / "building_fraction_30m.tif") as src:
        frac = src.read(1)
        b = src.bounds
    frac_ext = (b.left, b.right, b.bottom, b.top)
    osm = PROC / "osm_for_qgis.gpkg"
    roads, water = read_layer(osm, "roads_major"), read_layer(osm, "waterways")
    places = read_layer(RAW / "osm" / "mumbai_osm.gpkg", "places")
    if places is not None and "place" in places:
        places = places[places["place"].isin(["suburb", "town", "city"])]

    fig, axes = plt.subplots(1, 2, figsize=(14, 12.6), dpi=140)
    top_date = Counter(gdf["max_1day_date"]).most_common(1)[0][0]
    panels = [("mean_junsep_mm", "mean_mm", f"Average June-September rain, {years}", "average June-September rain (mm)"),
              ("max_1day_mm", "max_mm", f"Highest one-day rain ever recorded ({top_date})", "highest rain in one day (mm)")]
    for ax, (col, dcol, title, label) in zip(axes, panels):
        draw_base(ax, city, frac, frac_ext, roads, water, places)
        vmin, vmax = float(cells[col].min()), float(cells[col].max())
        if vmax - vmin < 1e-6:
            vmin, vmax = vmin - 1, vmax + 1
        sc = ax.scatter(dots["x"], dots["y"], c=dots[dcol], cmap=CMAP, vmin=vmin, vmax=vmax, s=95,
                        edgecolors="#555555", linewidths=0.25, alpha=0.92, zorder=7)
        for _, r in gdf.iterrows():                      # IMD cell edges and values
            gpd.GeoSeries([r.geometry], crs=CRS).boundary.plot(ax=ax, color="#222222", linewidth=0.8,
                                                              linestyle="--", zorder=7.5)
            p = r.geometry.representative_point()
            ax.text(p.x, p.y, f"IMD cell\n{r[col]:,.0f} mm", fontsize=9, fontweight="bold", ha="center",
                    va="center", zorder=9, path_effects=halo())
        cb = fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.035, pad=0.015, shrink=0.8)
        cb.set_label(f"{label}   (yellow = less, blue = more)", fontsize=9)
        handles = [Line2D([0], [0], color="#b0a58f", lw=1.2, label="Main roads"),
                   Line2D([0], [0], color="#3b8bc2", lw=1.2, label="Rivers and drains"),
                   Patch(facecolor="#8c8c8c", label="Built-up (building density)"),
                   Line2D([0], [0], color="#222222", lw=1, ls="--", label="IMD cell edge")]
        ax.legend(handles=handles, loc="lower right", fontsize=7.5, framealpha=0.93)
        ax.set_xlim(frac_ext[0], frac_ext[1])
        ax.set_ylim(frac_ext[2], frac_ext[3])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_title(title, fontsize=11)
    fig.suptitle("Where it rains more and less over Greater Mumbai (IMD gridded rainfall)", fontsize=13)
    how = "blended between the centres of the IMD cells" if smooth else "taken from the IMD cell each dot lies in"
    fig.text(0.5, 0.012, f"One dot every {SPACING:.0f} m. IMD has only a few 0.25 deg cells (about 27 km) over Mumbai: "
             f"dot colours are {how}; bold numbers are the IMD cell values.",
             ha="center", fontsize=7.5, color="#444444")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.05, wspace=0.04)
    out = MAPS / "rain_over_mumbai_map.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"saved: {out}\nsaved: {out_dots}  (open in QGIS)\nsaved: {out_gpkg}")


if __name__ == "__main__":
    main()

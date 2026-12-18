"""Step 10: flood labels from Sentinel-1 radar (Google Earth Engine) for each monsoon year.

Run from the project folder, after step 7 and after the Earth Engine sign-in:
    .\.venv\Scripts\python.exe scripts\09_export_flood_labels.py --project YOUR_PROJECT_ID
The project ID is remembered in config/gee_project.txt (a local file), so next time:
    .\.venv\Scripts\python.exe scripts\09_export_flood_labels.py
Other options:
    --years 2019 2020     only these years (default 2016-2025)
    --force               download again even if the file exists
    --analyse-only        do not contact Earth Engine, only re-do the tables and pictures

For every year it does the same as gee/flood_explorer.js (season mode):
    before = median radar picture of the dry months (Jan-Apr)
    after  = the darkest radar value in the monsoon (Jun-Sep)
    flood  = darker by at least 3 dB AND at most -15 dB, not permanent water, not steep,
             not a tiny patch
and downloads the result on OUR 30 m grid (720 x 1392 cells, UTM 43N):
    data/labels/flood_raw_<year>.tif     band 1 = flood (1/0), band 2 = number of radar
                                         images that looked at the cell that monsoon
Then it prints WHERE the flood squares are (land cover, distance to tidal water), because
radar can mistake tide on mangroves and mudflats for flood. It also makes
    data/labels/flood_years_flagged_30m.tif   in how many years each cell was flagged
    outputs/tables/flood_labels_by_year.csv
    outputs/figures/flood_labels_overview.png   (small panel per year)
    outputs/maps/flood_labels_mumbai_map.png    (ONE big map of the flood squares over Mumbai)
Only public data is READ. Nothing is changed in your Earth Engine account.
"""
from __future__ import annotations

import argparse
import math
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import requests

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
LABELS = ROOT / "data" / "labels"
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
MAPS = ROOT / "outputs" / "maps"
RAW = ROOT / "data" / "raw"
BOUNDARY = RAW / "mumbai_boundary.gpkg"
CONFIG = ROOT / "config" / "gee_project.txt"
CRS = "EPSG:32643"
CELL = 30.0
for d in (LABELS, FIG, TAB, MAPS):
    d.mkdir(parents=True, exist_ok=True)

ALL_YEARS = list(range(2016, 2026))
BEFORE = ("01-01", "05-01")          # dry months (end date is not included)
AFTER = ("06-01", "10-01")           # monsoon: June to September
DROP_DB, WATER_DB, MAX_SLOPE, MIN_PATCH = -3, -15, 5, 8     # same as flood_explorer.js

WORLDCOVER = {10: "Tree cover", 20: "Shrubland", 30: "Grassland", 40: "Cropland", 50: "Built-up",
              60: "Bare / sparse", 70: "Snow / ice", 80: "Water", 90: "Herbaceous wetland",
              95: "Mangroves", 100: "Moss / lichen"}


# ------------------------------------------------------------- the grid
def grid_info():
    path = PROC / "grid_mask.tif"
    if not path.exists():
        raise SystemExit("Missing data/processed/grid_mask.tif - do step 3 first.")
    with rasterio.open(path) as src:
        return src.shape, src.transform


# ---------------------------------------------------------- Earth Engine
def get_project(arg: str | None) -> str:
    if arg:
        CONFIG.parent.mkdir(parents=True, exist_ok=True)
        CONFIG.write_text(arg.strip() + "\n", encoding="utf-8")
        return arg.strip()
    if CONFIG.exists():
        return CONFIG.read_text(encoding="utf-8").strip()
    raise SystemExit("I do not know your Earth Engine project ID yet. Run once with\n"
                     "    .\\.venv\\Scripts\\python.exe scripts\\09_export_flood_labels.py "
                     "--project YOUR_PROJECT_ID")


def start_earth_engine(project: str):
    import ee

    try:
        ee.Initialize(project=project)
    except Exception as err:
        raise SystemExit(f"Earth Engine would not start: {err}\n"
                         "Check the project ID, or sign in again with  "
                         ".\\.venv\\Scripts\\earthengine.exe authenticate")
    return ee


def flood_image(ee, year: int, region):
    """The flood mask (band 'flood') and the number of radar looks (band 'n_obs') for one year.
    Returns (image, info text) or (None, reason)."""
    s1_all = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(region)
              .filter(ee.Filter.eq("instrumentMode", "IW"))
              .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
              .select("VV"))
    span = (f"{year}-{BEFORE[0]}", f"{year}-{AFTER[1]}")
    n_dir = {p: s1_all.filter(ee.Filter.eq("orbitProperties_pass", p)).filterDate(*span).size().getInfo()
             for p in ("ASCENDING", "DESCENDING")}
    direction = max(n_dir, key=n_dir.get)               # one direction for before and after
    s1 = s1_all.filter(ee.Filter.eq("orbitProperties_pass", direction))
    before_col = s1.filterDate(f"{year}-{BEFORE[0]}", f"{year}-{BEFORE[1]}")
    after_col = s1.filterDate(f"{year}-{AFTER[0]}", f"{year}-{AFTER[1]}")
    n_before, n_after = before_col.size().getInfo(), after_col.size().getInfo()
    info = f"{direction}, {n_before} dry-season and {n_after} monsoon images"
    if n_before == 0 or n_after == 0:
        return None, info

    def smooth(img):
        return img.focal_median(30, "circle", "meters")

    before = smooth(before_col.median())
    after = after_col.map(smooth).min()                  # darkest value seen in the monsoon
    diff = after.subtract(before)
    candidate = diff.lt(DROP_DB).And(after.lt(WATER_DB))
    permanent = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").gt(10).unmask(0)
    slope = ee.Terrain.slope(ee.Image("USGS/SRTMGL1_003"))
    flood = (candidate.And(permanent.Not()).And(before.lt(WATER_DB).Not())
             .And(slope.lt(MAX_SLOPE)).rename("flood"))
    patch = flood.selfMask().connectedPixelCount(25, True)
    flood_clean = flood.selfMask().updateMask(patch.gte(MIN_PATCH)).unmask(0).rename("flood")
    n_obs = after_col.count().rename("n_obs")
    return flood_clean.addBands(n_obs).toUint8(), info


def download_year(ee, year: int, shape, transform, dest: Path, tries: int = 3) -> bool:
    rows, cols = shape
    minx, maxy = transform.c, transform.f
    maxx, miny = minx + cols * CELL, maxy - rows * CELL
    region = ee.Geometry.Rectangle([minx, miny, maxx, maxy], CRS, False)

    img, info = flood_image(ee, year, region)
    print(f"   {year}: {info}")
    if img is None:
        print(f"   {year}: skipped (no images in one of the two periods)")
        return False
    params = {"region": region, "crs": CRS, "crs_transform": [CELL, 0, minx, 0, -CELL, maxy],
              "format": "GEO_TIFF"}
    for attempt in range(1, tries + 1):
        try:
            url = img.getDownloadURL(params)
            reply = requests.get(url, timeout=900)
            reply.raise_for_status()
            data = reply.content
            if data[:4] not in (b"II*\x00", b"MM\x00*"):
                raise RuntimeError("answer is not a GeoTIFF: " + data[:300].decode("utf-8", "replace"))
            part = dest.with_suffix(".part")
            part.write_bytes(data)
            with rasterio.open(part) as src:
                arr = src.read()
                same = (src.shape == shape and abs(src.transform.c - minx) < 1e-6
                        and abs(src.transform.f - maxy) < 1e-6)
            if not same or arr.shape[0] < 2:
                raise RuntimeError(f"downloaded raster does not match our grid "
                                   f"(shape {arr.shape[1:]}, bands {arr.shape[0]})")
            profile = dict(driver="GTiff", height=rows, width=cols, count=2, dtype="uint8", crs=CRS,
                           transform=transform, compress="deflate")
            with rasterio.open(dest, "w", **profile) as out:
                out.write(arr[0].astype("uint8"), 1)
                out.write(arr[1].astype("uint8"), 2)
                out.set_band_description(1, "flood")
                out.set_band_description(2, "n_obs")
            part.unlink()
            return True
        except Exception as err:
            print(f"   {year}: attempt {attempt}/{tries} failed: {' '.join(str(err).split())[:300]}")
            time.sleep(20)
    return False


# ----------------------------------------------------------- one big map
def _read_layer(path: Path, layer: str | None = None):
    """A vector layer in UTM 43N, or None if the file or layer is not there."""
    import geopandas as gpd

    try:
        gdf = gpd.read_file(path, layer=layer).to_crs(CRS)
        return gdf if len(gdf) else None
    except Exception:
        return None


def make_map(years_found: list[int], years_flagged, domain, shape, transform,
             name: str = "flood_labels_mumbai_map.png", note: str = "") -> Path:
    """ONE map of the radar flood squares over Greater Mumbai:
    outline, building density (grey), rivers, main roads, suburb names, flood squares on top."""
    import geopandas as gpd
    import matplotlib.patheffects as pe
    from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from scipy.ndimage import maximum_filter

    rows, cols = shape
    x0, y1 = transform.c, transform.f
    x1, y0 = x0 + cols * CELL, y1 - rows * CELL
    ext = (x0, x1, y0, y1)
    fig, ax = plt.subplots(figsize=(8, 13), dpi=220)
    ax.set_facecolor("#cfe3f0")                                    # sea

    city = _read_layer(BOUNDARY) if BOUNDARY.exists() else None
    if city is not None:
        city.plot(ax=ax, facecolor="#f4f1ea", edgecolor="none", zorder=1)

    handles = []
    bfile = PROC / "building_fraction_30m.tif"                      # city fabric in grey
    if bfile.exists():
        with rasterio.open(bfile) as src:
            frac = src.read(1)
        cmap_b = LinearSegmentedColormap.from_list("b", [(0.35, 0.35, 0.35, 0.0), (0.35, 0.35, 0.35, 0.8)])
        ax.imshow(np.ma.masked_where(frac <= 0, frac), cmap=cmap_b, vmin=0, vmax=0.6, extent=ext,
                  interpolation="nearest", zorder=2)
        handles.append(Patch(facecolor="#8c8c8c", label="Built-up (building density)"))

    osm = PROC / "osm_for_qgis.gpkg"
    water, roads = _read_layer(osm, "waterways"), _read_layer(osm, "roads_major")
    if roads is not None:
        roads.plot(ax=ax, color="#b0a58f", linewidth=0.5, zorder=3)
        handles.append(Line2D([0], [0], color="#b0a58f", lw=1.2, label="Main roads"))
    if water is not None:
        water.plot(ax=ax, color="#3b8bc2", linewidth=0.8, zorder=3)
        handles.append(Line2D([0], [0], color="#3b8bc2", lw=1.2, label="Rivers and drains"))
    if city is not None:
        city.boundary.plot(ax=ax, color="#444444", linewidth=0.7, zorder=4)

    # flood squares (drawn 3 x 3 cells so that they can be seen at this size)
    flagged = np.where(domain, years_flagged, 0).astype("uint8")
    shown = maximum_filter(flagged, size=3)
    n = len(years_found)
    if n == 1:
        classes = [(1, 1, f"Flooded in {years_found[0]}", "#d7191c")]
    else:
        classes = [(1, 1, "Flagged in 1 monsoon", "#fdae61"),
                   (2, 3, "Flagged in 2-3 monsoons" if n > 2 else "Flagged in 2 monsoons", "#e6550d"),
                   (4, 99, "Flagged in 4 or more", "#7f0000")]
    cmap_f = ListedColormap([c[3] for c in classes])
    bounds = [c[0] - 0.5 for c in classes] + [classes[-1][1] + 0.5]
    ax.imshow(np.ma.masked_where(shown == 0, shown), cmap=cmap_f, norm=BoundaryNorm(bounds, cmap_f.N),
              extent=ext, interpolation="nearest", zorder=5)
    for lo, hi, label, colour in classes:
        if ((shown >= lo) & (shown <= hi)).any():
            handles.append(Patch(facecolor=colour, label=label))

    # a few place names
    places = _read_layer(RAW / "osm" / "mumbai_osm.gpkg", "places")
    if places is not None and "place" in places and "name" in places:
        kept = []
        for _, r in places[places["place"].isin(["suburb", "town", "city"])].iterrows():
            nm, x, y = r["name"], r.geometry.x, r.geometry.y
            if not isinstance(nm, str) or not nm.strip() or not (x0 < x < x1 and y0 < y < y1):
                continue
            if all((x - px) ** 2 + (y - py) ** 2 > 3500.0 ** 2 for px, py in kept):
                kept.append((x, y))
                ax.text(x, y, nm, fontsize=5.5, color="#222222", ha="center", va="center", zorder=7,
                        path_effects=[pe.withStroke(linewidth=1.6, foreground="#ffffffcc")])

    # scale bar, north arrow, frame
    bx, by = x0 + 1200, y0 + 1500
    ax.plot([bx, bx + 5000], [by, by], color="k", lw=2.5, zorder=8, solid_capstyle="butt")
    ax.text(bx + 2500, by + 350, "5 km", ha="center", va="bottom", fontsize=8, zorder=8)
    ax.annotate("N", xy=(0.94, 0.975), xytext=(0.94, 0.925), xycoords="axes fraction", ha="center",
                fontsize=12, fontweight="bold", arrowprops=dict(arrowstyle="-|>", color="k", lw=1.5))
    ax.legend(handles=handles, loc="lower right", fontsize=8, framealpha=0.92, title="Legend",
              title_fontsize=9).set_zorder(9)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    when = f"monsoon {years_found[0]}" if n == 1 else f"monsoons {years_found[0]}-{years_found[-1]} ({n} years)"
    ax.set_title(f"Sentinel-1 radar flood squares over Greater Mumbai, {when}" + (f"\n{note}" if note else ""),
                 fontsize=12, pad=10)
    fig.text(0.5, 0.012, "Flood squares are 30 m cells, drawn 3 times larger so they can be seen.  "
             "Data: Copernicus Sentinel-1 (Google Earth Engine), Overture Maps, OpenStreetMap.",
             ha="center", fontsize=6.5, color="#444444")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93 if note else 0.95, bottom=0.04)
    out = MAPS / name
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------- analysis
def analyse(years_found: list[int], shape, transform) -> None:
    domain = rasterio.open(PROC / "land_mask_30m.tif").read(1) == 1
    landcover = rasterio.open(PROC / "landcover_30m.tif").read(1)
    dist_coast = rasterio.open(PROC / "dist_coast_m_30m.tif").read(1)
    cell_km2 = CELL * CELL / 1e6

    flood, nobs, rows = {}, {}, []
    for y in years_found:
        with rasterio.open(LABELS / f"flood_raw_{y}.tif") as src:
            flood[y], nobs[y] = src.read(1) == 1, src.read(2)
        n_box = flood[y].sum() * cell_km2
        n_dom = (flood[y] & domain).sum() * cell_km2
        rows.append(dict(year=y, flooded_km2_box=round(n_box, 2), flooded_km2_model_area=round(n_dom, 2),
                         share_of_model_area_pct=round(100 * n_dom / (domain.sum() * cell_km2), 2),
                         mean_monsoon_images=round(float(nobs[y][domain].mean()), 1),
                         cells_never_observed_pct=round(100 * float((nobs[y][domain] == 0).mean()), 2)))
    table = pd.DataFrame(rows)
    table.to_csv(TAB / "flood_labels_by_year.csv", index=False)
    print("\nFlooded area per monsoon (radar, 30 m cells):")
    print(table.to_string(index=False))

    years_flagged = np.sum([flood[y] for y in years_found], axis=0).astype("uint8")
    profile = dict(driver="GTiff", height=shape[0], width=shape[1], count=1, dtype="uint8", crs=CRS,
                   transform=transform, compress="deflate")
    with rasterio.open(LABELS / "flood_years_flagged_30m.tif", "w", **profile) as out:
        out.write(years_flagged, 1)
    ever = (years_flagged > 0) & domain
    print(f"\nCells flagged in at least one year: {ever.sum():,} "
          f"({100 * ever.sum() / domain.sum():.2f} % of the model area); "
          f"in 3 or more years: {((years_flagged >= 3) & domain).sum():,}")

    # where are the flagged cells?  (compare with where all cells are)
    print("\nWHERE are the flagged cells?  share of flagged cells  vs  share of all model cells")
    print("   land cover               flagged    all    (flagged / all)")
    for code in sorted(WORLDCOVER):
        a = float((landcover[ever] == code).mean() * 100) if ever.any() else 0.0
        b = float((landcover[domain] == code).mean() * 100)
        if a > 0 or b > 0.05:
            print(f"   {WORLDCOVER[code]:<22} {a:6.1f} % {b:6.1f} %    x{(a / b if b else 0):.1f}")
    print("   distance to tidal water   flagged    all    (flagged / all)")
    for lo, hi in [(0, 100), (100, 300), (300, 1000), (1000, 1e9)]:
        sel = (dist_coast >= lo) & (dist_coast < hi)
        a = float(sel[ever].mean() * 100) if ever.any() else 0.0
        b = float(sel[domain].mean() * 100)
        label = f"{lo:.0f}-{hi:.0f} m" if hi < 1e9 else f"over {lo:.0f} m"
        print(f"   {label:<22} {a:6.1f} % {b:6.1f} %    x{(a / b if b else 0):.1f}")
    print("   (a ratio far above 1 for mangroves / wetland / the first distance rows means the\n"
          "    radar is mostly seeing TIDE, not rain flood - those cells would need to be masked)")

    # picture: one panel per year + the number of years flagged
    n = len(years_found) + 1
    ncols = 5
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.1 * ncols, 5.6 * nrows), dpi=100)
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    base = np.ma.masked_where(~domain, np.ones(shape))
    for ax, y in zip(axes, years_found):
        ax.imshow(base, cmap="Greys", vmin=0, vmax=2, interpolation="nearest")
        ax.imshow(np.ma.masked_where(~(flood[y] & domain), np.ones(shape)), cmap="winter",
                  vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"{y}: {rows[years_found.index(y)]['flooded_km2_model_area']} km2", fontsize=11)
    ax = axes[len(years_found)]
    ax.imshow(base, cmap="Greys", vmin=0, vmax=2, interpolation="nearest")
    im = ax.imshow(np.ma.masked_where(~ever, years_flagged), cmap="plasma_r", vmin=1,
                   vmax=max(2, len(years_found)), interpolation="nearest")
    ax.set_aspect("equal")
    ax.set_title("Years flagged", fontsize=11)
    top = max(2, len(years_found))
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02, shrink=0.7, ticks=list(range(1, top + 1)))
    fig.suptitle("Radar flood squares per monsoon, Greater Mumbai (grey = model area)", fontsize=14)
    fig.tight_layout()
    out_png = FIG / "flood_labels_overview.png"
    fig.savefig(out_png)
    print(f"\npicture saved: {out_png}\ntable saved:   {TAB / 'flood_labels_by_year.csv'}")
    try:
        print(f"map saved:     {make_map(years_found, years_flagged, domain, shape, transform)}")
    except Exception as err:
        print(f"(the single Mumbai map could not be made: {' '.join(str(err).split())[:300]})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", help="Earth Engine project ID (remembered after the first run)")
    ap.add_argument("--years", nargs="*", type=int, default=ALL_YEARS)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--analyse-only", action="store_true")
    args = ap.parse_args()
    shape, transform = grid_info()

    if not args.analyse_only:
        ee = start_earth_engine(get_project(args.project))
        print("Earth Engine started. Downloading one file per monsoon year ...")
        failed = []
        for year in args.years:
            dest = LABELS / f"flood_raw_{year}.tif"
            if dest.exists() and not args.force:
                print(f"   {year}: {dest.name} already exists - skipped")
                continue
            if download_year(ee, year, shape, transform, dest):
                print(f"   {year}: saved {dest.name}")
            else:
                failed.append(year)
        if failed:
            print(f"\nNot downloaded: {failed}. Run the same command again later; finished years are kept.")

    found = [y for y in ALL_YEARS + sorted(set(args.years) - set(ALL_YEARS))
             if (LABELS / f"flood_raw_{y}.tif").exists()]
    if not found:
        raise SystemExit("No label files yet.")
    analyse(found, shape, transform)


if __name__ == "__main__":
    main()

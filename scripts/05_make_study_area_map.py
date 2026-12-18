"""Step 5: study-area map of ALL Greater Mumbai (no single river is singled out).

Run from the project folder (after Step 4 has downloaded the layers):
    .\.venv\Scripts\python.exe scripts\05_make_study_area_map.py

Makes
    data/processed/elevation_30m.tif          DEM on the 30 m grid
    data/processed/building_count_30m.tif     number of buildings per 30 m cell
    data/processed/building_fraction_30m.tif  share of each cell covered by buildings
    outputs/maps/study_area_mumbai.png        the map

Missing optional layers (buildings, rivers, roads ...) are skipped with a message.
Memory is small on purpose: the buildings are read in chunks of 20,000.
"""
from __future__ import annotations

import math
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import rasterio
import shapely
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from pyproj import Transformer
from rasterio import features
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
MAPS = ROOT / "outputs" / "maps"
BOUNDARY = RAW / "mumbai_boundary.gpkg"
MASK = PROC / "grid_mask.tif"
OSM_GPKG = RAW / "osm" / "mumbai_osm.gpkg"
CRS = "EPSG:32643"
CELL = 30.0
for d in (PROC, MAPS):
    d.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------- helpers
def save_tif(path: Path, arr: np.ndarray, transform, nodata=None) -> None:
    profile = dict(driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                   dtype=str(arr.dtype), crs=CRS, transform=transform,
                   nodata=nodata, compress="deflate")
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr, 1)


def load_grid():
    """The common 30 m grid. If Step 3 left no grid_mask.tif, make it here."""
    if not MASK.exists():
        city = gpd.read_file(BOUNDARY).to_crs(CRS)
        minx, miny, maxx, maxy = city.total_bounds
        minx, miny = math.floor(minx / CELL) * CELL, math.floor(miny / CELL) * CELL
        maxx, maxy = math.ceil(maxx / CELL) * CELL, math.ceil(maxy / CELL) * CELL
        cols, rows = int(round((maxx - minx) / CELL)), int(round((maxy - miny) / CELL))
        tr = from_origin(minx, maxy, CELL, CELL)
        m = features.rasterize([(g, 1) for g in city.geometry], out_shape=(rows, cols),
                               transform=tr, fill=0, dtype="uint8")
        save_tif(MASK, m, tr, nodata=255)
        print("grid_mask.tif was missing - made it")
    with rasterio.open(MASK) as src:
        return src.read(1), src.transform


def make_elevation(shape, transform) -> np.ndarray:
    dem_path = RAW / "dem" / "dem_glo30_mumbai.tif"
    if not dem_path.exists():
        raise SystemExit("DEM missing - run: scripts\\04_download_layers.py --only dem")
    dst = np.full(shape, -9999.0, dtype="float32")
    with rasterio.open(dem_path) as src:
        reproject(source=rasterio.band(src, 1), destination=dst, src_nodata=src.nodata,
                  dst_transform=transform, dst_crs=CRS, dst_nodata=-9999.0,
                  resampling=Resampling.bilinear)
    save_tif(PROC / "elevation_30m.tif", dst, transform, nodata=-9999.0)
    out = dst.copy()
    out[out == -9999.0] = np.nan
    print(f"elevation: min {np.nanmin(out):.1f} m, max {np.nanmax(out):.1f} m  -> elevation_30m.tif")
    return out


def make_building_grids(shape, transform, mask):
    """Number of buildings and footprint share per 30 m cell, read in chunks."""
    path = RAW / "buildings" / "buildings_overture_mumbai.parquet"
    if not path.exists():
        print("buildings: file missing - skipped (run 04_download_layers.py --only buildings)")
        return None
    rows, cols = shape
    area = np.zeros(shape, dtype="float64")
    count = np.zeros(shape, dtype="int32")
    pf = pq.ParquetFile(path)
    total, done = pf.metadata.num_rows, 0
    for i, batch in enumerate(pf.iter_batches(batch_size=20000, columns=["geometry"])):
        geoms = shapely.from_wkb(batch.column(0).to_numpy(zero_copy_only=False))
        gs = gpd.GeoSeries(geoms, crs="EPSG:4326").to_crs(CRS)
        gs = gs[~(gs.isna() | gs.is_empty)]
        cen = gs.centroid
        col = np.floor((cen.x.to_numpy() - transform.c) / CELL).astype(int)
        row = np.floor((transform.f - cen.y.to_numpy()) / CELL).astype(int)
        ok = (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
        np.add.at(area, (row[ok], col[ok]), gs.area.to_numpy()[ok])
        np.add.at(count, (row[ok], col[ok]), 1)
        done += len(geoms)
        if i % 5 == 0:
            print(f"   buildings read: {done:,} of {total:,}")
    frac = np.clip(area / (CELL * CELL), 0, 1).astype("float32")
    save_tif(PROC / "building_count_30m.tif", count, transform, nodata=None)
    save_tif(PROC / "building_fraction_30m.tif", frac, transform, nodata=None)
    inside = mask == 1
    print(f"buildings: {int(count[inside].sum()):,} inside Mumbai, footprint "
          f"{area[inside].sum() / 1e6:.1f} km2, mean cover {frac[inside].mean():.3f}, "
          f"max {frac.max():.2f}  -> building_count_30m.tif, building_fraction_30m.tif")
    return frac


def read_osm(layer: str):
    if not OSM_GPKG.exists():
        return None
    try:
        gdf = gpd.read_file(OSM_GPKG, layer=layer).to_crs(CRS)
        if layer in ("waterways", "roads_major"):          # cut lines at the Mumbai outline
            gdf = gdf.clip(gpd.read_file(BOUNDARY).to_crs(CRS).union_all())
            gdf = gdf[gdf.geom_type.isin(["LineString", "MultiLineString"])]
        return gdf if len(gdf) else None
    except Exception:
        return None


def pick_labels(places, extent, min_dist=1800.0):
    """Keep a place name only if it is far enough from the ones already kept."""
    x0, x1, y0, y1 = extent
    kept, out = [], []
    for _, r in places.iterrows():
        x, y = r.geometry.x, r.geometry.y
        if not isinstance(r["name"], str) or not r["name"].strip():
            continue                                   # no name -> no label
        if not (x0 < x < x1 and y0 < y < y1):
            continue
        if all((x - px) ** 2 + (y - py) ** 2 > min_dist ** 2 for px, py in kept):
            kept.append((x, y))
            out.append((r["name"], x, y))
    return out


# -------------------------------------------------------------------- data
mask, transform = load_grid()
rows, cols = mask.shape
x0, y1 = transform.c, transform.f
x1, y0 = x0 + cols * CELL, y1 - rows * CELL
extent = (x0, x1, y0, y1)

elev = make_elevation(mask.shape, transform)
frac = make_building_grids(mask.shape, transform, mask)
boundary = gpd.read_file(BOUNDARY).to_crs(CRS)
area_km2 = boundary.area.sum() / 1e6
waterways, places = read_osm("waterways"), read_osm("places")
airport, roads = read_osm("airport"), read_osm("roads_major")

# ------------------------------------------------------------------- style
elev_bins = [-1000, 0.5, 10, 20, 40, 80, 160, 320, 1000]
elev_cols = ["#8fbcdb", "#cfe8c8", "#f6f3c4", "#fcd7a2", "#f3a582", "#d6604d", "#a8421f", "#6b2b0f"]
elev_labels = ["0 (sea level)", "0.5 to 10", "10 to 20", "20 to 40", "40 to 80",
               "80 to 160", "160 to 320", "above 320"]
elev_cmap, elev_norm = ListedColormap(elev_cols), BoundaryNorm(elev_bins, len(elev_cols))
bld_cmap = LinearSegmentedColormap.from_list("bld", [(0.2, 0.2, 0.2, 0.0), (0.2, 0.2, 0.2, 0.9)])

# --------------------------------------------------------------------- map
fig = plt.figure(figsize=(12, 16), dpi=200)
ax = fig.add_axes([0.07, 0.06, 0.58, 0.84])
ax.set_facecolor("#8fbcdb")

ax.imshow(np.where(np.isnan(elev), -1.0, elev), extent=extent, cmap=elev_cmap, norm=elev_norm,
          interpolation="nearest", zorder=1)
veil = np.zeros((rows, cols, 4), dtype="float32")          # white veil outside Mumbai
veil[..., :3] = 1.0
veil[..., 3] = np.where(mask == 1, 0.0, 0.6)
ax.imshow(veil, extent=extent, interpolation="nearest", zorder=2)
if frac is not None:
    # show buildings only inside Greater Mumbai (the saved .tif keeps the whole box)
    ax.imshow(np.ma.masked_where((frac <= 0) | (mask != 1), frac), extent=extent, cmap=bld_cmap,
              vmin=0, vmax=0.5, interpolation="nearest", zorder=3)

if roads is not None:
    roads.plot(ax=ax, color="#7a7a7a", linewidth=0.5, zorder=4)
if waterways is not None:
    ww = waterways.copy()                                  # every river treated the same
    typ = ww["waterway"].fillna("") if "waterway" in ww else ""
    is_drain = typ.isin(["drain", "ditch"])
    ww[~is_drain].plot(ax=ax, color="#1f4fd8", linewidth=0.8, zorder=5)
    ww[is_drain].plot(ax=ax, color="#6f93e6", linewidth=0.35, zorder=5)
if airport is not None:
    airport[airport.geom_type.isin(["Polygon", "MultiPolygon"])].plot(
        ax=ax, facecolor="#d9d9d9", edgecolor="#808080", linewidth=0.5, alpha=0.9, zorder=4)
    airport[airport.geom_type.isin(["LineString", "MultiLineString"])].plot(
        ax=ax, color="black", linewidth=1.4, zorder=6)
boundary.boundary.plot(ax=ax, color="black", linewidth=1.6, zorder=8)

if places is not None and "place" in places:
    for name, x, y in pick_labels(places[places["place"] == "suburb"], extent):
        ax.plot(x, y, "o", ms=2, color="#5a2d0c", zorder=9)
        ax.text(x, y, name, fontsize=5.5, ha="center", va="bottom", color="#2b1608", zorder=9,
                path_effects=[pe.withStroke(linewidth=1.8, foreground="white")])

ax.set_xlim(x0, x1)
ax.set_ylim(y0, y1)
ax.set_aspect("equal")

# lon/lat tick labels (UTM metres -> degrees)
tf = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
lon_mid, lat_mid = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True).transform((x0 + x1) / 2, (y0 + y1) / 2)
lon_ticks = [v for v in (72.80, 72.85, 72.90, 72.95) if x0 < tf.transform(v, lat_mid)[0] < x1]
lat_ticks = [v for v in (18.90, 19.00, 19.10, 19.20) if y0 < tf.transform(lon_mid, v)[1] < y1]
ax.set_xticks([tf.transform(v, lat_mid)[0] for v in lon_ticks])
ax.set_xticklabels([f"{v:.2f}°E" for v in lon_ticks], fontsize=9)
ax.set_yticks([tf.transform(lon_mid, v)[1] for v in lat_ticks])
ax.set_yticklabels([f"{v:.2f}°N" for v in lat_ticks], fontsize=9, rotation=90, va="center")
ax.tick_params(length=4)

# north arrow and scale bar
ax.annotate("", xy=(0.93, 0.965), xytext=(0.93, 0.90), xycoords="axes fraction",
            arrowprops=dict(arrowstyle="-|>", lw=2.2, color="black"), zorder=10)
ax.text(0.93, 0.975, "N", transform=ax.transAxes, ha="center", fontsize=16, fontweight="bold", zorder=10)
ax.set_xlabel("")
ax.set_ylabel("")

# scale bar: drawn in the legend column (so it never covers the map), true length 5 km
ax.apply_aspect()
metres_per_fig = (x1 - x0) / ax.get_position().width       # map metres per 1.0 of figure width
bar_len = 5000.0 / metres_per_fig                             # 5 km as a share of figure width
sx, sy, sh = 0.70, 0.19, 0.0045
fig.text(sx, sy + 0.012, "Scale", fontsize=12)
for i in range(5):
    fig.add_artist(Rectangle((sx + i * bar_len / 5, sy), bar_len / 5, sh, transform=fig.transFigure,
                             facecolor="black" if i % 2 == 0 else "white", edgecolor="black", linewidth=0.8))
for km in (0, 2.5, 5):
    fig.text(sx + km * 1000 / metres_per_fig, sy - 0.006, f"{km:g}" + (" km" if km == 5 else ""),
             ha="center", va="top", fontsize=9)

# titles
fig.text(0.5, 0.958, "Study area: Greater Mumbai, India", ha="center", fontsize=24, fontweight="bold")
fig.text(0.5, 0.932, f"UTM zone 43N (EPSG:32643), 30 m grid of {cols} × {rows} cells, "
                     f"boundary area {area_km2:.0f} km²", ha="center", fontsize=13)

# legend panel on the right
lax = fig.add_axes([0.68, 0.06, 0.30, 0.84])
lax.axis("off")
if waterways is not None:                        # legend lists only what is drawn
    leg1 = lax.legend(handles=[
        Line2D([], [], color="#1f4fd8", lw=1.4, label="Rivers and streams"),
        Line2D([], [], color="#6f93e6", lw=0.8, label="Drains and canals"),
    ], title="Water", loc="upper left", bbox_to_anchor=(0, 1.0), frameon=False,
        fontsize=10, title_fontsize=12, alignment="left")
    lax.add_artist(leg1)
other = []
if roads is not None:
    other.append(Line2D([], [], color="#7a7a7a", lw=1, label="Main roads"))
if airport is not None:
    other += [Patch(facecolor="#d9d9d9", edgecolor="#808080", label="Airport (area)"),
              Line2D([], [], color="black", lw=1.6, label="Runways")]
other.append(Line2D([], [], color="black", lw=1.8, label="Greater Mumbai boundary"))
leg2 = lax.legend(handles=other, title="Other layers", loc="upper left", bbox_to_anchor=(0, 0.87),
                  frameon=False, fontsize=10, title_fontsize=12, alignment="left")
lax.add_artist(leg2)
lax.legend(handles=[Patch(facecolor=c, edgecolor="#555555", label=l) for c, l in zip(elev_cols, elev_labels)],
           title="Elevation (m)", loc="upper left", bbox_to_anchor=(0, 0.70), frameon=False,
           fontsize=10, title_fontsize=12, alignment="left")
if frac is not None:
    fig.text(0.70, 0.352, "Buildings: share of each 30 m cell\ncovered by building footprints",
             fontsize=10, va="bottom")
    cax = fig.add_axes([0.70, 0.322, 0.24, 0.012])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 0.5), cmap=bld_cmap), cax=cax, orientation="horizontal")
    cb.set_ticks([0, 0.25, 0.5])
    cb.set_ticklabels(["0", "25 %", "50 % or more"])
    cb.ax.tick_params(labelsize=9)
fig.text(0.70, 0.07, "Data: OpenStreetMap contributors (boundary, rivers, roads,\n"
                     "places, airport); Overture Maps (buildings);\n"
                     "Copernicus GLO-30 (elevation). Map: Python / matplotlib.",
         fontsize=8, va="bottom")

out_png = MAPS / "study_area_mumbai.png"
fig.savefig(out_png, dpi=200)
print(f"map saved: {out_png}  ({out_png.stat().st_size / 1e6:.1f} MB)")

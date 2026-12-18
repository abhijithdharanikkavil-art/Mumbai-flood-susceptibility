"""Step 7: make the model layers (the 'columns' for XGBoost) on the 30 m grid.

Run from the project folder (after steps 4 and 5):
    .\.venv\Scripts\python.exe scripts\07_make_model_layers.py
Takes 1-3 minutes and about 0.5 GB of memory (close QGIS first).

Reads   data/processed/grid_mask.tif, elevation_30m.tif, building_fraction_30m.tif
        data/raw/landcover/worldcover_2021_mumbai.tif
        data/raw/osm/mumbai_osm.gpkg   (waterways, roads_major)
Makes   data/processed/slope_deg_30m.tif     slope in degrees
        data/processed/twi_30m.tif           topographic wetness index  ln(a / tan(slope))
        data/processed/dist_river_m_30m.tif  metres to the nearest river, stream, drain or canal
        data/processed/dist_road_m_30m.tif   metres to the nearest main road
        data/processed/dist_coast_m_30m.tif  metres to the nearest tidal water (sea, bays, creeks)
        data/processed/landcover_30m.tif     ESA WorldCover class code (10 m -> 30 m, majority)
        data/processed/land_mask_30m.tif     1 = inside Greater Mumbai and not tidal water
        outputs/tables/model_layers_summary.csv
        outputs/figures/model_layers_overview.png

How the wetness index is made (TWI = ln(a / tan b)):
  1. Fill the small pits of the elevation so that water can always run downhill
     (the "priority-flood" method), and let every cell drain to its lowest neighbour.
  2. Count how many cells drain through each cell  ->  upslope area.
  3. a = upslope area per metre of cell width, b = slope (at least 0.001 so flat ground
     does not give infinity).
High TWI = a lot of water arrives and it leaves slowly = water collects there.
"""
from __future__ import annotations

import heapq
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
from matplotlib.patches import Patch
from rasterio import features
from rasterio.warp import Resampling, reproject
from scipy import ndimage

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
CRS = "EPSG:32643"
CELL = 30.0
NODATA = -9999.0
EPS = 1e-5                       # tiny rise used to push water across flat ground
for d in (PROC, FIG, TAB):
    d.mkdir(parents=True, exist_ok=True)

WORLDCOVER = {10: "Tree cover", 20: "Shrubland", 30: "Grassland", 40: "Cropland", 50: "Built-up",
              60: "Bare / sparse", 70: "Snow / ice", 80: "Water", 90: "Herbaceous wetland",
              95: "Mangroves", 100: "Moss / lichen"}
WC_COLOURS = {10: "#006400", 20: "#ffbb22", 30: "#ffff4c", 40: "#f096ff", 50: "#fa0000",
              60: "#b4b4b4", 70: "#f0f0f0", 80: "#0064c8", 90: "#0096a0", 95: "#00cf75", 100: "#fae6a0"}


def tick(msg: str, t0: float) -> None:
    print(f"   {msg}  ({time.time() - t0:.0f} s)")


# ------------------------------------------------------------------ helpers
def save_tif(name: str, arr: np.ndarray, transform, nodata=None) -> None:
    profile = dict(driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                   dtype=str(arr.dtype), crs=CRS, transform=transform, nodata=nodata,
                   compress="deflate")
    with rasterio.open(PROC / name, "w", **profile) as dst:
        dst.write(arr, 1)


def need(path: Path, hint: str) -> Path:
    if not path.exists():
        raise SystemExit(f"Missing {path.relative_to(ROOT)} - {hint}")
    return path


def read_same_grid(path: Path, shape) -> np.ndarray:
    with rasterio.open(path) as src:
        arr = src.read(1)
    if arr.shape != shape:
        raise SystemExit(f"{path.name} has shape {arr.shape}, the grid is {shape}. "
                         "Run steps 3 and 5 again.")
    return arr


def make_landcover(shape, transform) -> np.ndarray:
    """WorldCover (10 m, lon/lat) -> 30 m UTM grid, taking the most common class per cell."""
    path = need(RAW / "landcover" / "worldcover_2021_mumbai.tif", "run 04 --only landcover")
    dst = np.zeros(shape, dtype="uint8")
    with rasterio.open(path) as src:
        reproject(source=rasterio.band(src, 1), destination=dst, dst_transform=transform,
                  dst_crs=CRS, resampling=Resampling.mode, dst_nodata=0)
    return dst


def tidal_water(landcover: np.ndarray) -> np.ndarray:
    """Water cells connected to the edge of the grid = the sea with its bays and creeks.
    (Lakes such as Powai or Vihar are not connected, so they are not counted.)"""
    lab, _ = ndimage.label(landcover == 80, structure=np.ones((3, 3)))
    edge = np.unique(np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]]))
    return np.isin(lab, edge[edge > 0])


def slope_degrees(z: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(z, CELL)                 # metres per metre, both directions
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def hydrology(elev: np.ndarray, outlets: np.ndarray):
    """Priority-flood: returns the number of cells draining through each cell.

    Cells are taken from the lowest upward, starting at the outlets (sea cells and the edge
    of the grid). Each new cell drains to the cell that discovered it, so every cell has
    a path downhill to an outlet - pits are filled automatically.
    """
    rows, cols = elev.shape
    R, C = rows + 2, cols + 2                     # one extra ring so no edge checks are needed
    pad = np.zeros((R, C))
    pad[1:-1, 1:-1] = elev
    visited = np.zeros((R, C), bool)
    visited[0, :] = visited[-1, :] = visited[:, 0] = visited[:, -1] = True
    seed = np.zeros((R, C), bool)
    seed[1, 1:-1] = seed[-2, 1:-1] = seed[1:-1, 1] = seed[1:-1, -2] = True
    seed[1:-1, 1:-1] |= outlets

    z = pad.ravel().tolist()                      # plain lists are much faster than numpy here
    vis = visited.ravel().tolist()
    recv = [-1] * (R * C)
    heap = []
    for i in np.flatnonzero(seed.ravel()).tolist():
        vis[i] = True
        heap.append((z[i], i))
    heapq.heapify(heap)
    offs = (-C - 1, -C, -C + 1, -1, 1, C - 1, C, C + 1)
    order = []
    push, pop = heapq.heappush, heapq.heappop
    while heap:
        zc, c = pop(heap)
        order.append(c)
        for o in offs:
            n = c + o
            if vis[n]:
                continue
            vis[n] = True
            recv[n] = c
            if z[n] <= zc:                        # a pit or a flat: lift it a little
                z[n] = zc + EPS
            push(heap, (z[n], n))

    acc = [1.0] * (R * C)                         # every cell counts itself
    for c in reversed(order):                     # highest first -> downhill
        r = recv[c]
        if r >= 0:
            acc[r] += acc[c]
    return np.array(acc).reshape(R, C)[1:-1, 1:-1]


def rasterize_lines(gdf, shape, transform) -> np.ndarray:
    shapes = [(g, 1) for g in gdf.geometry if g is not None and not g.is_empty]
    return features.rasterize(shapes, out_shape=shape, transform=transform, fill=0,
                              all_touched=True, dtype="uint8").astype(bool)


def metres_to(mask: np.ndarray) -> np.ndarray:
    return ndimage.distance_transform_edt(~mask, sampling=CELL).astype("float32")


# --------------------------------------------------------------------- main
t0 = time.time()
with rasterio.open(need(PROC / "grid_mask.tif", "do step 3 first")) as src:
    inside = src.read(1) == 1
    transform = src.transform
shape = inside.shape
print(f"grid: {shape[1]} x {shape[0]} cells of {CELL:.0f} m")

elev_raw = read_same_grid(need(PROC / "elevation_30m.tif", "run step 5 first"), shape).astype("float64")
elev_nan = elev_raw == NODATA
elev = np.where(elev_nan, 0.0, elev_raw)

print("1) land cover and the sea")
landcover = make_landcover(shape, transform)
tidal = tidal_water(landcover)
domain = inside & ~tidal
print(f"   tidal water: {tidal.sum() * CELL * CELL / 1e6:.0f} km2 of the box; "
      f"model area (inside Mumbai, no tidal water): {domain.sum() * CELL * CELL / 1e6:.0f} km2")
tick("land cover done", t0)

print("2) slope")
slope = slope_degrees(elev)
tick(f"slope done (median {np.median(slope[domain]):.2f} degrees on land)", t0)

print("3) wetness index (fills pits and routes the water; the slowest part, up to a minute)")
acc = hydrology(elev, tidal | elev_nan)
a_specific = acc * CELL                                       # upslope area per metre of width
tan_b = np.maximum(np.tan(np.radians(slope)), 0.001)
twi = np.log(a_specific / tan_b)
big = np.unravel_index(np.argmax(np.where(domain, acc, 0)), shape)
tick(f"TWI done (largest catchment draining through one land cell: "
     f"{acc[big] * CELL * CELL / 1e6:.1f} km2)", t0)

print("4) distances")
osm = need(RAW / "osm" / "mumbai_osm.gpkg", "run 04 --only osm")
water = gpd.read_file(osm, layer="waterways").to_crs(CRS)
roads = gpd.read_file(osm, layer="roads_major").to_crs(CRS)
dist_river = metres_to(rasterize_lines(water, shape, transform))
dist_road = metres_to(rasterize_lines(roads, shape, transform))
dist_coast = metres_to(tidal)
tick("distances done", t0)

# ------------------------------------------------------------------- save
building = read_same_grid(need(PROC / "building_fraction_30m.tif", "run step 5 first"), shape)
slope_out = np.where(tidal, NODATA, slope).astype("float32")
twi_out = np.where(tidal, NODATA, twi).astype("float32")
save_tif("slope_deg_30m.tif", slope_out, transform, NODATA)
save_tif("twi_30m.tif", twi_out, transform, NODATA)
save_tif("dist_river_m_30m.tif", dist_river, transform)
save_tif("dist_road_m_30m.tif", dist_road, transform)
save_tif("dist_coast_m_30m.tif", dist_coast, transform)
save_tif("landcover_30m.tif", landcover, transform, 0)
save_tif("land_mask_30m.tif", domain.astype("uint8"), transform)
print("5) saved 7 files in data/processed")

# ------------------------------------------------- check: same grid everywhere
print("6) alignment check (every layer must have the grid's size and position)")
all_ok = True
for name in ["elevation_30m", "slope_deg_30m", "twi_30m", "dist_river_m_30m", "dist_road_m_30m",
             "dist_coast_m_30m", "landcover_30m", "land_mask_30m", "building_fraction_30m",
             "building_count_30m"]:
    with rasterio.open(PROC / f"{name}.tif") as r:
        ok = r.shape == shape and r.transform == transform and r.crs.to_epsg() == 32643
    all_ok &= ok
    print(f"   {name:<22} {'OK' if ok else 'NOT ALIGNED'}")
print("   ALL LAYERS ALIGNED" if all_ok else "   PROBLEM: some layers are not aligned")

# ------------------------------------------------------------- summary table
layers = {
    "elevation_m": np.where(elev_nan, np.nan, elev_raw),
    "slope_deg": np.where(tidal, np.nan, slope),
    "twi": np.where(tidal, np.nan, twi),
    "dist_river_m": dist_river.astype("float64"),
    "dist_road_m": dist_road.astype("float64"),
    "dist_coast_m": dist_coast.astype("float64"),
    "building_fraction": building.astype("float64"),
}
rows = []
for name, arr in layers.items():
    v = arr[domain]
    v = v[np.isfinite(v)]
    q = np.percentile(v, [5, 50, 95])
    rows.append(dict(layer=name, min=v.min(), p5=q[0], median=q[1], p95=q[2], max=v.max(),
                     mean=v.mean(), cells=len(v)))
summary = pd.DataFrame(rows).round(3)
summary.to_csv(TAB / "model_layers_summary.csv", index=False)
print("\nValues inside the model area (Greater Mumbai without tidal water):")
print(summary.to_string(index=False))

lc_share = pd.Series(landcover[domain]).value_counts(normalize=True).sort_index() * 100
print("\nLand cover inside the model area:")
for code, pct in lc_share.items():
    print(f"   {code:>3}  {WORLDCOVER.get(code, '?'):<20} {pct:5.1f} %")

# ----------------------------------------------------------- overview picture
panels = [
    ("Elevation (m)", layers["elevation_m"], "terrain", None),
    ("Slope (degrees)", layers["slope_deg"], "magma_r", None),
    ("Wetness index (TWI)", layers["twi"], "viridis", None),
    ("Distance to river / drain (m)", layers["dist_river_m"], "viridis_r", None),
    ("Distance to main road (m)", layers["dist_road_m"], "viridis_r", None),
    ("Distance to tidal water (m)", layers["dist_coast_m"], "viridis_r", None),
    ("Building share of cell", layers["building_fraction"], "Greys", (0, 0.5)),
    ("Land cover (WorldCover)", None, None, None),
    ("Model area (1 = used)", domain.astype(float), "Blues", (0, 1)),
]
fig, axes = plt.subplots(3, 3, figsize=(13, 19), dpi=110)
for ax, (title, arr, cmap, lim) in zip(axes.ravel(), panels):
    ax.set_title(title, fontsize=12)
    ax.axis("off")
    if title.startswith("Land cover"):
        codes = sorted(WORLDCOVER)
        idx = np.zeros(shape, dtype="int16")
        for i, c in enumerate(codes):
            idx[landcover == c] = i
        cm = matplotlib.colors.ListedColormap([WC_COLOURS[c] for c in codes])
        ax.imshow(np.ma.masked_where(~domain, idx), cmap=cm, vmin=0, vmax=len(codes) - 1,
                  interpolation="nearest")
        present = [c for c in codes if (landcover[domain] == c).any()]
        ax.legend(handles=[Patch(facecolor=WC_COLOURS[c], label=WORLDCOVER[c]) for c in present],
                  loc="lower left", fontsize=7, frameon=True)
        continue
    shown = np.ma.masked_where(~domain | ~np.isfinite(arr), arr)
    if lim is None:
        lim = tuple(np.percentile(arr[domain & np.isfinite(arr)], [2, 98]))
    im = ax.imshow(shown, cmap=cmap, vmin=lim[0], vmax=lim[1], interpolation="nearest")
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02, shrink=0.8)
fig.suptitle("Model layers on the 30 m grid - Greater Mumbai", fontsize=16, y=0.995)
fig.tight_layout()
out_png = FIG / "model_layers_overview.png"
fig.savefig(out_png)
print(f"\npicture saved: {out_png}")
print(f"summary saved: {TAB / 'model_layers_summary.csv'}")
print(f"done in {time.time() - t0:.0f} s")

"""Step 3: study-area boundary + the common 30 m grid.
Run from the project folder:
    .\.venv\Scripts\python.exe scripts\03_study_area_grid.py
"""
from pathlib import Path

import numpy as np
import osmnx as ox
import rasterio
from rasterio import features
from rasterio.transform import from_origin
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
FIG = ROOT / "outputs" / "figures"
for d in (RAW, PROC, FIG):
    d.mkdir(parents=True, exist_ok=True)

CRS = "EPSG:32643"   # WGS 84 / UTM zone 43N
CELL = 30.0          # metres

# 1) boundary from OpenStreetMap (one web request)
city = ox.geocode_to_gdf("Mumbai, Maharashtra, India")
print(city.drop(columns="geometry").T.head(12))
assert city.geom_type.isin(["Polygon", "MultiPolygon"]).all(), "no polygon returned"

# 2) project to metres and save
city = city.to_crs(CRS)
area_km2 = city.area.sum() / 1e6
print(f"\nboundary area: {area_km2:.0f} km2  (expect roughly 440 to 610)")
city[["geometry"]].to_file(RAW / "mumbai_boundary.gpkg", driver="GPKG")

# 3) grid snapped to multiples of 30 m
minx, miny, maxx, maxy = city.total_bounds
minx = np.floor(minx / CELL) * CELL
miny = np.floor(miny / CELL) * CELL
maxx = np.ceil(maxx / CELL) * CELL
maxy = np.ceil(maxy / CELL) * CELL
width = int(round((maxx - minx) / CELL))
height = int(round((maxy - miny) / CELL))
transform = from_origin(minx, maxy, CELL, CELL)

# 4) mask: 1 inside the city, 0 outside
mask = features.rasterize(
    [(geom, 1) for geom in city.geometry],
    out_shape=(height, width), transform=transform, fill=0, dtype="uint8",
)
profile = dict(driver="GTiff", height=height, width=width, count=1, dtype="uint8",
               crs=CRS, transform=transform, nodata=255, compress="deflate")
with rasterio.open(PROC / "grid_mask.tif", "w", **profile) as dst:
    dst.write(mask, 1)

inside = int(mask.sum())
print(f"grid: {width} columns x {height} rows = {width * height:,} cells")
print(f"cells inside Mumbai: {inside:,}  = {inside * CELL * CELL / 1e6:.0f} km2")
print(f"bounds (UTM 43N, m): x {minx:.0f} to {maxx:.0f}, y {miny:.0f} to {maxy:.0f}")

# 5) picture for a visual check
fig, ax = plt.subplots(figsize=(5, 8))
ax.imshow(mask, cmap="Greens", extent=(minx, maxx, miny, maxy))
ax.set_title(f"Study-area mask, {CELL:.0f} m cells ({width} x {height})")
ax.set_xlabel("Easting (m)")
ax.set_ylabel("Northing (m)")
fig.savefig(FIG / "step3_study_area_mask.png", dpi=150, bbox_inches="tight")
print("saved: data/raw/mumbai_boundary.gpkg, data/processed/grid_mask.tif, outputs/figures/step3_study_area_mask.png")
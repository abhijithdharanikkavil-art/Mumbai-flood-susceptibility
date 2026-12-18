"""Step 6: convert the building footprints (and the airport) into files QGIS 2.18 can open.

Why: QGIS 2.18 cannot read GeoParquet (the Overture buildings are in that format).
This script writes GeoPackage files instead. It needs Step 4 (downloads) done first.

Run from the project folder:
    .\.venv\Scripts\python.exe scripts\06_export_for_qgis.py

Makes
    data/processed/buildings_mumbai.gpkg    layer "buildings"  - every footprint whose
                                            centre is inside Greater Mumbai (UTM 43N)
    data/processed/osm_for_qgis.gpkg        layers "airport_area", "airport_runway",
                                            "waterways" and "roads_major" (lines cut at the
                                            Mumbai outline, so nothing runs into the sea)

Skips a file that already exists; use --force to make it again.
Memory is small on purpose: the buildings are copied in chunks of 20,000.
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import geopandas as gpd
import pyarrow.parquet as pq
import shapely
from pyogrio import write_dataframe

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
BOUNDARY = RAW / "mumbai_boundary.gpkg"
BUILDINGS_PQ = RAW / "buildings" / "buildings_overture_mumbai.parquet"
OSM_GPKG = RAW / "osm" / "mumbai_osm.gpkg"
OUT_BUILD = PROC / "buildings_mumbai.gpkg"
OUT_OSM = PROC / "osm_for_qgis.gpkg"
CRS = "EPSG:32643"
PROC.mkdir(parents=True, exist_ok=True)


def export_buildings(force: bool) -> None:
    if OUT_BUILD.exists() and not force:
        print(f"buildings: {OUT_BUILD.name} already exists - skipped (use --force to redo)")
        return
    if not BUILDINGS_PQ.exists():
        print("buildings: parquet missing - run 04_download_layers.py --only buildings first")
        return

    poly = gpd.read_file(BOUNDARY).to_crs(CRS).union_all()
    shapely.prepare(poly)
    tmp = OUT_BUILD.with_name("buildings_mumbai_part.gpkg")      # so a broken file is never used
    if tmp.exists():
        tmp.unlink()

    pf = pq.ParquetFile(BUILDINGS_PQ)
    total, read, kept, first = pf.metadata.num_rows, 0, 0, True
    for i, batch in enumerate(pf.iter_batches(batch_size=20000, columns=["geometry"])):
        geoms = shapely.from_wkb(batch.column(0).to_numpy(zero_copy_only=False))
        gs = gpd.GeoSeries(geoms, crs="EPSG:4326").to_crs(CRS)
        read += len(gs)
        gs = gs[~(gs.isna() | gs.is_empty)]
        cen = gs.centroid
        gs = gs[shapely.contains_xy(poly, cen.x.to_numpy(), cen.y.to_numpy())]
        if len(gs):
            gdf = gpd.GeoDataFrame({"area_m2": gs.area.round(1).to_numpy()},
                                   geometry=gs.values, crs=CRS)
            write_dataframe(gdf, tmp, layer="buildings", driver="GPKG",
                            geometry_type="MultiPolygon", promote_to_multi=True,
                            append=not first)
            first = False
            kept += len(gdf)
        if i % 5 == 0:
            print(f"   read {read:,} of {total:,}   kept {kept:,}")
    if first:
        print("buildings: nothing inside the boundary - no file written")
        return
    tmp.replace(OUT_BUILD)
    print(f"buildings: {kept:,} footprints -> {OUT_BUILD.name}  ({OUT_BUILD.stat().st_size / 1e6:.0f} MB)")


def read_osm(layer: str):
    try:
        return gpd.read_file(OSM_GPKG, layer=layer).to_crs(CRS)
    except Exception as err:
        print(f"osm: layer '{layer}' not found - skipped ({err})")
        return None


def export_osm(force: bool) -> None:
    """Airport (split into area + runway) and rivers/roads cut at the Mumbai outline."""
    if OUT_OSM.exists() and not force:
        print(f"osm: {OUT_OSM.name} already exists - skipped (use --force to redo)")
        return
    if not OSM_GPKG.exists():
        print("osm: data/raw/osm/mumbai_osm.gpkg missing - skipped (run 04 --only osm)")
        return
    poly = gpd.read_file(BOUNDARY).to_crs(CRS).union_all()
    parts = {}
    air = read_osm("airport")
    if air is not None:
        parts["airport_area"] = air[air.geom_type.isin(["Polygon", "MultiPolygon"])]
        parts["airport_runway"] = air[air.geom_type.isin(["LineString", "MultiLineString"])]
    for layer in ("waterways", "roads_major"):          # lines would otherwise run into the sea
        g = read_osm(layer)
        if g is not None:
            g = g.clip(poly)
            parts[layer] = g[g.geom_type.isin(["LineString", "MultiLineString"])]
    if OUT_OSM.exists():
        OUT_OSM.unlink()
    for layer, part in parts.items():
        if len(part):
            write_dataframe(part, OUT_OSM, layer=layer, driver="GPKG")
        print(f"osm: {layer}: {len(part)} features")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="make the files again")
    args = ap.parse_args()
    if not BOUNDARY.exists():
        raise SystemExit("Missing data/raw/mumbai_boundary.gpkg - do Step 3 first.")
    export_osm(args.force)
    export_buildings(args.force)
    print("done")


if __name__ == "__main__":
    main()

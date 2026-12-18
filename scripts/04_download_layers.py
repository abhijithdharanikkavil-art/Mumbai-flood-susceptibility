"""Step 4: download the raw layers for ALL of Greater Mumbai.
Every layer is skipped if its file already exists, so you can run it again safely.

Run from the project folder:
    .\.venv\Scripts\python.exe scripts\04_download_layers.py              (everything)
    .\.venv\Scripts\python.exe scripts\04_download_layers.py --only dem   (one layer)
    .\.venv\Scripts\python.exe scripts\04_download_layers.py --force      (download again)

Layer       Source                                         File
dem         Copernicus GLO-30 DEM (AWS open data)          data/raw/dem/dem_glo30_mumbai.tif
landcover   ESA WorldCover 2021 (AWS open data)            data/raw/landcover/worldcover_2021_mumbai.tif
buildings   Overture Maps buildings                        data/raw/buildings/buildings_overture_mumbai.parquet
osm         OpenStreetMap: rivers/drains, places,          data/raw/osm/mumbai_osm.gpkg
            airport, main roads

The two rasters are Cloud-Optimised GeoTIFFs: only the Mumbai window is read,
not the whole file.
Needs: data/raw/mumbai_boundary.gpkg (made in Step 3).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
BOUNDARY = RAW / "mumbai_boundary.gpkg"
PAD = 0.01   # degrees of margin around Mumbai

DEM_URL = ("https://copernicus-dem-30m.s3.amazonaws.com/"
           "Copernicus_DSM_COG_10_N{lat:02d}_00_E072_00_DEM/"
           "Copernicus_DSM_COG_10_N{lat:02d}_00_E072_00_DEM.tif")
LANDCOVER_URL = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
                 "ESA_WorldCover_10m_2021_v200_N18E072_Map.tif")
GDAL_ENV = dict(
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
    GDAL_HTTP_MAX_RETRY="4",
    GDAL_HTTP_RETRY_DELAY="2",
)


def mumbai_bounds_lonlat() -> tuple:
    """(west, south, east, north) of the Mumbai boundary plus a small margin."""
    b = gpd.read_file(BOUNDARY).to_crs("EPSG:4326").total_bounds
    return (b[0] - PAD, b[1] - PAD, b[2] + PAD, b[3] + PAD)


def clip_raster(src_path: str, bounds_lonlat: tuple, out_path: Path) -> None:
    """Read only the window that covers bounds_lonlat and save it as a GeoTIFF."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.Env(**GDAL_ENV), rasterio.open(src_path) as src:
        b = tuple(bounds_lonlat)
        if src.crs and src.crs.to_epsg() != 4326:
            b = transform_bounds("EPSG:4326", src.crs, *b, densify_pts=21)
        win = from_bounds(*b, transform=src.transform).round_offsets(op="floor").round_lengths(op="ceil")
        data = src.read(window=win)
        profile = src.profile.copy()
        profile.update(driver="GTiff", height=data.shape[1], width=data.shape[2],
                       transform=src.window_transform(win), compress="deflate", tiled=False)
        profile.pop("blockxsize", None)
        profile.pop("blockysize", None)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(data)


def get_dem(out: Path, bounds: tuple) -> None:
    """Mumbai lies across two 1-degree DEM tiles (N18 and N19): clip both, then join."""
    west, south, east, north = bounds
    parts = []
    for lat in range(int(np.floor(south)), int(np.floor(north)) + 1):
        lo, hi = max(south, lat), min(north, lat + 1)
        if lo >= hi:
            continue
        tmp = out.with_name(f"_tmp_dem_N{lat}.tif")
        print(f"   DEM tile N{lat:02d}: window lat {lo:.3f} to {hi:.3f}")
        clip_raster(DEM_URL.format(lat=lat), (west, lo, east, hi), tmp)
        parts.append(tmp)
    sources = [rasterio.open(p) for p in parts]
    try:
        mosaic, transform = merge(sources)
        profile = sources[0].profile.copy()
        profile.update(height=mosaic.shape[1], width=mosaic.shape[2], transform=transform)
    finally:
        for s in sources:
            s.close()
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(mosaic)
    for p in parts:
        p.unlink()


def get_buildings(out: Path, bounds: tuple) -> None:
    """Overture Maps buildings for the whole Mumbai box (a few minutes, 100-300 MB)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    west, south, east, north = bounds
    exe = shutil.which("overturemaps") or str(Path(sys.executable).parent / "overturemaps.exe")
    part = out.with_suffix(".part")          # so a broken download is never mistaken for a good file
    subprocess.run(
        [exe, "download", f"--bbox={west},{south},{east},{north}",
         "-f", "geoparquet", "--type=building", "-o", str(part)],
        check=True,
    )
    part.replace(out)


def _clean(gdf: gpd.GeoDataFrame, keep: list) -> gpd.GeoDataFrame:
    gdf = gdf.reset_index(drop=True)
    cols = [c for c in keep if c in gdf.columns]
    gdf = gdf[cols + ["geometry"]].copy()
    for c in cols:
        gdf[c] = gdf[c].where(gdf[c].notna(), "").astype(str)   # missing -> empty text
    return gdf


OVERPASS_SERVERS = [                       # public OpenStreetMap query servers, tried in turn
    "https://overpass-api.de/api",
    "https://overpass.private.coffee/api",
    "https://overpass.kumi.systems/api",
]                                          # (the openstreetmap.fr server refuses us: 403)
WAITS = [30, 60, 120]                      # seconds to wait between rounds (backoff)


def _osm_query(ox, bbox: tuple, tags: dict):
    """One OSM request for the box (west, south, east, north).

    Tries every server, and goes round again after a growing wait (the free servers are
    often at capacity). Returns a GeoDataFrame. Raises RuntimeError if all attempts fail.
    An empty answer counts as a failure too: Mumbai surely has rivers, roads and places,
    so "no data" means the server was busy or timed out.
    """
    last = ""
    for rnd in range(len(WAITS) + 1):
        for server in OVERPASS_SERVERS:
            ox.settings.overpass_url = server
            host = server.split("//")[1].split("/")[0]
            try:
                return ox.features_from_bbox(bbox=bbox, tags=tags)
            except Exception as err:
                if type(err).__name__ == "InsufficientResponseError":
                    last = "empty answer (server busy or query timed out)"
                else:
                    last = " ".join(str(err).split())[:160]
                print(f"      {host}: {last}")
        if rnd < len(WAITS):
            print(f"      all servers failed - waiting {WAITS[rnd]} s, then trying again "
                  f"({rnd + 1}/{len(WAITS)})")
            time.sleep(WAITS[rnd])
    raise RuntimeError(last or "no server answered")


def get_osm(out: Path) -> None:
    """Rivers and drains, places, airport and main roads inside the Mumbai boundary."""
    import osmnx as ox

    ox.settings.use_cache = True
    ox.settings.cache_folder = str(ROOT / "cache")
    ox.settings.requests_timeout = 300
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    part = out.with_name(out.stem + "_part.gpkg")      # only renamed when every layer worked
    if part.exists():
        part.unlink()
    city = gpd.read_file(BOUNDARY)
    west, south, east, north = city.to_crs("EPSG:4326").total_bounds
    poly = city.to_crs("EPSG:32643").union_all()
    # Ask for the simple box (a short request). The detailed coastline polygon makes a
    # request with tens of thousands of numbers, which the free servers often refuse.

    queries = [
        ("waterways", {"waterway": True}, ["LineString", "MultiLineString"], ["name", "waterway"]),
        ("places", {"place": True}, ["Point"], ["name", "place"]),
        ("airport", {"aeroway": ["aerodrome", "runway", "terminal"]}, None, ["name", "aeroway"]),
        ("roads_major", {"highway": ["motorway", "trunk", "primary", "secondary"]},
         ["LineString", "MultiLineString"], ["name", "highway"]),
    ]
    failed = []
    for i, (layer, tags, geom_types, keep) in enumerate(queries):
        print(f"   OSM {layer} ... (can take a minute)")
        try:
            gdf = _osm_query(ox, (west, south, east, north), tags)
        except RuntimeError as err:
            print(f"   [FAILED] {layer}: {err}")
            failed = [q[0] for q in queries[i:]]     # this layer and the ones not yet tried
            break                                    # servers are busy - do not hammer them
        if geom_types:
            gdf = gdf[gdf.geometry.type.isin(geom_types)]
        gdf = _clean(gdf, keep).to_crs("EPSG:32643")
        gdf = gdf[gdf.intersects(poly)]                  # box -> real Mumbai outline
        if layer == "places":
            gdf = gdf[gdf["name"] != ""]
        if len(gdf) == 0:
            print(f"   OSM {layer}: no features inside Mumbai")
            continue
        gdf.to_file(part, layer=layer, driver="GPKG")
        print(f"   OSM {layer}: {len(gdf)} features")
    if failed:
        raise SystemExit(
            f"\nOSM layers not downloaded: {', '.join(failed)}.\n"
            "The free OpenStreetMap servers were busy or refused the request. Wait a few\n"
            "minutes and run the same command again (finished layers are cached, so it\n"
            "is quick).")
    if not part.exists():
        raise SystemExit("OSM returned no features at all - check the boundary file.")
    part.replace(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=["dem", "landcover", "buildings", "osm"])
    ap.add_argument("--force", action="store_true", help="download again even if the file exists")
    args = ap.parse_args()

    if not BOUNDARY.exists():
        raise SystemExit("Missing data/raw/mumbai_boundary.gpkg - do Step 3 first.")
    bounds = mumbai_bounds_lonlat()
    print("download window lon/lat (W,S,E,N):", tuple(round(v, 4) for v in bounds))

    jobs = {
        "dem": (RAW / "dem" / "dem_glo30_mumbai.tif", lambda o: get_dem(o, bounds)),
        "landcover": (RAW / "landcover" / "worldcover_2021_mumbai.tif",
                      lambda o: clip_raster(LANDCOVER_URL, bounds, o)),
        "buildings": (RAW / "buildings" / "buildings_overture_mumbai.parquet",
                      lambda o: get_buildings(o, bounds)),
        "osm": (RAW / "osm" / "mumbai_osm.gpkg", get_osm),
    }
    for name in (args.only or list(jobs)):
        out, fn = jobs[name]
        if out.exists() and not args.force:
            print(f"[skip] {name}: {out.name} already exists")
            continue
        print(f"[{name}] working ...")
        fn(out)
        if not out.exists():
            print(f"[{name}] no file was made - see the message above")
            continue
        print(f"[{name}] done: {out.name}, {out.stat().st_size / 1e6:.1f} MB")

    print("\nFiles now in data/raw:")
    for p in sorted(RAW.rglob("*")):
        if p.is_file() and p.suffix in {".tif", ".parquet", ".gpkg"}:
            print(f"   {p.relative_to(ROOT)}  {p.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

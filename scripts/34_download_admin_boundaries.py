"""Step 34: download the administrative boundaries of Mumbai (ward candidates) from OpenStreetMap.
Run: .\.venv\Scripts\python.exe scripts\34_download_admin_boundaries.py      (1-3 minutes, needs internet)
Only public OpenStreetMap data is READ (same free servers as step 4). It makes ONE new file:
    data/raw/osm/mumbai_admin_boundaries.gpkg
and prints which admin level holds the wards (BMC has 24: A, B, C ... T), so we can pick them next.
Nothing existing is changed. If the file already exists the script stops.
"""
import importlib.util
from pathlib import Path

import geopandas as gpd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("dl", ROOT / "scripts" / "04_download_layers.py")
dl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dl)                      # re-use the server list and retry code of step 4
OUT = ROOT / "data/raw/osm/mumbai_admin_boundaries.gpkg"


def keep_mumbai_polygons(gdf):
    """Keep administrative polygons whose middle point lies in Mumbai (+2 km); return them in UTM 43N."""
    gdf = gdf.reset_index()
    gdf = gdf[gdf.geometry.type.isin(["Polygon", "MultiPolygon"])]
    if "boundary" in gdf.columns:
        gdf = gdf[gdf["boundary"] == "administrative"]
    keep = [c for c in ("id", "name", "admin_level", "ref", "alt_name", "official_name", "name:en") if c in gdf.columns]
    gdf = dl._clean(gdf, keep).to_crs("EPSG:32643")
    city = gpd.read_file(dl.BOUNDARY).to_crs("EPSG:32643").union_all()
    return gdf[gdf.geometry.representative_point().within(city.buffer(2000))]


def summary(gdf):
    print(f"\nAdministrative polygons inside Mumbai: {len(gdf)}")
    for level, g in gdf.groupby("admin_level"):
        names = sorted(f"{r['name']}" + (f" [{r['ref']}]" if r.get("ref") else "") for _, r in g.iterrows() if r["name"])
        print(f"\nadmin_level {level}: {len(g)} polygons, together {g.area.sum() / 1e6:.0f} km2")
        print("   " + "; ".join(names[:45]) + (" ..." if len(names) > 45 else ""))


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT.relative_to(ROOT)} already exists - nothing changed.")
    import osmnx as ox

    ox.settings.use_cache, ox.settings.cache_folder, ox.settings.requests_timeout = True, str(ROOT / "cache"), 300
    print("Asking OpenStreetMap for admin levels 8-11 (can take a minute) ...")
    raw = dl._osm_query(ox, dl.mumbai_bounds_lonlat(), {"admin_level": ["8", "9", "10", "11"]})
    gdf = keep_mumbai_polygons(raw)
    if len(gdf) == 0:
        raise SystemExit("OpenStreetMap gave no boundary polygons for Mumbai - tell me and we use another source.")
    summary(gdf)
    gdf.to_file(OUT, layer="admin", driver="GPKG")
    print(f"\nSaved: {OUT.relative_to(ROOT)}  ({len(gdf)} polygons)\nRESULT: BOUNDARIES DOWNLOADED")


if __name__ == "__main__":
    main()

"""Step 9: check that Google Earth Engine works from Python, and count the Sentinel-1
radar images that cover Greater Mumbai in each monsoon (June-September).

Run from the project folder. The first time, give your Earth Engine Cloud project ID:
    .\.venv\Scripts\python.exe scripts\08_gee_connect_test.py --project YOUR_PROJECT_ID
It is then remembered in config/gee_project.txt (a small local file, not shared anywhere),
so later runs need no option:
    .\.venv\Scripts\python.exe scripts\08_gee_connect_test.py

You must have signed in once with:   .\.venv\Scripts\earthengine.exe authenticate
This script only READS public data. It does not export or change anything in your account.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd

ROOT = Path(__file__).resolve().parents[1]
BOUNDARY = ROOT / "data" / "raw" / "mumbai_boundary.gpkg"
CONFIG = ROOT / "config" / "gee_project.txt"
YEARS = range(2016, 2026)            # Sentinel-1A works from 2014; 1B stopped in Dec 2021
MONSOON = ("06-01", "10-01")         # June 1 to September 30


def get_project(arg: str | None) -> str:
    if arg:
        CONFIG.parent.mkdir(parents=True, exist_ok=True)
        CONFIG.write_text(arg.strip() + "\n", encoding="utf-8")
        return arg.strip()
    if CONFIG.exists():
        return CONFIG.read_text(encoding="utf-8").strip()
    raise SystemExit(
        "I do not know your Earth Engine project ID yet. Run once with:\n"
        "    .\\.venv\\Scripts\\python.exe scripts\\08_gee_connect_test.py --project YOUR_PROJECT_ID\n"
        "(the ID looks like  my-project-12345 ; see the project selector at the top of\n"
        "console.cloud.google.com)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", help="your Earth Engine Cloud project ID (remembered after the first run)")
    args = ap.parse_args()
    project = get_project(args.project)

    import ee

    try:
        ee.Initialize(project=project)
    except Exception as err:
        raise SystemExit(
            f"\nEarth Engine would not start: {err}\n\n"
            "Usual reasons: (1) the project ID is mistyped, (2) the project is not registered\n"
            "for Earth Engine (https://code.earthengine.google.com/register), (3) you are not\n"
            "signed in - run  .\\.venv\\Scripts\\earthengine.exe authenticate  again.")
    print(f"Earth Engine started with project '{project}'")

    w, s, e, n = gpd.read_file(BOUNDARY).to_crs("EPSG:4326").total_bounds
    box = ee.Geometry.Rectangle([float(w), float(s), float(e), float(n)])

    s1 = (ee.ImageCollection("COPERNICUS/S1_GRD")
          .filterBounds(box)
          .filter(ee.Filter.eq("instrumentMode", "IW"))
          .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV")))
    first = ee.Date(s1.aggregate_min("system:time_start")).format("YYYY-MM-dd").getInfo()
    total = s1.size().getInfo()
    print(f"Sentinel-1 (IW, VV) images over the Mumbai box: {total}, first one on {first}\n")

    print("Images per monsoon (June-September), split by satellite direction:")
    print(f"   {'year':<6}{'images':>7}   directions")
    for year in YEARS:
        col = s1.filterDate(f"{year}-{MONSOON[0]}", f"{year}-{MONSOON[1]}")
        n_img = col.size().getInfo()
        dirs = col.aggregate_histogram("orbitProperties_pass").getInfo() if n_img else {}
        print(f"   {year:<6}{n_img:>7}   {dirs}")
    print("\nEarth Engine works. Paste this whole output to continue.")


if __name__ == "__main__":
    main()

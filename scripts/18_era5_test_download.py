r"""Step 18a (fix 7): a SMALL test download of extra weather variables (ERA5) from the Copernicus Climate Data Store.

Why a test first: before downloading 45 years we must check three things with ONE tiny request each:
  1. your CDS account, token and licence work,
  2. the request can be cut to our 16 x 16 box (same 0.25 deg cells as the IMD rain),
  3. the variable names are accepted and the values look plausible.

What it downloads (1 day only: 26 July 2005, the day before the big Mumbai flood; about a few hundred KB in total):
  single levels   : total column water vapour, mean sea level pressure, sea surface temperature, 10 m u and v wind, CAPE
  pressure level  : 850 hPa u wind, v wind, specific humidity
  daily mean, UTC day, box lat 17.25-21.0 N, lon 72.0-75.75 E (the IMD box).
Files go to data/era5/test/ . Nothing else on disk is touched. Run it a second time and it re-uses what is already there
(delete the folder data/era5/test to repeat the download).

Before running (the script tells you if one of these is missing):
  - the package:  .\.venv\Scripts\python.exe -m pip install "cdsapi>=0.7.7"
  - the file  C:\Users\<you>\.cdsapirc  with your CDS url and personal token (the script only checks that the file exists,
    it never reads or prints it)
  - the licence accepted once on each of the two dataset pages (bottom of the download form, logged in):
      https://cds.climate.copernicus.eu/datasets/derived-era5-single-levels-daily-statistics
      https://cds.climate.copernicus.eu/datasets/derived-era5-pressure-levels-daily-statistics

Run:  .\.venv\Scripts\python.exe scripts\18_era5_test_download.py     (or the VS Code Run button; no arguments)
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "era5" / "test"

AREA = [21.0, 72.0, 17.25, 75.75]                 # North, West, South, East = the IMD box (16 x 16 cells of 0.25 deg)
DAY = {"year": "2005", "month": "07", "day": "26"}
MUMBAI = (19.0, 72.75)                            # one of the four IMD cells over Mumbai (lat, lon)

URL_SL = "https://cds.climate.copernicus.eu/datasets/derived-era5-single-levels-daily-statistics"
URL_PL = "https://cds.climate.copernicus.eu/datasets/derived-era5-pressure-levels-daily-statistics"

REQUESTS = [
    ("single_levels", "derived-era5-single-levels-daily-statistics", URL_SL, {
        "product_type": "reanalysis",
        "variable": ["total_column_water_vapour", "mean_sea_level_pressure", "sea_surface_temperature",
                     "10m_u_component_of_wind", "10m_v_component_of_wind",
                     "convective_available_potential_energy"],
        **{k: [v] if k != "year" else v for k, v in DAY.items()},
        "daily_statistic": "daily_mean", "time_zone": "utc+00:00", "frequency": "1_hourly", "area": AREA}),
    ("pressure_850", "derived-era5-pressure-levels-daily-statistics", URL_PL, {
        "product_type": "reanalysis",
        "variable": ["u_component_of_wind", "v_component_of_wind", "specific_humidity"],
        "pressure_level": ["850"],
        **{k: [v] if k != "year" else v for k, v in DAY.items()},
        "daily_statistic": "daily_mean", "time_zone": "utc+00:00", "frequency": "1_hourly", "area": AREA}),
]

# rough plausibility hints for a monsoon day (NOT pass/fail), keyed by the start of the short variable name
HINTS = {"tcwv": "about 50-65 kg/m2 in the monsoon", "msl": "about 99,000-101,000 Pa", "sst": "about 300-303 K over the sea (land = missing)",
         "u10": "westerly = positive, a few m/s", "v10": "a few m/s", "cape": "0-3000 J/kg", "u": "westerly jet: +10 to +20 m/s on active days",
         "v": "a few m/s", "q": "about 0.010-0.014 kg/kg"}


def say(msg: str = "") -> None:
    print(msg.encode("ascii", "replace").decode("ascii"))


def download(client, dataset: str, request: dict, target: Path, url: str) -> bool:
    if target.exists() and target.stat().st_size > 0:
        say(f"  already there: {target.name} ({target.stat().st_size / 1024:.0f} KB) - re-using it")
        return True
    try:
        client.retrieve(dataset, request).download(str(target))
        return True
    except Exception as e:                                                   # the CDS client raises many kinds of errors
        text = str(e)
        say(f"  FAILED: {type(e).__name__}: {text[:600]}")
        low = text.lower()
        if "licen" in low or "terms" in low or "accept" in low:
            say(f"  -> The licence is probably not accepted yet. Open {url} while logged in, scroll to the bottom of the")
            say("     download form, tick the licence, then run this script again.")
        elif "area" in low:
            say("  -> The server did not accept the 'area' key for this dataset. Paste this message to me: then we use the")
            say("     hourly ERA5 dataset instead (it accepts a box) and build the daily means ourselves.")
        elif "unauthor" in low or "401" in low or "403" in low or "token" in low or "key" in low:
            say("  -> Login problem: the token in your .cdsapirc may be wrong or expired. Check it on your CDS profile page")
            say("     (never paste the token here).")
        else:
            say("  -> Paste this message to me.")
        if target.exists() and target.stat().st_size == 0:
            target.unlink()
        return False


def unpack(path: Path) -> list[Path]:
    """The daily-statistics datasets give a zip with netCDF files; if it is a plain netCDF, use it as it is."""
    with open(path, "rb") as f:
        head = f.read(4)
    if head[:2] == b"PK":
        folder = path.with_suffix("")
        folder.mkdir(exist_ok=True)
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():                                          # only plain file names, no folders
                if name.endswith("/") or ".." in name or name.startswith(("/", "\\")):
                    continue
                (folder / Path(name).name).write_bytes(z.read(name))
        return sorted(folder.glob("*.nc"))
    return [path]


def describe(files: list[Path]) -> dict:
    import xarray as xr
    info = {"ok": False, "shape": None}
    for fp in files:
        ds = xr.open_dataset(fp, engine="netcdf4")
        lat = next((n for n in ("latitude", "lat") if n in ds.coords), None)
        lon = next((n for n in ("longitude", "lon") if n in ds.coords), None)
        say(f"  file {fp.name}: dims {dict(ds.sizes)}")
        if lat and lon:
            say(f"    lat {float(ds[lat].min()):.2f} .. {float(ds[lat].max()):.2f} ({ds.sizes[lat]} values), "
                f"lon {float(ds[lon].min()):.2f} .. {float(ds[lon].max()):.2f} ({ds.sizes[lon]} values)")
            info["shape"] = (ds.sizes[lat], ds.sizes[lon])
        for v in ds.data_vars:
            a = ds[v]
            arr = np.asarray(a.values, dtype="float64")
            near = ""
            if lat and lon:
                p = a.sel({lat: MUMBAI[0], lon: MUMBAI[1]}, method="nearest")
                near = f" | Mumbai cell {float(np.asarray(p.values).ravel()[0]):.4g}"
            hint = next((h for k, h in sorted(HINTS.items(), key=lambda kv: -len(kv[0])) if str(v).lower().startswith(k)), "")
            say(f"    {str(v):8s} {str(a.attrs.get('long_name', ''))[:38]:38s} min {np.nanmin(arr):.4g}  mean {np.nanmean(arr):.4g}  "
                f"max {np.nanmax(arr):.4g}{near}   [{hint}]  missing {np.isnan(arr).mean() * 100:.0f} %")
        info["ok"] = True
        ds.close()
    return info


def main() -> None:
    say("ERA5 test download (fix 7): 1 day, 2 small requests")
    try:
        import cdsapi
    except ImportError:
        say("The package cdsapi is not installed in this environment. Install it with:")
        say('    .\\.venv\\Scripts\\python.exe -m pip install "cdsapi>=0.7.7"')
        say("then run this script again.")
        return
    rc = Path.home() / ".cdsapirc"
    if not rc.exists():
        say(f"No {rc} file found. It holds your CDS url and personal token (how-to: https://cds.climate.copernicus.eu/how-to-api).")
        say("Create it yourself (never paste the token here), then run this script again.")
        return
    say(f"cdsapi version {getattr(cdsapi, '__version__', '?')}; credential file found (not read).")
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        client = cdsapi.Client(quiet=True)
    except Exception as e:
        say(f"Could not start the CDS client: {type(e).__name__}: {str(e)[:300]}")
        return

    results = {}
    for name, dataset, url, request in REQUESTS:
        say(f"\n[{name}] dataset {dataset}")
        say(f"  variables: {', '.join(request['variable'])}; day {DAY['year']}-{DAY['month']}-{DAY['day']}; area N,W,S,E = {AREA}")
        target = OUT / f"era5_test_{name}.download"
        if not download(client, dataset, request, target, url):
            results[name] = "FAILED"
            continue
        say(f"  downloaded {target.stat().st_size / 1024:.0f} KB")
        try:
            files = unpack(target)
            info = describe(files)
            results[name] = f"OK, grid {info['shape']}" if info["ok"] else "downloaded but no netCDF found"
        except Exception as e:
            say(f"  could not read the file: {type(e).__name__}: {str(e)[:300]}")
            results[name] = "downloaded but unreadable"

    say("\n" + "=" * 70)
    for k, v in results.items():
        say(f"{k:15s}: {v}")
    say("Expected grid: (16, 16). Paste this whole output here; do not paste your token.")


if __name__ == "__main__":
    main()

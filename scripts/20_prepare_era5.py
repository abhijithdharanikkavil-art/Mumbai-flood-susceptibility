r"""Step 20 (fix 7): merge the downloaded ERA5 zips (script 19) into ONE daily file on the IMD box.

Run (or press the VS Code Run button, no arguments needed), after script 19 has finished:
    .\.venv\Scripts\python.exe scripts\20_prepare_era5.py

Reads   : data/era5/raw/<piece>/*.zip            (one netCDF per variable inside each zip)
Writes  : data/era5/era5_konkan_box.nc           variables tcwv, msl, sst, u10, v10, cape, u850, v850, q850 on (time, lat, lon),
                                                 the same 16 x 16 grid and ascending latitude as data/rain/imd_konkan_box.nc
Prints  : which days are present for every variable, value ranges, and a check against your one-day test files (26 Jul 2005).
The zips are only read; nothing in data/era5/raw or data/era5/test is changed. A temporary folder data/era5/_unzipped is
made and removed again. If some days are missing the file is still written and the engine (script 15) tells you exactly what
is missing when a run needs it.
"""
from __future__ import annotations

import shutil
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
ERA = ROOT / "data" / "era5"
RAW, TMP, TEST = ERA / "raw", ERA / "_unzipped", ERA / "test"
OUT = ERA / "era5_konkan_box.nc"
RAIN = ROOT / "data" / "rain" / "imd_konkan_box.nc"

# short name inside the downloaded files -> name used in our file
NAMES = {"single_levels": {"tcwv": "tcwv", "msl": "msl", "sst": "sst", "u10": "u10", "v10": "v10", "cape": "cape"},
         "pressure_850": {"u": "u850", "v": "v850", "q": "q850"}}
ORDER = ["tcwv", "u850", "v850", "q850", "msl", "sst", "cape", "u10", "v10"]


def say(msg: str = "") -> None:
    print(msg.encode("ascii", "replace").decode("ascii"), flush=True)


def tidy(da: xr.DataArray) -> xr.DataArray:
    """Give a downloaded variable the dims (time, lat, lon), ascending lat, midnight dates."""
    if "expver" in da.dims:                                                    # ERA5 / ERA5T mix: one of the two is empty at each time
        da = da.mean("expver", skipna=True)
    if "pressure_level" in da.dims:
        da = da.isel(pressure_level=0)
    ren = {a: b for a, b in (("valid_time", "time"), ("latitude", "lat"), ("longitude", "lon")) if a in da.dims}
    da = da.rename(ren).reset_coords(drop=True)
    da = da.transpose("time", "lat", "lon")
    da = da.assign_coords(time=pd.DatetimeIndex(da["time"].values).normalize())
    return da.sortby("lat").astype("float32")


def extract(zpath: Path, dest: Path) -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    files = []
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            base = Path(name).name                                              # plain file name only, never a path from the zip
            if not base.endswith(".nc") or not base:
                continue
            (dest / base).write_bytes(z.read(name))
            files.append(dest / base)
    return files


def main() -> None:
    zips = {p: sorted((RAW / p).glob("*.zip")) for p in NAMES}
    if not any(zips.values()):
        say(f"No zip files found in {RAW}. Run scripts\\19_download_era5.py first.")
        return
    if TMP.exists():
        shutil.rmtree(TMP)
    say("Reading the zips ...")
    parts: dict[str, list[xr.DataArray]] = {}
    for piece, zl in zips.items():
        say(f"  {piece}: {len(zl)} zip file(s)")
        for zp in zl:
            for fp in extract(zp, TMP / piece / zp.stem):
                ds = xr.open_dataset(fp, engine="netcdf4")
                for v in ds.data_vars:
                    final = NAMES[piece].get(str(v))
                    if final is None:
                        say(f"    skipped unknown variable '{v}' in {fp.name}")
                        continue
                    parts.setdefault(final, []).append(tidy(ds[v]).load())
                ds.close()
    shutil.rmtree(TMP, ignore_errors=True)

    merged = {}
    for name in ORDER:
        if name not in parts:
            say(f"  variable {name}: NOT found in any zip")
            continue
        da = xr.concat(parts[name], dim="time").sortby("time")
        _, keep = np.unique(da["time"].values, return_index=True)
        merged[name] = da.isel(time=keep)
    if not merged:
        say("No variables could be read.")
        return
    ds = xr.merge([v.rename(k) for k, v in merged.items()], join="outer")

    # same grid as the rain file
    if RAIN.exists():
        r = xr.open_dataset(RAIN)
        rlat, rlon = r["lat"].values, r["lon"].values
        r.close()
        if len(rlat) == ds.sizes["lat"] and len(rlon) == ds.sizes["lon"] and np.allclose(rlat, ds["lat"].values, atol=1e-3) \
                and np.allclose(rlon, ds["lon"].values, atol=1e-3):
            ds = ds.assign_coords(lat=rlat, lon=rlon)
            say(f"Grid check: the ERA5 grid is the rain grid ({len(rlat)} x {len(rlon)} cells, lat {rlat.min():.2f}-{rlat.max():.2f}, lon {rlon.min():.2f}-{rlon.max():.2f}).")
        else:
            say("WARNING: the ERA5 grid is NOT the same as the rain grid - do not use this file for the FNO. Paste this output here.")
            say(f"   ERA5 lat {ds['lat'].values.min():.3f}-{ds['lat'].values.max():.3f} ({ds.sizes['lat']}), lon {ds['lon'].values.min():.3f}-{ds['lon'].values.max():.3f} ({ds.sizes['lon']})")

    # which days are there (May 1 - Sep 30 of each year)
    t = pd.DatetimeIndex(ds["time"].values)
    say(f"\nTime axis: {t.min().date()} to {t.max().date()}, {len(t)} days in the file")
    years = sorted(set(t.year))
    rows = []
    for name in ds.data_vars:
        present = np.isfinite(ds[name].values).any(axis=(1, 2))
        s = pd.Series(present, index=t)
        for y in years:
            sy = s[(s.index.year == y) & (s.index.month >= 5) & (s.index.month <= 9)]
            rows.append({"variable": name, "year": y, "days": int(sy.sum())})
    cov = pd.DataFrame(rows).pivot(index="year", columns="variable", values="days").reindex(columns=[v for v in ORDER if v in ds.data_vars])
    short = cov[(cov < 153).any(axis=1)]
    if short.empty:
        say(f"Coverage: every variable has all 153 days (1 May - 30 Sep) in every year {years[0]}-{years[-1]}.")
    else:
        say("Coverage: years with fewer than 153 days (1 May - 30 Sep) for some variable:")
        say(short.to_string())

    say("\nValue ranges (all days, all cells; sst is empty over land):")
    for name in ds.data_vars:
        a = ds[name].values
        say(f"  {name:5s} min {np.nanmin(a):.5g}  mean {np.nanmean(a):.5g}  max {np.nanmax(a):.5g}   empty {np.isnan(a).mean() * 100:.0f} %")

    # compare with the one-day test files
    day = pd.Timestamp("2005-07-26")
    if day in t and TEST.exists():
        say("\nCheck against your one-day test files (26 Jul 2005): largest difference per variable")
        for piece in NAMES:
            for fp in sorted(TEST.glob("*.nc")):
                tds = xr.open_dataset(fp, engine="netcdf4")
                for v in tds.data_vars:
                    final = NAMES[piece].get(str(v))
                    if final is None or final not in ds.data_vars:
                        continue
                    if (piece == "single_levels") != ("pressure_level" not in tds[v].dims):
                        continue
                    a = tidy(tds[v]).load()
                    b = ds[final].sel(time=day)
                    diff = float(np.nanmax(np.abs(a.isel(time=0).values - b.values)))
                    say(f"  {final:5s} {diff:.3g}   ({'identical' if diff < 1e-3 * max(1.0, float(np.nanmax(np.abs(b.values)))) else 'DIFFERENT - paste this'})")
                tds.close()

    enc = {v: {"zlib": True, "complevel": 4, "dtype": "float32"} for v in ds.data_vars}
    ds.attrs = {"source": "ERA5 daily means (derived-era5-*-daily-statistics, Copernicus CDS), UTC day, box = IMD 16 x 16",
                "variables": "tcwv kg/m2; msl Pa; sst K; u10 v10 m/s; cape J/kg; u850 v850 m/s; q850 kg/kg (850 hPa)"}
    ds.to_netcdf(OUT, encoding=enc)
    say(f"\nSaved {OUT.relative_to(ROOT)}  ({OUT.stat().st_size / 1024:.0f} KB, variables {list(ds.data_vars)})")
    say("Next: the FNO runs with extra inputs (script 16, round 3).")


if __name__ == "__main__":
    main()

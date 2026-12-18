r"""Step 24: turn YOUR joined ERA5 file (850 hPa wind u, v and humidity q, 2001-2025) into the file the FNO scripts read.

Run (or press the VS Code Run button, no arguments needed):
    .\.venv\Scripts\python.exe scripts\24_era5_join_for_model.py

Reads   : data/era5/era5_pl_850hpa_daily_mean_2001_2025.nc        your file - it is only read, never changed
Writes  : data/era5/era5_konkan_box.nc                             variables u850, v850, q850 on (time, lat, lon),
                                                                   the same 16 x 16 grid and ascending latitude as data/rain/imd_konkan_box.nc
Only the layout changes (new names, latitude turned upside down, midnight dates); the numbers are copied unchanged. The script then
reads the new file back and compares it, number by number, with your file.

EMPTY DAYS.  The FNO engine STOPS if an input variable has no data on a day it needs (it does not guess). Your file has one such gap:
wind v on 12-16 July 2008. A short gap (up to 7 days in a row, with full days on both sides) is therefore filled here by a straight line
in time between the last full day before and the first full day after, cell by cell. These 5 values are NOT real ERA5 values; they are
listed in the printout and stored in the file's 'gap_filled' attribute. They touch about 8 of ~2200 training samples. Use --no-fill to
leave the gap empty (then script 22 stops on it, or train from 2009 with --first-year 2009).

SAFETY.  If data/era5/era5_konkan_box.nc already exists and was NOT made by this script, nothing is written (add --force to replace it).
If the grid is not the rain grid, or a value range is impossible, nothing is written either.
Options:  --src PATH   another input file     --force   replace an era5_konkan_box.nc made by something else
          --no-fill    do not fill short gaps
Uses the layout code of script 20 (tidy), so the file is the same kind of file that script 20 would have made.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ERA = ROOT / "data" / "era5"
SRC = ERA / "era5_pl_850hpa_daily_mean_2001_2025.nc"
OUT = ERA / "era5_konkan_box.nc"
RAIN = ROOT / "data" / "rain" / "imd_konkan_box.nc"

MARK = "ERA5 850 hPa daily mean, joined by script 24"           # the 'source' attribute of the file written here starts with this
NAMES = {"u": "u850", "v": "v850", "q": "q850", "u850": "u850", "v850": "v850", "q850": "q850"}
ORDER = ["u850", "v850", "q850"]
LIMITS = {"u850": (-80.0, 80.0), "v850": (-80.0, 80.0), "q850": (0.0, 0.04)}        # impossible values -> stop


def say(msg: str = "") -> None:
    print(msg.encode("ascii", "replace").decode("ascii"), flush=True)


def load_tidy():
    spec = importlib.util.spec_from_file_location("prep20", HERE / "20_prepare_era5.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.tidy


def fill_short_gaps(a: np.ndarray, t: pd.DatetimeIndex, max_run: int = 7):
    """a = (days, lat, lon). Days without a full field, in runs of at most max_run calendar-consecutive days with a full day on both
    sides, get a straight line in time between the two neighbours (cell by cell). Returns (filled copy, [(first, last) index pairs])."""
    a = a.copy()
    bad = ~np.isfinite(a).reshape(len(a), -1).all(axis=1)
    runs, i = [], 0
    while i < len(bad):
        if not bad[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(bad) and bad[j + 1]:
            j += 1
        inside = i > 0 and j + 1 < len(bad)                                   # full day on both sides
        if inside and (j - i + 1) <= max_run and (t[j + 1] - t[i - 1]).days == (j + 1) - (i - 1):    # and no calendar jump
            for k in range(i, j + 1):
                w = (k - (i - 1)) / ((j + 1) - (i - 1))
                a[k] = (1.0 - w) * a[i - 1] + w * a[j + 1]
            runs.append((i, j))
        i = j + 1
    return a.astype(np.float32), runs


def made_here(path: Path) -> bool:
    try:
        ds = xr.open_dataset(path)
    except Exception:
        return False
    try:
        return str(ds.attrs.get("source", "")).startswith(MARK)
    finally:
        ds.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", default=str(SRC), help="input file (default: data/era5/era5_pl_850hpa_daily_mean_2001_2025.nc)")
    ap.add_argument("--force", action="store_true", help="replace an era5_konkan_box.nc that was made by something else")
    ap.add_argument("--no-fill", action="store_true", help="do not fill short gaps (days without a full field)")
    args = ap.parse_args()
    src = Path(args.src)

    if not src.exists():
        say(f"Cannot find the input file {src}")
        return
    if OUT.exists() and not args.force and not made_here(OUT):
        say(f"{OUT.relative_to(ROOT)} already exists and was not made by this script, so NOTHING was written.")
        say("To replace it, run:   .\\.venv\\Scripts\\python.exe scripts\\24_era5_join_for_model.py --force")
        return

    tidy = load_tidy()
    say(f"Reading {src.name} ...")
    d = xr.open_dataset(src, engine="netcdf4")
    found = {NAMES[v]: str(v) for v in d.data_vars if str(v) in NAMES}
    for v in d.data_vars:
        if str(v) not in NAMES:
            say(f"  skipped variable '{v}' (not one of u, v, q)")
    if not found:
        say("No variable called u, v or q in the file - nothing written.")
        d.close()
        return

    arrays = {}
    for name in ORDER:
        if name in found:
            arrays[name] = tidy(d[found[name]]).load()
    d.close()
    ds = xr.Dataset(arrays)
    _, keep = np.unique(ds["time"].values, return_index=True)
    if len(keep) != ds.sizes["time"]:
        say(f"  note: {ds.sizes['time'] - len(keep)} repeated day(s) removed")
    ds = ds.isel(time=np.sort(keep)).sortby("time")

    # ---- same grid as the rain file
    if RAIN.exists():
        r = xr.open_dataset(RAIN)
        rlat, rlon = r["lat"].values, r["lon"].values
        r.close()
        same = (len(rlat) == ds.sizes["lat"] and len(rlon) == ds.sizes["lon"]
                and np.allclose(rlat, ds["lat"].values, atol=1e-3) and np.allclose(rlon, ds["lon"].values, atol=1e-3))
        if not same:
            say("STOP: the ERA5 grid is NOT the rain grid - nothing written. Paste this output here.")
            say(f"   ERA5 lat {ds['lat'].values.min():.3f}-{ds['lat'].values.max():.3f} ({ds.sizes['lat']} cells), "
                f"lon {ds['lon'].values.min():.3f}-{ds['lon'].values.max():.3f} ({ds.sizes['lon']} cells)")
            say(f"   rain lat {rlat.min():.3f}-{rlat.max():.3f} ({len(rlat)} cells), lon {rlon.min():.3f}-{rlon.max():.3f} ({len(rlon)} cells)")
            return
        ds = ds.assign_coords(lat=rlat, lon=rlon)
        say(f"Grid check: the ERA5 grid is the rain grid ({len(rlat)} x {len(rlon)} cells, lat {rlat.min():.2f}-{rlat.max():.2f}, "
            f"lon {rlon.min():.2f}-{rlon.max():.2f}).")
    else:
        say(f"WARNING: {RAIN.name} not found, the grid could not be compared with the rain grid.")

    # ---- value ranges
    say("\nValue ranges (all days, all cells):")
    for name in ds.data_vars:
        a = ds[name].values
        lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
        say(f"  {name}: min {lo:.5g}  mean {np.nanmean(a):.5g}  max {hi:.5g}")
        if lo < LIMITS[name][0] or hi > LIMITS[name][1]:
            say(f"STOP: {name} has impossible values (allowed {LIMITS[name][0]} to {LIMITS[name][1]}) - nothing written. Paste this output here.")
            return

    # ---- which days are there
    t = pd.DatetimeIndex(ds["time"].values)
    years = sorted(set(t.year))
    say(f"\nTime axis: {t.min().date()} to {t.max().date()}, {len(t)} days, years {years[0]}-{years[-1]}, months {sorted(set(t.month))}")
    rows = []
    gaps = []
    for name in ds.data_vars:
        full = np.isfinite(ds[name].values).reshape(len(t), -1).all(axis=1)
        s = pd.Series(full, index=t)
        msk = (s.index.month >= 5) & (s.index.month <= 9)
        for y in years:
            rows.append({"variable": name, "year": y, "full_days": int(s[msk & (s.index.year == y)].sum())})
        bad = s.index[~s.values]
        if len(bad):
            gaps.append((name, [str(x.date()) for x in bad]))
    cov = pd.DataFrame(rows).pivot(index="year", columns="variable", values="full_days")[list(ds.data_vars)]
    days_year = pd.Series(1, index=t[(t.month >= 5) & (t.month <= 9)]).groupby(lambda x: x.year).sum()
    short = cov[(cov.values < days_year.reindex(cov.index).values[:, None]).any(axis=1)]
    if short.empty:
        say(f"Coverage: every variable is complete on every day of the file ({int(days_year.min())}-{int(days_year.max())} days per year).")
    else:
        say("Coverage: years where some variable has days without a full 16 x 16 field (days per year with a full field):")
        say(short.to_string())
    for name, days in gaps:
        say(f"  {name} has no full field on {len(days)} day(s): {', '.join(days[:10])}{' ...' if len(days) > 10 else ''}"
            f"   (the FNO engine stops on missing days, see below)")

    # ---- fill short gaps (straight line in time between the neighbouring full days)
    filled: dict[str, list[tuple[int, int]]] = {}
    notes = []
    if gaps and not args.no_fill:
        say("\nFilling short gaps (up to 7 days in a row, full days on both sides) by a straight line in time, cell by cell:")
        for name in list(ds.data_vars):
            new_a, runs = fill_short_gaps(ds[name].values, t)
            if runs:
                ds[name] = ds[name].copy(data=new_a)
                filled[name] = runs
                for i, j in runs:
                    txt = f"{t[i].date()}..{t[j].date()} ({j - i + 1} days, between {t[i - 1].date()} and {t[j + 1].date()})"
                    notes.append(f"{name}: {txt}")
                    say(f"  {name}: {txt}.  These values are NOT real ERA5 values.")
        for name in list(ds.data_vars):
            left = ~np.isfinite(ds[name].values).reshape(len(t), -1).all(axis=1)
            if left.any():
                say(f"  WARNING: {name} still has {int(left.sum())} day(s) without a full field (gap too long): the FNO engine will stop on them.")
    elif gaps:
        say("\n--no-fill: the gap is left empty; script 22 will stop on it (or use --first-year 2009).")

    # ---- write (to a temporary file first, so a failure never leaves a half-written era5_konkan_box.nc)
    ds.attrs = {"source": f"{MARK} from {src.name}, UTC day, box = IMD 16 x 16",
                "variables": "u850 v850 m/s; q850 kg/kg (all at 850 hPa)"}
    if notes:
        ds.attrs["gap_filled"] = "straight line in time, NOT real ERA5 values: " + "; ".join(notes)
    enc = {v: {"zlib": True, "complevel": 4, "dtype": "float32"} for v in ds.data_vars}
    tmp = OUT.with_name(OUT.stem + "_tmp.nc")
    ds.to_netcdf(tmp, encoding=enc)
    os.replace(tmp, OUT)
    say(f"\nSaved {OUT.relative_to(ROOT)}  ({OUT.stat().st_size / 1024:.0f} KB, variables {list(ds.data_vars)})")

    # ---- read it back and compare with your file, number by number (independent of tidy: latitude is turned by hand)
    new = xr.open_dataset(OUT)
    old = xr.open_dataset(src, engine="netcdf4")
    lat_name = "latitude" if "latitude" in old.coords else "lat"
    flip = bool(old[lat_name].values[0] > old[lat_name].values[-1])
    ok = True
    say("\nRead-back check against your file (largest difference per variable; 0 = identical):")
    otime = pd.DatetimeIndex(old["valid_time"].values if "valid_time" in old.coords else old["time"].values).normalize()
    ntime = pd.DatetimeIndex(new["time"].values)
    same_days = len(otime) == len(ntime) and bool((np.sort(otime.values) == ntime.values).all())
    order = np.argsort(otime.values)
    for name in new.data_vars:
        a = old[found[name]].values[order]
        if flip:
            a = a[:, ::-1, :]
        b = new[name].values
        skip = np.zeros(len(b), dtype=bool)                                 # days that were filled here: not in your file, not compared
        for i, j in filled.get(name, []):
            skip[i:j + 1] = True
        a2, b2 = a[~skip], b[~skip]
        both = np.isfinite(a2) & np.isfinite(b2)
        same_gaps = bool((np.isfinite(a2) == np.isfinite(b2)).all())
        diff = float(np.abs(a2[both] - b2[both]).max()) if both.any() else float("nan")
        good = same_gaps and diff == 0.0 and a.shape == b.shape
        extra = ""
        for i, j in filled.get(name, []):                                   # a filled day must be finite and lie between its neighbours
            seg, lo, hi = b[i:j + 1], np.minimum(b[i - 1], b[j + 1]), np.maximum(b[i - 1], b[j + 1])
            tol = 1e-5 * max(1.0, float(np.abs(hi).max()))
            fine = bool(np.isfinite(seg).all() and (seg >= lo - tol).all() and (seg <= hi + tol).all())
            good &= fine
            extra += f"; {j - i + 1} filled days not compared (finite and between their neighbours: {fine})"
        ok &= good
        say(f"  {name}: {int(both.sum())} numbers compared, largest difference {diff:.3g}, empty cells in the same places: {same_gaps}"
            f"{extra}   -> {'identical' if good else 'DIFFERENT - paste this'}")
    lat_up = bool(np.all(np.diff(new["lat"].values) > 0))
    say(f"  days identical: {same_days}   latitude ascending: {lat_up}   dims: {dict(new.sizes)}")
    ok &= same_days and lat_up
    new.close()
    old.close()
    say("\nRESULT: " + ("READY - the FNO scripts can now read data/era5/era5_konkan_box.nc." if ok
                        else "NOT OK - paste this whole output here, do not run script 22 yet."))
    if ok:
        say("Next: .\\.venv\\Scripts\\python.exe scripts\\22_fno_E_era5.py")


if __name__ == "__main__":
    main()

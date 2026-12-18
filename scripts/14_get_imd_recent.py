"""Step 15: download the IMD daily rain files for 2024 and 2025 (about 25 MB each).

Your flood labels go to 2025, but your IMD rain files stop at 2023. This script asks the IMD server
(imdpune.gov.in, the official source, through the imdlib package) for the missing years.
Run it only when you agree to the download. Press Run in VS Code or:
    .\.venv\Scripts\python.exe scripts\14_get_imd_recent.py

  - Files go to data/rain/raw_imd/rain/<year>.grd  (script 11 looks there FIRST and uses them).
  - A year that is already there with the right size is skipped (safe to run again).
  - A file is saved only if its size is exactly right. Nothing else on your PC is changed.
  - If IMD has not published a year yet, the script says so and carries on. That is not an error.

After it, run  scripts\11_prepare_rain.py  again (about 1 minute) to put the new years into the rain box.
Options:  --years 2024 2025   (default)
"""
from __future__ import annotations

import argparse
import calendar
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "rain" / "raw_imd"
NLAT, NLON = 129, 135                                  # the IMD 0.25 degree grid


def expected_size(year: int) -> int:
    return (366 if calendar.isleap(year) else 365) * NLAT * NLON * 4


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="*", type=int, default=[2024, 2025])
    args = ap.parse_args()
    try:
        import imdlib as imd
    except ImportError:
        raise SystemExit("The imdlib package is not installed in this environment.")

    DEST.mkdir(parents=True, exist_ok=True)
    got, missing = [], []
    for year in args.years:
        target = DEST / "rain" / f"{year}.grd"
        if target.exists() and target.stat().st_size == expected_size(year):
            print(f"{year}: already there ({target.stat().st_size / 1e6:.1f} MB) - skipped")
            got.append(year)
            continue
        print(f"{year}: asking IMD (imdpune.gov.in) ...")
        try:
            imd.get_data("rain", year, year, "yearwise", file_dir=str(DEST))
        except Exception as err:
            print(f"{year}: no file saved - {' '.join(str(err).split())[:300]}")
        if target.exists() and target.stat().st_size == expected_size(year):
            print(f"{year}: saved {target} ({target.stat().st_size / 1e6:.1f} MB)")
            got.append(year)
        else:
            missing.append(year)
    print(f"\nHave IMD rain for: {got or 'none of the asked years'}")
    if missing:
        print(f"Not available yet: {missing}")
        print("If IMD has not published a year yet, tell me: there is also a provisional real-time IMD rain "
              "product, or we can train and test with the years we have (up to 2023).")
    else:
        print("Next: run scripts\\11_prepare_rain.py again so the new years go into data\\rain\\imd_konkan_box.nc")


if __name__ == "__main__":
    main()

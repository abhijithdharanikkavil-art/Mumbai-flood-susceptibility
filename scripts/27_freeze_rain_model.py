r"""Step 27: FREEZE the final rain model  (FNO + ERA5 wind and humidity at 850 hPa, run 'era7_windq_2001').

"Freeze" means: from now on this is THE rain model. XGBoost will take its rain numbers only from these files, and the files must not change.
This script does not train anything, deletes nothing and changes none of the files below. It only WRITES one small record,
    outputs/models/FROZEN_rain_model.json
that lists every file of the frozen model with a fingerprint (SHA-256), the test scores, and the settings used to make the rain.

Run with no options (VS Code Run button works too):
    - first time : writes the record
    - later      : the record exists, so it only CHECKS that every file still matches the record (nothing is written)
Options:  --check    only check (never write)
          --force    write a new record even if one exists (the old record is kept as FROZEN_rain_model_<time>.json.bak)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TAG = "era7_windq_2001"
RECORD = ROOT / "outputs" / "models" / "FROZEN_rain_model.json"

FILES = {                                           # role -> path relative to the project folder
    "model weights (3 FNOs averaged)": f"outputs/models/fno_rain_best_{TAG}.pt",
    "predictions, every Jun-Sep day 2001-2025": f"data/rain/fno_rain_predictions_{TAG}.nc",
    "quantile-mapping curve (made on 2019-2020)": f"outputs/models/fno_rain_qm_{TAG}.npz",
    "test scores": f"outputs/tables/fno_rain_test_metrics_{TAG}.csv",
    "training history": f"outputs/tables/fno_rain_training_history_{TAG}.csv",
    "ERA5 input (joined by script 24)": "data/era5/era5_konkan_box.nc",
    "IMD rain input": "data/rain/imd_konkan_box.nc",
}
COMPARISON = ROOT / "outputs" / "tables" / "fno_E_era5_comparison.csv"


def fingerprint(path: Path) -> str:
    """SHA-256 of the file. For .npz the numbers inside are hashed (a re-saved .npz has the same numbers but a different time stamp)."""
    h = hashlib.sha256()
    if path.suffix == ".npz":
        z = np.load(path)
        for k in sorted(z.files):
            h.update(k.encode())
            h.update(np.ascontiguousarray(z[k]).tobytes())
    else:
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
    return h.hexdigest()


def scores() -> dict:
    if not COMPARISON.exists():
        return {}
    df = pd.read_csv(COMPARISON)
    row = df[df["tag"] == TAG]
    if row.empty:
        return {}
    r = row.iloc[0]
    keep = ["raw_mum_RMSE", "raw_all_RMSE", "raw_mum_corr", "raw_mum_POD", "raw_mum_CSI", "map_mum_RMSE", "map_all_RMSE", "map_mum_POD",
            "map_mum_CSI", "pers_mum_RMSE", "pers_all_RMSE", "pers_mum_CSI", "raw_verdict", "map_verdict"]
    out = {}
    for k in keep:
        if k in r.index:
            v = r[k]
            out[k] = v if isinstance(v, str) else round(float(v), 4)
    return out


def check(rec: dict) -> bool:
    ok = True
    print(f"Checking the frozen rain model '{rec['tag']}' (frozen {rec['frozen_on']}):\n")
    for role, info in rec["files"].items():
        p = ROOT / info["path"]
        if not p.exists():
            print(f"  MISSING   {info['path']}   ({role})")
            ok = False
            continue
        if fingerprint(p) == info["sha256"]:
            print(f"  same      {info['path']}")
        else:
            print(f"  CHANGED   {info['path']}   ({role})")
            ok = False
    print("\nRESULT: " + ("FROZEN MODEL UNCHANGED - safe to use." if ok else
                           "something differs from the record. If you did not change it on purpose, do not use these files for XGBoost yet; tell me."))
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if RECORD.exists() and not args.force:
        rec = json.loads(RECORD.read_text(encoding="utf-8"))
        check(rec)
        return
    if args.check:
        raise SystemExit("There is no freeze record yet (outputs/models/FROZEN_rain_model.json). Run without --check to make it.")

    files, missing = {}, []
    for role, rel in FILES.items():
        p = ROOT / rel
        if not p.exists():
            missing.append(rel)
            continue
        files[role] = {"path": rel, "bytes": p.stat().st_size, "sha256": fingerprint(p),
                       "file_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(p.stat().st_mtime))}
    if missing:
        raise SystemExit("These files are missing, so nothing was frozen:\n  " + "\n  ".join(missing))

    rec = {
        "what": "Final rain model: FNO (width 32, 3 Fourier layers, 8 x 8 modes, 3 models averaged, learns the change from yesterday, "
                "weighted loss) + ERA5 wind u, v and humidity q at 850 hPa (daily means of days t-3, t-2, t-1) as extra inputs",
        "tag": TAG,
        "frozen_on": time.strftime("%Y-%m-%d %H:%M:%S"),
        "training_years": "2001-2018", "validation_years": "2019-2020 (also used to fit the quantile-mapping curve)",
        "test_years": "2021-2025 (610 days, never used for training)",
        "rain_box": "IMD 0.25 degree, Mumbai-Konkan 16 x 16 box, Jun-Sep days; Mumbai = the 4 cells (19.0/19.25 N, 72.75/73.0 E)",
        "how_xgboost_must_take_the_rain": "variable fno_mm of the predictions file = RAW model output (mm per day). The MAPPED form = apply the curve in the .npz "
                                           "(np.interp(raw, pred_quantiles, obs_quantiles)). Raw or mapped is decided later, before XGBoost; "
                                           "predictions of the training years 2001-2018 are in-sample (too good), only 2021-2025 are honest.",
        "known_gap_filled": "ERA5 v850 on 2008-07-12..16 (5 days) was filled by a straight line in time (script 24); this is flagged in the file attribute gap_filled",
        "test_scores": scores(),
        "files": files,
        "rule": "Do not retrain, overwrite or delete these files. A new idea gets a NEW tag; this model stays as it is. Check any time with "
                "scripts/27_freeze_rain_model.py (no options).",
    }
    if RECORD.exists():                                          # --force: keep the old record
        bak = RECORD.with_name(f"FROZEN_rain_model_{time.strftime('%Y%m%d_%H%M%S')}.json.bak")
        RECORD.replace(bak)
        print(f"Old record kept as {bak.name}")
    tmp = RECORD.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(RECORD)

    print(f"{rec['what']}\n")
    print(f"  {'file':<58}{'size':>10}   fingerprint (first 12)")
    for role, info in files.items():
        print(f"  {info['path']:<58}{info['bytes']/1024:>7.0f} KB   {info['sha256'][:12]}")
    if rec["test_scores"]:
        s = rec["test_scores"]
        print("\n  Test years 2021-2025 (raw / mapped):")
        print(f"    Mumbai RMSE   {s.get('raw_mum_RMSE')} / {s.get('map_mum_RMSE')} mm      all-land RMSE {s.get('raw_all_RMSE')} / {s.get('map_all_RMSE')} mm")
        print(f"    Mumbai heavy-rain CSI {s.get('raw_mum_CSI')} / {s.get('map_mum_CSI')}      persistence RMSE {s.get('pers_mum_RMSE')} / {s.get('pers_all_RMSE')} mm")
    print(f"\nSaved: {RECORD.relative_to(ROOT).as_posix()}")
    print("Check it again any time: run this script again (it then only checks).\nRESULT: FROZEN")


if __name__ == "__main__":
    main()

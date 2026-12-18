"""Step 38: make the QGIS severity map WITHOUT opening QGIS (a small launcher).
Run: .\.venv\Scripts\python.exe scripts\38_run_severity_map_qgis.py        (the VS Code Run button also works)
Option: --dpi 200   quicker, smaller picture (default 300)

qgis\make_severity_map_qgis.py needs the Python that lives inside QGIS 2.18 (it uses PyQt4), so the normal
Python of this project cannot run it directly. This launcher starts QGIS 2.18's own Python in the background,
runs that script and prints what it says. Nothing existing is overwritten (new files get a time stamp).
If QGIS 2.18 is installed somewhere else, set the folder first:  $env:QGIS218 = "D:\\QGIS 2.18"
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QGIS = Path(os.environ.get("QGIS218", r"C:\Program Files\QGIS 2.18"))
LAUNCH = QGIS / "bin" / "python-qgis-ltr.bat"
SCRIPT = ROOT / "qgis" / "make_severity_map_qgis.py"
PREFIX = (QGIS / "apps" / "qgis-ltr").as_posix()

ap = argparse.ArgumentParser()
ap.add_argument("--dpi", type=int, default=300)
DPI = ap.parse_args().dpi

for need in (LAUNCH, SCRIPT, ROOT / "data/processed/wards_relative_exposure.gpkg",
             ROOT / "data/processed/buildings_most_exposed_points.gpkg"):
    if not need.exists():
        sys.exit(f"STOP: {need} is missing" + ("  (run step 36 first)" if "exposure" in need.name or "exposed" in need.name else ""))

# a tiny Python 2 helper that starts QGIS without a window, then runs the real script
HELPER = f'''from __future__ import print_function
import os
from qgis.core import QgsApplication
app = QgsApplication([], True)
QgsApplication.setPrefixPath("{PREFIX}", True)
QgsApplication.initQgis()
execfile(os.environ["MUMBAI_QGIS_SCRIPT"])
QgsApplication.exitQgis()
'''
tmp = Path(tempfile.mkdtemp(prefix="qgis_run_"))                 # temp folder has no spaces in its path
helper = tmp / "run_qgis_script.py"
helper.write_text(HELPER)

env = dict(os.environ, MUMBAI_PROJECT_ROOT=str(ROOT), MUMBAI_MAP_DPI=str(DPI), MUMBAI_QGIS_SCRIPT=str(SCRIPT))
print(f"Starting QGIS 2.18 in the background (dpi {DPI}) ... a few minutes at most")
proc = subprocess.Popen([str(LAUNCH), str(helper)], env=env, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
lines = []
for line in proc.stdout:
    line = line.rstrip()
    if not line or "user_version" in line or "partially supported" in line or line.startswith("Warning 1"):
        continue                                                  # harmless old-QGIS notices about GeoPackage files
    lines.append(line)
    print(line, flush=True)
code = proc.wait()
try:
    helper.unlink()
    tmp.rmdir()
except OSError:
    pass

if code == 0 and any(l.startswith("DONE.") for l in lines):
    saved = [l for l in lines if l.startswith("4) map saved:")]
    print("\nRESULT: SEVERITY MAP READY" + (f"  ->  {saved[0].split(':', 1)[1].strip()}" if saved else ""))
else:
    print(f"\nRESULT: QGIS STOPPED (exit code {code}). Paste the lines above to me.")

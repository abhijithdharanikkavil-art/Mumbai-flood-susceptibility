"""Step 36: RELATIVE flood exposure of buildings, per ward (replaces the first version, step 35).
Run: .\.venv\Scripts\python.exe scripts\36_buildings_relative_exposure.py        (about 1 minute)
Option: --top 10   = share (%) of all buildings called "most exposed" (default 10)

Why relative: radar flood labels almost never flag built-up cells, so almost no building reaches the
absolute classes High / Very high. So here we only use the ORDER of the susceptibility probability:
  1. every building gets the probability of the 30 m cell under its centre (step 33 map)
  2. the top 10 % of buildings (highest probability) = "most exposed"
  3. ward severity = share of the ward's buildings that are most exposed:
        Low < 5 %   |   Moderate 5-10 %   |   High 10-20 %   |   Very high >= 20 %   (10 % = the city average)
Call it "relative terrain exposure", NOT "flooded buildings". Nothing existing is overwritten.
"""
import argparse
import time
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.patches import Patch

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
for sub in ("maps", "figures", "tables"):
    (ROOT / "outputs" / sub).mkdir(parents=True, exist_ok=True)
stamp = lambda p: p if not p.exists() else p.with_name(f"{p.stem}_{time.strftime('%H%M%S')}{p.suffix}")

NAMES = ["Very low", "Low", "Moderate", "High", "Very high"]        # absolute classes of step 33
COLS = [n.lower().replace(" ", "_") for n in NAMES]
CUTS = [0.001, 0.005, 0.02, 0.10]
CLS_COLORS = ["#ffffb2", "#fecc5c", "#fd8d3c", "#f03b20", "#bd0026"]
SEV = ["Low", "Moderate", "High", "Very high"]
SEV_COLORS = ["#fed976", "#fd8d3c", "#e31a1c", "#800026"]

ap = argparse.ArgumentParser()
ap.add_argument("--top", type=float, default=10.0, help="percent of buildings called most exposed")
TOP = ap.parse_args().top
SEV_TXT = [f"< {TOP / 2:g} %", f"{TOP / 2:g} - {TOP:g} %", f"{TOP:g} - {2 * TOP:g} %", f">= {2 * TOP:g} %"]

# 1. the 24 wards
adm = gpd.read_file(ROOT / "data/raw/osm/mumbai_admin_boundaries.gpkg").to_crs(32643)
wards = adm[(adm["admin_level"] == "10") & adm["name"].str.endswith(" Ward")].copy()
wards["ward"] = wards["name"].str.replace(" Ward", "", regex=False)
wards = wards[["ward", "geometry"]].reset_index(drop=True)

# 2. probability of the 30 m cell under the centre of every building
b = gpd.read_file(ROOT / "data/processed/buildings_mumbai.gpkg").to_crs(32643)
pts = gpd.GeoDataFrame(geometry=b.geometry.centroid, crs=32643)


def layer(name):
    with rasterio.open(ROOT / f"data/processed/{name}.tif") as s:
        return s.read(1).astype("float32"), s.transform


prob_map, tf = layer("flood_susceptibility_terrain_30m")
H, W = prob_map.shape
col = np.floor((pts.geometry.x.to_numpy() - tf.c) / tf.a).astype(int)
row = np.floor((pts.geometry.y.to_numpy() - tf.f) / tf.e).astype(int)
inside = (row >= 0) & (row < H) & (col >= 0) & (col < W)
at = lambda a: np.where(inside, a[np.clip(row, 0, H - 1), np.clip(col, 0, W - 1)], np.nan)
p = at(prob_map)
p[p < 0] = np.nan                                                      # -9999 = cell not modelled
ok = ~np.isnan(p)
thr = np.nanpercentile(p, 100 - TOP)
pts["p_pct"] = 100 * p
pts["exposed"] = p >= thr
ex = pts["exposed"].to_numpy()
pts["cls"] = np.where(ok, np.digitize(p, CUTS) + 1, 0)                 # absolute class 1-5, 0 = not modelled
print(f"{len(pts):,} buildings; {int((~ok).sum()):,} sit in cells that are not modelled (left out of the ranking)")
print(f"MOST EXPOSED = top {TOP:g} % = probability >= {100 * thr:.4f} % -> {int(ex.sum()):,} buildings "
      f"(these probabilities are tiny; only their ORDER is used)")
elev, coast = at(layer("elevation_30m")[0]), at(layer("dist_coast_m_30m")[0])
elev[elev < -9000] = np.nan
print(f"   most exposed: median elevation {np.nanmedian(elev[ex]):.1f} m, median distance to coast {np.nanmedian(coast[ex]) / 1000:.1f} km"
      f"\n   all others  : median elevation {np.nanmedian(elev[~ex]):.1f} m, median distance to coast {np.nanmedian(coast[~ex]) / 1000:.1f} km")

# 3. ward of every building and the table
j = gpd.sjoin(pts, wards, how="left", predicate="within")
j = j[~j.index.duplicated(keep="first")]
j["ward"] = j["ward"].fillna("(outside wards)")
tab = pd.crosstab(j["ward"], j["cls"]).reindex(columns=range(6), fill_value=0)
tab.columns = ["not_modelled"] + COLS
tab["buildings"] = tab.sum(axis=1)
tab["exposed"] = j.groupby("ward")["exposed"].sum().astype(int)
tab["pct_exposed"] = (100 * tab["exposed"] / (tab["buildings"] - tab["not_modelled"]).clip(lower=1)).round(1)
tab["share_of_all_exposed_pct"] = (100 * tab["exposed"] / tab["exposed"].sum()).round(1)
main = tab.drop("(outside wards)", errors="ignore").copy()
main["severity"] = pd.cut(main["pct_exposed"], [-1, TOP / 2, TOP, 2 * TOP, 101], labels=SEV, right=False).astype(str)
ints = ["not_modelled"] + COLS + ["buildings", "exposed"]
tot = {k: (int(v) if k in ints else v) for k, v in tab.sum().to_dict().items()}
tot.update(pct_exposed=round(100 * tot["exposed"] / (tot["buildings"] - tot["not_modelled"]), 1), severity="-")
out = pd.concat([main.sort_values("pct_exposed", ascending=False), pd.DataFrame([tot], index=["ALL MUMBAI"])])
out[ints] = out[ints].astype(int)
out.to_csv(stamp(ROOT / "outputs/tables/buildings_by_ward_relative_exposure.csv"), index_label="ward")
print(f"\nWARDS sorted by the share of their buildings that are most exposed (top {TOP:g} %)")
print(out[["buildings", "exposed", "pct_exposed", "share_of_all_exposed_pct", "severity"]].to_string())
print("\nWard severity count:", main["severity"].value_counts().reindex(SEV).fillna(0).astype(int).to_dict())

wm = wards.merge(main.reset_index(), on="ward")
wm.to_file(stamp(ROOT / "data/processed/wards_relative_exposure.gpkg"), layer="wards", driver="GPKG")           # for QGIS
j[j["exposed"]][["ward", "p_pct", "geometry"]].to_file(stamp(ROOT / "data/processed/buildings_most_exposed_points.gpkg"),
                                                        layer="points", driver="GPKG")                          # for QGIS

# 4. picture 1: bars
sev_col = dict(zip(SEV, SEV_COLORS))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14.5, 9), gridspec_kw={"width_ratios": [1, 1.7]})
labels, cols_ = ["Not modelled"] + NAMES, ["not_modelled"] + COLS
vals = [tot[c] for c in cols_]
a1.barh(labels, vals, color=["#d9d9d9"] + CLS_COLORS, edgecolor="#555555")
for i, v in enumerate(vals):
    a1.text(v, i, f"  {v:,} ({100 * v / tot['buildings']:.1f} %)", va="center", fontsize=9)
a1.set_xlim(0, max(vals) * 1.45)
a1.set_title("Why we use a relative ranking:\nbuildings by absolute class (step 33)", fontsize=11)
m = main.sort_values("pct_exposed")
a2.barh(m.index, m["exposed"], color=[sev_col[s] for s in m["severity"]], edgecolor="#555555")
for i, (n, q) in enumerate(zip(m["exposed"], m["pct_exposed"])):
    a2.text(n, i, f"  {n:,}  ({q:.1f} % of its buildings)", va="center", fontsize=8)
a2.set_xlim(0, m["exposed"].max() * 1.4)
a2.set_title(f"Most exposed buildings (top {TOP:g} % of Mumbai) in each ward", fontsize=11)
a2.legend(handles=[Patch(color=sev_col[s], label=f"{s}  ({t})") for s, t in zip(SEV, SEV_TXT)][::-1],
          title="Ward severity: share of its\nbuildings that are most exposed", loc="lower right", fontsize=8,
          title_fontsize=8, frameon=False)
for a in (a1, a2):
    a.spines[["top", "right"]].set_visible(False)
fig.suptitle("Relative flood exposure of buildings in Greater Mumbai (terrain-only susceptibility)", fontsize=14)
fig.text(0.5, 0.01, f"Each building gets the susceptibility of the 30 m cell under its centre. 'Most exposed' = the top {TOP:g} % of all buildings "
         "by that value. This is RELATIVE terrain exposure, not a count of flooded buildings:\nradar flood labels (2017-2025) rarely flag "
         "built-up cells, so the absolute classes (left) hold almost no buildings.", ha="center", fontsize=8, color="#444444")
fig.tight_layout(rect=(0, 0.05, 1, 0.96))
f1 = stamp(ROOT / "outputs/figures/buildings_exposed_by_ward_relative.png")
fig.savefig(f1, dpi=150)

# 5. picture 2: ward severity map
fig, ax = plt.subplots(figsize=(8, 10.5))
wm.plot(ax=ax, color=wm["severity"].map(sev_col), edgecolor="white", lw=1)
for _, r in wm.iterrows():
    q = r.geometry.representative_point()
    ax.text(q.x, q.y, f"{r['ward']}\n{r['pct_exposed']:.0f} %", ha="center", va="center", fontsize=7)
ax.legend(handles=[Patch(color=sev_col[s], label=f"{s}  ({t})") for s, t in zip(SEV, SEV_TXT)][::-1], loc="lower right",
          fontsize=8, title=f"Share of the ward's buildings that are\nmost exposed (top {TOP:g} % of Mumbai)", title_fontsize=8, frameon=False)
ax.axis("off")
ax.set_title("Relative flood exposure by ward - Greater Mumbai", fontsize=13)
fig.text(0.5, 0.02, f"Label = ward and % of its buildings in the top {TOP:g} % (city average = {TOP:g} %). Relative terrain exposure, not flooded buildings.",
         ha="center", fontsize=8, color="#444444")
f2 = stamp(ROOT / "outputs/maps/ward_relative_exposure_map.png")
fig.savefig(f2, dpi=170, bbox_inches="tight")
print(f"\nSaved: {f1.relative_to(ROOT)}\nSaved: {f2.relative_to(ROOT)}\nRESULT: RELATIVE EXPOSURE READY")

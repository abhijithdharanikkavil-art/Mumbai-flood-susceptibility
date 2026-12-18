"""Step 35: how many buildings are at flood risk, in each of the 24 wards.
Run: .\.venv\Scripts\python.exe scripts\35_buildings_at_risk_by_ward.py        (about 2 minutes)
Option: --at-risk 3 4 5   = which classes count as "at risk" (1 Very low ... 5 Very high). Default: 4 5 (High + Very high).
  1. wards    = the 24 BMC wards from step 34 (admin_level 10, name ends with "Ward")
  2. class    = susceptibility class (step 33) of the 30 m cell under the CENTRE of each building
  3. table    = buildings per ward and class, buildings at risk, severity of each ward
  4. pictures = bar charts + a ward severity map
Severity is RELATIVE: the 24 wards are split into four groups by the share of their buildings at risk.
Nothing existing is overwritten (a name that exists gets a time stamp).
"""
import argparse
import time
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
for sub in ("maps", "figures", "tables"):
    (ROOT / "outputs" / sub).mkdir(parents=True, exist_ok=True)
stamp = lambda p: p if not p.exists() else p.with_name(f"{p.stem}_{time.strftime('%H%M%S')}{p.suffix}")

NAMES = ["Very low", "Low", "Moderate", "High", "Very high"]              # classes 1..5 (0 = not modelled)
COLS = [n.lower().replace(" ", "_") for n in NAMES]
CLS_COLORS = ["#ffffb2", "#fecc5c", "#fd8d3c", "#f03b20", "#bd0026"]
SEV = ["Low", "Moderate", "High", "Very high"]
SEV_COLORS = ["#fed976", "#fd8d3c", "#e31a1c", "#800026"]

ap = argparse.ArgumentParser()
ap.add_argument("--at-risk", nargs="*", type=int, default=[4, 5])
risk_cols = [COLS[c - 1] for c in ap.parse_args().at_risk]
risk_txt = " + ".join(n for n, c in zip(NAMES, COLS) if c in risk_cols)

# 1. the 24 wards
adm = gpd.read_file(ROOT / "data/raw/osm/mumbai_admin_boundaries.gpkg").to_crs(32643)
wards = adm[(adm["admin_level"] == "10") & adm["name"].str.endswith(" Ward")].copy()
wards["ward"] = wards["name"].str.replace(" Ward", "", regex=False)
wards = wards[["ward", "geometry"]].reset_index(drop=True)
print(f"{len(wards)} wards, together {wards.area.sum() / 1e6:.0f} km2: " + ", ".join(sorted(wards["ward"])))

# 2. susceptibility class under the centre of every building
b = gpd.read_file(ROOT / "data/processed/buildings_mumbai.gpkg").to_crs(32643)
pts = gpd.GeoDataFrame(geometry=b.geometry.centroid, crs=32643)
with rasterio.open(ROOT / "data/processed/flood_susceptibility_class_30m.tif") as s:
    cls_map, tf = s.read(1), s.transform
col = np.floor((pts.geometry.x.to_numpy() - tf.c) / tf.a).astype(int)
row = np.floor((pts.geometry.y.to_numpy() - tf.f) / tf.e).astype(int)
inside = (row >= 0) & (row < cls_map.shape[0]) & (col >= 0) & (col < cls_map.shape[1])
pts["cls"] = 0
pts.loc[inside, "cls"] = cls_map[row[inside], col[inside]]
print(f"{len(pts):,} buildings; {int((~inside).sum()):,} outside the 30 m grid; "
      f"{int((pts['cls'] == 0).sum()):,} in cells that are not modelled (water / wetland / mangrove)")

# 3. ward of every building
j = gpd.sjoin(pts, wards, how="left", predicate="within")
j = j[~j.index.duplicated(keep="first")]                                  # in two overlapping wards -> count once
j["ward"] = j["ward"].fillna("(outside wards)")
print(f"{int((j['ward'] == '(outside wards)').sum()):,} buildings are in no ward polygon")

# 4. table: buildings per ward and class, at risk, severity
tab = pd.crosstab(j["ward"], j["cls"]).reindex(columns=range(6), fill_value=0)
tab.columns = ["not_modelled"] + COLS
tab["buildings"] = tab.sum(axis=1)
tab["at_risk"] = tab[risk_cols].sum(axis=1)
tab["pct_at_risk"] = (100 * tab["at_risk"] / tab["buildings"]).round(2)
main = tab.drop("(outside wards)", errors="ignore").copy()
main["severity"] = pd.qcut(main["pct_at_risk"].rank(method="first"), 4, labels=SEV).astype(str)
tot = tab.drop(columns="pct_at_risk").sum().to_dict()
tot.update(pct_at_risk=round(100 * tot["at_risk"] / tot["buildings"], 2), severity="-")
out = pd.concat([main.sort_values("pct_at_risk", ascending=False), pd.DataFrame([tot], index=["ALL MUMBAI"])])
out.to_csv(stamp(ROOT / "outputs/tables/buildings_by_ward_susceptibility.csv"), index_label="ward")
print(f"\nBUILDINGS AT RISK = in class {risk_txt}  (wards sorted by share of buildings at risk)")
print(out[["buildings", "high", "very_high", "at_risk", "pct_at_risk", "severity"]].to_string())
print("\nBUILDINGS BY CLASS, all Mumbai")
for n, c in [("Not modelled", "not_modelled")] + list(zip(NAMES, COLS)):
    print(f"   {n:13s} {tot[c]:>8,}  ({100 * tot[c] / tot['buildings']:.1f} %)")

wm = wards.merge(main.reset_index(), on="ward")
wm.to_file(stamp(ROOT / "data/processed/wards_susceptibility.gpkg"), layer="wards", driver="GPKG")   # for QGIS

# 5. picture 1: bars
sev_col = dict(zip(SEV, SEV_COLORS))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14.5, 9), gridspec_kw={"width_ratios": [1, 1.7]})
labels, cols_ = ["Not modelled"] + NAMES, ["not_modelled"] + COLS
vals = [tot[c] for c in cols_]
a1.barh(labels, vals, color=["#d9d9d9"] + CLS_COLORS, edgecolor="#555555")
for i, v in enumerate(vals):
    a1.text(v, i, f"  {v:,} ({100 * v / tot['buildings']:.1f} %)", va="center", fontsize=9)
a1.set_xlim(0, max(vals) * 1.4)
a1.set_title("Buildings in each susceptibility class (all Mumbai)", fontsize=11)
m = main.sort_values("pct_at_risk")
a2.barh(m.index, m["at_risk"], color=[sev_col[s] for s in m["severity"]], edgecolor="#555555")
for i, (n, p) in enumerate(zip(m["at_risk"], m["pct_at_risk"])):
    a2.text(n, i, f"  {n:,}  ({p:.1f} % of its buildings)", va="center", fontsize=8)
a2.set_xlim(0, m["at_risk"].max() * 1.4)
a2.set_title(f"Buildings at risk ({risk_txt}) in each ward", fontsize=11)
a2.legend(handles=[Patch(color=sev_col[s], label=s) for s in SEV[::-1]], title="Ward severity\n(share of buildings at risk)",
          loc="lower right", fontsize=8, title_fontsize=8, frameon=False)
for a in (a1, a2):
    a.spines[["top", "right"]].set_visible(False)
fig.suptitle("Buildings at flood risk in Greater Mumbai (terrain-only susceptibility map)", fontsize=14)
fig.text(0.5, 0.01, "Each building is placed in the class of the 30 m cell under its centre. Susceptibility = where flooding is more likely, "
         "from radar flood labels 2017-2025 (a proxy).\nSeverity is relative: the 24 wards are split into four equal groups by the share of "
         "their buildings at risk.", ha="center", fontsize=8, color="#444444")
fig.tight_layout(rect=(0, 0.05, 1, 0.96))
f1 = stamp(ROOT / "outputs/figures/buildings_at_risk_by_ward.png")
fig.savefig(f1, dpi=150)

# 6. picture 2: ward severity map
fig, ax = plt.subplots(figsize=(8, 10.5))
wm.plot(ax=ax, color=wm["severity"].map(sev_col), edgecolor="white", lw=1)
for _, r in wm.iterrows():
    p = r.geometry.representative_point()
    ax.text(p.x, p.y, f"{r['ward']}\n{r['pct_at_risk']:.1f} %", ha="center", va="center", fontsize=7)
rng = main.groupby("severity")["pct_at_risk"].agg(["min", "max"])
ax.legend(handles=[Patch(color=sev_col[s], label=f"{s}  ({rng.loc[s, 'min']:.1f} - {rng.loc[s, 'max']:.1f} % at risk)")
                   for s in SEV[::-1] if s in rng.index],
          loc="lower right", fontsize=8, title=f"Ward severity: share of buildings in\nclass {risk_txt}", title_fontsize=8, frameon=False)
ax.axis("off")
ax.set_title("Flood severity by ward - Greater Mumbai", fontsize=13)
fig.text(0.5, 0.02, "Label = ward and % of its buildings at risk. Severity is relative (four equal groups of wards).",
         ha="center", fontsize=8, color="#444444")
f2 = stamp(ROOT / "outputs/maps/ward_severity_map.png")
fig.savefig(f2, dpi=170, bbox_inches="tight")
print(f"\nSaved: {f1.relative_to(ROOT)}\nSaved: {f2.relative_to(ROOT)}\nRESULT: WARD TABLE READY")

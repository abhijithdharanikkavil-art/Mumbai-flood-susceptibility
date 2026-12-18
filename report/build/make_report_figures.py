"""Clean figures for the Mumbai report (drawn from the project's own tables and rasters).  Output: fig/*.png"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(r"F:\CAT_MODELING\Mumbai_recreated flood susceptibility map")
OUT = Path(__file__).resolve().parent / "fig"
OUT.mkdir(exist_ok=True)
T = ROOT / "outputs" / "tables"
P = ROOT / "data" / "processed"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 8.5, "axes.titleweight": "bold", "figure.dpi": 100})
BLUE, ORANGE, GREEN, GREY, RED, TEAL = "#1f5f8b", "#e07b39", "#2e8b57", "#8c8c8c", "#b2182b", "#1b9aaa"
SEV = {"Low": "#fcae91", "Moderate": "#fb6a4a", "High": "#de2d26", "Very high": "#a50f15"}


def save(fig, name, dpi=220):
    fig.savefig(OUT / name, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


# ------------------------------------------------------------------ 1 methodology flow chart
def box(ax, x, y, w, h, text, fc, ec="#333333", fs=6.3, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal",
            linespacing=1.25)


def arrow(ax, p, q, color="#333333", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.9, color=color,
                                 connectionstyle=f"arc3,rad={rad}"))


def fig_flow():
    fig, ax = plt.subplots(figsize=(7.4, 5.1))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 70)
    ax.axis("off")
    cols = {"A": 1, "B": 26, "C": 51, "D": 70}
    c_in, c_proc, c_tab, c_model, c_out = "#dbe9f6", "#e8f3e0", "#fff2cc", "#fde0d0", "#e6dff0"
    w, h = 22, 14
    # inputs (column A) and processing (column B)
    box(ax, 1, 52, w, h, "Terrain, land use,\nroads, rivers, buildings\n(GLO-30, WorldCover,\nOSM, Overture)", c_in)
    box(ax, 1, 30, w, h, "Sentinel-1 radar\n(Google Earth Engine)\nVV, June-September\n2017-2025", c_in)
    box(ax, 1, 8, w, h, "Rain data:\nIMD 0.25 deg 1981-2025\n+ ERA5 850 hPa wind\nand humidity", c_in)
    box(ax, 26, 52, 22, h, "9 GIS layers on the\n30 m grid (720 x 1392\ncells): elevation, slope,\nTWI, 3 distances, land\ncover, building share", c_proc)
    box(ax, 26, 30, 22, h, "One flood map per year\n(darkest value minus dry\nseason), cleaned:\nwater, wetland and\nmangrove removed", c_proc)
    box(ax, 26, 8, 22, h, "FNO rain model\n(frozen): daily rain,\n16 x 16 box; 4 IMD cells\nover Mumbai", c_proc)
    for y in (59, 37, 15):
        arrow(ax, (23.5, y), (25.5, y))
    # feature table
    box(ax, 51, 26, 16, 26, "Feature table\n\n430,646 cells\nx 9 years\n= 3,875,814 rows\n\n9 terrain columns\n4 yearly rain\ncolumns\n+ flood label", c_tab, bold=False)
    arrow(ax, (48.5, 59), (50.5, 46), rad=-0.1)
    arrow(ax, (48.5, 37), (50.5, 37))
    box(ax, 51, 5, 16, 11, "Yearly rain\nsummaries:\ntotal, wettest day,\n3 days, days >= 64.5", c_proc, fs=5.8)
    arrow(ax, (48.5, 15), (50.5, 11))
    arrow(ax, (59, 16.5), (59, 25.5))
    # model + outputs
    box(ax, 70, 46, 29, 14, "XGBoost, tested on\nunseen years and unseen\n2 km squares; SHAP;\nfinal terrain-only model", c_model)
    box(ax, 70, 27, 29, 14, "Flood susceptibility map:\nprobability per 30 m cell,\n5 classes (Very low ...\nVery high)", c_out)
    box(ax, 70, 8, 29, 14, "395,492 buildings: take the\nprobability at the centre,\ntop 10 % = most exposed;\nward severity (24 wards)", c_out)
    arrow(ax, (67.5, 40), (69.5, 51), rad=-0.1)
    arrow(ax, (84.5, 45.5), (84.5, 41.5))
    arrow(ax, (84.5, 26.5), (84.5, 22.5))
    ax.text(50, 67.5, "Step 1-3: build the data", ha="center", fontsize=7, fontweight="bold", color=BLUE)
    ax.text(84.5, 63.2, "Step 3-5: model, map and risk", ha="center", fontsize=7, fontweight="bold", color=BLUE)
    ax.text(14, 67.5, "Inputs", ha="center", fontsize=7, fontweight="bold", color=BLUE)
    ax.text(37, 67.5, "", ha="center")
    save(fig, "fig_flow.png")


# ------------------------------------------------------------------ 2 FNO architecture
def fig_fno():
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")
    cc = ["#dbe9f6", "#dbe9f6", "#e8f3e0", "#fde0d0", "#e8f3e0", "#fff2cc", "#e6dff0"]
    txt = ["Input\n13 channels\n16 x 16\n(rain, land\nmask, ERA5)", "+ 2 position\nchannels\n(x, y)\n= 15", "Lifting\n15 -> 64 -> 32\n(1 x 1)",
           "3 Fourier\nlayers\n(width 32,\n8 x 8 modes)", "Projection\n32 -> 64 -> 1", "+ yesterday's\nrain (as a\nlog z-score)", "Output\nrain on day t\n(mm)"]
    xs = [1, 15, 29, 43, 59, 73, 88]
    ws = [11, 11, 12, 13, 12, 12, 11]
    for x, wd, t, c in zip(xs, ws, txt, cc):
        box(ax, x, 36, wd, 14, t, c, fs=6)
    for a, b in zip(range(6), range(1, 7)):
        arrow(ax, (xs[a] + ws[a] + 0.4, 43), (xs[b] - 0.4, 43))
    ax.text(1, 53.5, "Whole model (about 254,000 weights; 3 models with different seeds are averaged)", fontsize=7, fontweight="bold", color=BLUE)
    ax.text(1, 31, "Inside one Fourier layer", fontsize=7, fontweight="bold", color=BLUE)
    sub = ["Fast Fourier\ntransform (FFT)", "Keep only the 8 x 8\nlowest waves", "Multiply by learned\ncomplex weights", "Inverse FFT"]
    sx = [1, 21, 43, 66]
    sw = [16, 18, 19, 13]
    for x, wd, t in zip(sx, sw, sub):
        box(ax, x, 14, wd, 11, t, "#e8f3e0", fs=6)
    for a in range(3):
        arrow(ax, (sx[a] + sw[a] + 0.4, 19.5), (sx[a + 1] - 0.4, 19.5))
    box(ax, 1, 1, 60, 8, "In parallel: a 1 x 1 convolution of the same input (the local path, keeps small details)", "#e8f3e0", fs=6)
    box(ax, 83, 11.5, 15, 16, "Add both paths,\nthen GELU", "#fff2cc", fs=6)
    arrow(ax, (79.4, 19.5), (82.6, 19.5))
    arrow(ax, (61.6, 5), (90, 10.8), rad=0.15)
    save(fig, "fig_fno.png")


# ------------------------------------------------------------------ 3 layers on the grid
def fig_layers():
    def rd(name):
        with rasterio.open(P / f"{name}.tif") as s:
            a = s.read(1).astype("float32")
            nd = s.nodata
        if nd is not None:
            a[a == nd] = np.nan
        return a
    mask = rd("land_mask_30m") == 1
    rows, cols = np.where(mask)
    sl = (slice(max(0, rows.min() - 5), rows.max() + 5), slice(max(0, cols.min() - 5), cols.max() + 5))
    lc = rd("landcover_30m")
    spec = [("Elevation (m)", rd("elevation_30m"), "terrain", (0, 120), "m"), ("Slope (degrees)", rd("slope_deg_30m"), "YlOrBr", (0, 20), "deg"),
            ("Topographic wetness index", rd("twi_30m"), "viridis", (4, 14), ""), ("Distance to the coast (km)", rd("dist_coast_m_30m") / 1000, "YlGnBu_r", (0, 6), "km"),
            ("Distance to a river (m)", rd("dist_river_m_30m"), "YlGnBu_r", (0, 1500), "m"), ("Distance to a main road (m)", rd("dist_road_m_30m"), "YlGnBu_r", (0, 2500), "m"),
            ("Building share of the cell", rd("building_fraction_30m"), "Greys", (0, 0.8), ""), ("Land cover", lc, None, None, "")]
    fig, axs = plt.subplots(2, 4, figsize=(7.4, 6.0))
    for ax, (title, arr, cmap, lim, unit) in zip(axs.ravel(), spec):
        a = np.where(mask, arr, np.nan)[sl]
        if cmap is None:
            codes = [10, 20, 30, 40, 50, 60, 80, 90, 95]
            cols_ = ["#2d7d46", "#a3c76d", "#d9e8a0", "#f0d878", "#c0392b", "#d7c7a4", "#4a90d9", "#6cc3c1", "#5c4a8a"]
            names = ["Trees", "Shrub", "Grass", "Crops", "Built-up", "Bare", "Water", "Wetland", "Mangrove"]
            idx = np.full(a.shape, np.nan)
            for i, c in enumerate(codes):
                idx[a == c] = i
            im = ax.imshow(idx, cmap=ListedColormap(cols_), vmin=-0.5, vmax=len(codes) - 0.5, interpolation="nearest")
            from matplotlib.patches import Patch
            ax.legend(handles=[Patch(color=c, label=n) for c, n in zip(cols_, names)], fontsize=4.6, loc="lower right",
                      frameon=True, handlelength=0.8, labelspacing=0.2, borderpad=0.3)
        else:
            im = ax.imshow(a, cmap=cmap, vmin=lim[0], vmax=lim[1], interpolation="nearest")
            cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02, shrink=0.8)
            cb.ax.tick_params(labelsize=5.5)
        ax.set_title(title, fontsize=6.8)
        ax.axis("off")
    fig.tight_layout(w_pad=0.4, h_pad=0.6)
    save(fig, "fig_layers.png")


# ------------------------------------------------------------------ 4 radar labels per year
def fig_labels():
    d = pd.read_csv(T / "flood_labels_clean_by_year.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw={"width_ratios": [1.25, 1]})
    x = np.arange(len(d))
    axs[0].bar(x - 0.2, d["raw_km2"], 0.4, color=GREY, label="Before cleaning")
    axs[0].bar(x + 0.2, d["clean_km2"], 0.4, color=BLUE, label="After cleaning (used)")
    axs[0].set_xticks(x, d["year"].astype(str), fontsize=7)
    axs[0].set_ylabel("Flood-flagged area (km$^2$)")
    axs[0].set_title("(a) Area flagged by radar each monsoon")
    axs[0].legend(frameon=False, fontsize=7)
    for i, v in enumerate(d["clean_km2"]):
        axs[0].text(i + 0.2, v + 0.04, f"{v:.2f}", ha="center", fontsize=5.8)
    axs[1].bar(x, d["positive_rate_pct"], color=ORANGE)
    axs[1].set_xticks(x, d["year"].astype(str), rotation=45, fontsize=7)
    axs[1].set_ylabel("Flood cells (% of model cells)")
    axs[1].set_title("(b) Share of cells with a flood flag")
    for i, v in enumerate(d["positive_rate_pct"]):
        axs[1].text(i, v + 0.008, f"{v:.2f}", ha="center", fontsize=5.8)
    fig.tight_layout()
    save(fig, "fig_labels.png")


# ------------------------------------------------------------------ 5 rain per year
def fig_rain():
    d = pd.read_csv(T / "rain_mumbai_by_year.csv")
    col = []
    for y in d["year"]:
        col.append(BLUE if 2001 <= y <= 2018 else ORANGE if y in (2019, 2020) else GREEN if y >= 2021 else "#c9c9c9")
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.8))
    axs[0].bar(d["year"], d["junsep_total_mm"], color=col, width=0.85)
    axs[0].axhline(d["junsep_total_mm"].median(), color="black", lw=0.8, ls="--")
    axs[0].text(1981, d["junsep_total_mm"].median() + 60, f"median {d['junsep_total_mm'].median():.0f} mm", fontsize=6.5)
    axs[0].set_ylabel("June-September rain (mm)")
    axs[0].set_title("(a) Seasonal rain, mean of the 4 Mumbai cells")
    from matplotlib.patches import Patch
    axs[0].legend(handles=[Patch(color="#c9c9c9", label="not used"), Patch(color=BLUE, label="FNO training 2001-2018"),
                           Patch(color=ORANGE, label="validation 2019-2020"), Patch(color=GREEN, label="test 2021-2025")],
                  fontsize=5.8, frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0.0, 1.0))
    axs[0].set_ylim(0, 4900)
    axs[1].bar(d["year"], d["max_1day_mm"], color=col, width=0.85)
    i = d["max_1day_mm"].idxmax()
    axs[1].annotate("27 July 2005\n546 mm", (d.loc[i, "year"], d.loc[i, "max_1day_mm"]), xytext=(1984, 480), fontsize=6.5,
                    arrowprops=dict(arrowstyle="-", lw=0.6))
    axs[1].set_ylabel("Wettest single day (mm)")
    axs[1].set_title("(b) Wettest day of each monsoon")
    fig.tight_layout()
    save(fig, "fig_rain_years.png")


# ------------------------------------------------------------------ 6 FNO scores
def fig_fno_scores():
    d = pd.read_csv(T / "fno_rain_metrics_detail_era7_windq_2001.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [1, 1.35]})
    vers = ["persistence", "FNO raw", "FNO mapped"]
    lab = ["Persistence\n(yesterday)", "FNO raw", "FNO mapped"]
    cc = [GREY, BLUE, ORANGE]
    e = d[d["kind"] == "error"]
    regs = ["Mumbai (4 cells)", "All land cells"]
    w = 0.26
    for j, v in enumerate(vers):
        vals = [float(e[(e.region == r) & (e.version == v)]["RMSE_mm"].iloc[0]) for r in regs]
        b = axs[0].bar(np.arange(2) + (j - 1) * w, vals, w, color=cc[j], label=lab[j].replace("\n", " "))
        for xx, vv in zip(np.arange(2) + (j - 1) * w, vals):
            axs[0].text(xx, vv + 0.5, f"{vv:.1f}", ha="center", fontsize=6)
    axs[0].set_xticks(range(2), ["Mumbai\n(4 cells)", "All land\n(125,050 cells)"][:2])
    axs[0].set_ylabel("RMSE (mm/day), lower is better")
    axs[0].set_title("(a) Typical error, test years 2021-2025")
    axs[0].legend(frameon=False, fontsize=6.3)
    y = d[(d["kind"] == "yes_no") & (d["region"] == "Mumbai (4 cells)")]
    th = [10, 35, 64.5, 115.6]
    for j, v in enumerate(vers):
        vals = [float(y[(y.version == v) & (y.threshold_mm == t)]["F1"].iloc[0]) for t in th]
        axs[1].bar(np.arange(4) + (j - 1) * w, vals, w, color=cc[j])
        for xx, vv in zip(np.arange(4) + (j - 1) * w, vals):
            axs[1].text(xx, vv + 0.012, f"{vv:.2f}", ha="center", fontsize=5.5)
    axs[1].set_xticks(range(4), [f">= {t:g} mm" for t in th])
    axs[1].set_ylabel("F1 score, higher is better")
    axs[1].set_ylim(0, 0.95)
    axs[1].set_title("(b) Rain / no rain at 4 thresholds (Mumbai)")
    fig.tight_layout()
    save(fig, "fig_fno_scores.png")


# ------------------------------------------------------------------ 7 FNO versions
def fig_fno_versions():
    d = pd.read_csv(T / "fno_E_era5_comparison.csv").set_index("tag")
    order = ["r2b_resid", "era0_ctrl_2001", "era1_season_2001", "era7_windq_2001"]
    names = ["Rain only\n(1981-2018)", "Rain only\n(2001-2018)", "+ season\nnumber", "+ wind and\nhumidity\n(final)"]
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0))
    pers = d.loc[order[0], "pers_mum_RMSE"]
    raw = [d.loc[t, "raw_mum_RMSE"] for t in order]
    mp = [d.loc[t, "map_mum_RMSE"] for t in order]
    x = np.arange(4)
    axs[0].bar(x - 0.2, raw, 0.4, color=BLUE, label="raw")
    axs[0].bar(x + 0.2, mp, 0.4, color=ORANGE, label="after quantile mapping")
    axs[0].axhline(pers, color="black", ls="--", lw=0.8, label=f"persistence {pers:.1f}")
    for xx, v in list(zip(x - 0.2, raw)) + list(zip(x + 0.2, mp)):
        axs[0].text(xx, v + 0.3, f"{v:.1f}", ha="center", fontsize=5.8)
    axs[0].set_xticks(x, names, fontsize=6.3)
    axs[0].set_ylim(20, 37)
    axs[0].set_ylabel("RMSE at Mumbai (mm/day), lower is better")
    axs[0].set_title("(a) Typical error")
    axs[0].legend(frameon=False, fontsize=6.3, loc="upper left")
    pc = d.loc[order[0], "pers_mum_CSI"]
    raw = [d.loc[t, "raw_mum_CSI"] for t in order]
    mp = [d.loc[t, "map_mum_CSI"] for t in order]
    axs[1].bar(x - 0.2, raw, 0.4, color=BLUE)
    axs[1].bar(x + 0.2, mp, 0.4, color=ORANGE)
    axs[1].axhline(pc, color="black", ls="--", lw=0.8, label=f"persistence {pc:.2f}")
    axs[1].legend(frameon=False, fontsize=6.3, loc="upper left")
    for xx, v in list(zip(x - 0.2, raw)) + list(zip(x + 0.2, mp)):
        axs[1].text(xx, v + 0.006, f"{v:.2f}", ha="center", fontsize=5.8)
    axs[1].set_xticks(x, names, fontsize=6.3)
    axs[1].set_ylabel("CSI for rain >= 64.5 mm, higher is better")
    axs[1].set_title("(b) Catching heavy rain (Mumbai)")
    fig.tight_layout()
    save(fig, "fig_fno_versions.png")


# ------------------------------------------------------------------ 8 XGBoost scores + SHAP
def fig_xgb():
    d = pd.read_csv(T / "xgb_eval_scores.csv")
    rows = [("Unseen years\nterrain + rain", d[(d.test == "held-out years") & (d.model == "terrain + rain") & d.part.str.contains("pooled")]),
            ("Unseen years\nterrain only", d[(d.test == "held-out years") & (d.model == "terrain only") & d.part.str.contains("pooled")]),
            ("Unseen years\nmemory guess", d[(d.test == "held-out years") & (d.model == "memory guess") & d.part.str.contains("pooled")]),
            ("Unseen places\nterrain + rain", d[(d.test == "held-out places") & (d.model == "terrain + rain")]),
            ("Unseen places\nterrain only", d[(d.test == "held-out places") & (d.model == "terrain only")])]
    cols = [BLUE, "#6aa5d0", GREY, ORANGE, "#f0b27a"]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.9))
    for ax, key, ttl in zip(axs, ["roc_auc", "pr_auc", "f1"], ["(a) ROC-AUC", "(b) PR-AUC", "(c) F1 score"]):
        vals = [float(r[1][key].iloc[0]) for r in rows]
        ax.bar(range(5), vals, color=cols)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=6)
        ax.set_xticks(range(5), [r[0] for r in rows], rotation=60, ha="right", fontsize=5.8)
        ax.set_title(ttl)
        ax.set_ylim(0, 1.08 if key == "roc_auc" else 0.75)
    fig.tight_layout()
    save(fig, "fig_xgb_scores.png")


def fig_shap():
    s = pd.read_csv(T / "xgb_eval_shap_mean.csv")
    s.columns = ["feature", "val"]
    nice = {"elevation_m": "Elevation", "dist_road_m": "Distance to road", "slope_deg": "Slope", "dist_coast_m": "Distance to coast",
            "landcover": "Land cover", "dist_river_m": "Distance to river", "rain_season_total_mm": "Rain: season total",
            "building_fraction": "Building share", "building_count": "Building count", "twi": "Wetness index (TWI)",
            "rain_max_3day_mm": "Rain: wettest 3 days", "rain_days_ge_64mm": "Rain: days >= 64.5 mm", "rain_max_1day_mm": "Rain: wettest day"}
    s = s.sort_values("val")
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.barh([nice[f] for f in s.feature], s.val, color=[ORANGE if f.startswith("rain") else GREEN for f in s.feature])
    for i, v in enumerate(s.val):
        ax.text(v + 0.03, i, f"{v:.2f}", va="center", fontsize=6)
    ax.set_xlabel("Mean size of the push on the answer (SHAP)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=GREEN, label="terrain, land and buildings"), Patch(color=ORANGE, label="yearly rain (from the FNO)")],
              frameon=False, fontsize=6.3, loc="lower right")
    fig.tight_layout()
    save(fig, "fig_shap.png")


# ------------------------------------------------------------------ 9 susceptibility classes
def fig_susc():
    d = pd.read_csv(T / "flood_susceptibility_classes.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.6))
    cols = ["#ffffb2", "#fecc5c", "#fd8d3c", "#f03b20", "#bd0026"]
    y = np.arange(5)
    axs[0].barh(y, d["pct_of_area"], color=cols, edgecolor="#555555", lw=0.4)
    for i, v in enumerate(d["pct_of_area"]):
        axs[0].text(v + 1, i, f"{v:.2f} %", va="center", fontsize=6.5)
    axs[0].set_yticks(y, d["class"])
    axs[0].set_xlim(0, 115)
    axs[0].set_title("(a) Share of Mumbai's modelled land area")
    axs[1].barh(y, d["pct_of_flagged_flood_cells"], color=cols, edgecolor="#555555", lw=0.4)
    for i, v in enumerate(d["pct_of_flagged_flood_cells"]):
        axs[1].text(v + 1, i, f"{v:.1f} %", va="center", fontsize=6.5)
    axs[1].set_yticks(y, d["class"])
    axs[1].set_xlim(0, 100)
    axs[1].set_title("(b) Share of the radar-flagged flood cells")
    fig.tight_layout()
    save(fig, "fig_susc_bars.png")


# ------------------------------------------------------------------ 10 wards
def fig_wards():
    d = pd.read_csv(T / "buildings_by_ward_relative_exposure.csv")
    d = d[d.ward != "ALL MUMBAI"].sort_values("pct_exposed")
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    ax.bar(d.ward, d.pct_exposed, color=[SEV[s] for s in d.severity], edgecolor="#444444", lw=0.4)
    ax.axhline(10, color="black", ls="--", lw=0.8)
    ax.text(0.2, 10.6, "city average 10 %", fontsize=6.5)
    for i, (v, n) in enumerate(zip(d.pct_exposed, d.buildings)):
        ax.text(i, v + 0.5, f"{v:.0f}", ha="center", fontsize=6)
    ax.set_ylabel("Buildings in the top 10 % (%)")
    ax.set_xlabel("BMC ward (sorted)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=f"{k}") for k, c in SEV.items()], title="Ward severity", fontsize=6.5, title_fontsize=6.8,
              frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "fig_wards.png")


# ------------------------------------------------------------------ 11 test design + per-year scores
def fig_design():
    from matplotlib.patches import Patch, Rectangle
    fig = plt.figure(figsize=(7.4, 3.5))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.35], hspace=0.55, wspace=0.12)
    ax = fig.add_subplot(gs[0, :])
    years = list(range(2017, 2026))
    cols = [BLUE] * 5 + [ORANGE] + [GREEN] * 3
    for i, (y, c) in enumerate(zip(years, cols)):
        ax.add_patch(Rectangle((i, 0), 0.92, 1, fc=c, ec="white"))
        ax.text(i + 0.46, 0.5, str(y), ha="center", va="center", color="white", fontsize=8, fontweight="bold")
    ax.set_xlim(0, 9)
    ax.set_ylim(-0.9, 1.5)
    ax.axis("off")
    ax.set_title("(a) Test on unseen years: the model never sees the test years", loc="left")
    ax.legend(handles=[Patch(color=BLUE, label="Learn (2017-2021)"), Patch(color=ORANGE, label="Choose the cut point (2022)"),
                       Patch(color=GREEN, label="Test (2023-2025)")], ncol=3, loc="lower center", frameon=False, fontsize=7,
              bbox_to_anchor=(0.5, -0.12))
    rng = np.random.default_rng(3)
    nr, nc = 7, 9
    rounds = rng.integers(0, 4, size=(nr, nc))
    for k in range(4):
        a = fig.add_subplot(gs[1, k])
        for r in range(nr):
            for c in range(nc):
                hid = rounds[r, c] == k
                a.add_patch(Rectangle((c, nr - 1 - r), 0.9, 0.9, fc=GREEN if hid else BLUE, ec="white", lw=0.3, alpha=1 if hid else 0.55))
        a.set_xlim(0, nc)
        a.set_ylim(0, nr)
        a.set_aspect("equal")
        a.axis("off")
        a.set_title(f"Round {k + 1}", fontsize=7.5, fontweight="normal")
    fig.text(0.02, 0.50, "(b) Test on unseen places: each 2 km square is hidden once (green = hidden, blue = used for learning)",
             fontsize=8.5, fontweight="bold", ha="left")
    save(fig, "fig_design.png")


def fig_xgb_years():
    d = pd.read_csv(T / "xgb_eval_scores.csv")
    d = d[(d.test == "held-out years") & d.part.isin(["2023", "2024", "2025"])]
    models = [("terrain + rain", "Terrain + rain", BLUE), ("terrain only", "Terrain only", "#6aa5d0"), ("memory guess", "Memory guess", GREY)]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.5))
    for ax, key, ttl in zip(axs, ["pr_auc", "f1", "recall"], ["(a) PR-AUC", "(b) F1 score", "(c) Recall"]):
        for j, (m, lab, c) in enumerate(models):
            v = [float(d[(d.model == m) & (d.part == str(y))][key].iloc[0]) for y in (2023, 2024, 2025)]
            xs = np.arange(3) + (j - 1) * 0.27
            ax.bar(xs, v, width=0.26, color=c, label=lab)
            for x, val in zip(xs, v):
                ax.text(x, val + 0.012, f"{val:.2f}", ha="center", fontsize=5.3)
        ax.set_xticks(range(3), ["2023", "2024", "2025"])
        ax.set_ylim(0, 0.82)
        ax.set_title(ttl)
    axs[0].legend(fontsize=6, frameon=False, loc="upper left", ncol=1)
    fig.tight_layout()
    save(fig, "fig_xgb_years.png")


if __name__ == "__main__":
    for f in (fig_flow, fig_fno, fig_layers, fig_labels, fig_rain, fig_fno_scores, fig_fno_versions, fig_xgb, fig_shap, fig_susc, fig_wards,
              fig_design, fig_xgb_years):
        f()

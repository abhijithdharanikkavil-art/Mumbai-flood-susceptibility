"""Step 13: rain distribution plot + two dot maps (more rain / less rain by colour).

Run AFTER 11_prepare_rain.py (it needs data/rain/imd_konkan_box.nc). Press Run in VS Code or:
    .\.venv\Scripts\python.exe scripts\12_rain_distribution_maps.py

It makes (nothing existing is changed)
  1. outputs/figures/rain_distribution_mumbai.png
       how the DAILY rain at Mumbai is distributed in the monsoon (June-September, every year of the
       record): left = number of days at each rain amount (log scale, IMD rain classes marked),
       right = the same after log(1 + rain), the transform the FNO will use.
  2. outputs/maps/rain_map_mean_junsep.png
       map of the Mumbai-Konkan region, one coloured dot per IMD cell: average June-September rain.
  3. outputs/maps/rain_map_max_1day.png
       same dots: the HIGHEST one-day rain ever recorded in that cell (and the date).
  4. data/rain/rain_cells_points.gpkg   the dots as a point layer, open it in QGIS and style by
                                         column mean_junsep_mm or max_1day_mm (graduated colours)
     outputs/tables/rain_cells.csv       the same numbers as a table
Grey = no data (IMD measures land only, so the sea has no dots).
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RAIN = ROOT / "data" / "rain"
TAB = ROOT / "outputs" / "tables"
FIG = ROOT / "outputs" / "figures"
MAPS = ROOT / "outputs" / "maps"
BOUNDARY = ROOT / "data" / "raw" / "mumbai_boundary.gpkg"
for d in (TAB, FIG, MAPS):
    d.mkdir(parents=True, exist_ok=True)

MUMBAI = (72.766, 18.882, 72.992, 19.280)          # lon min, lat min, lon max, lat max
STEP = 0.25
# IMD rain classes, mm per day
CLASSES = [("No or light rain  (under 2.5 mm)", 0, 2.5), ("Moderate  (2.5 - 64.4)", 2.5, 64.5),
           ("Heavy  (64.5 - 115.5)", 64.5, 115.6), ("Very heavy  (115.6 - 204.4)", 115.6, 204.5),
           ("Extremely heavy  (204.5 and more)", 204.5, 1e9)]
# well-known places, approximate positions (lon, lat) - only to find your way on the map
PLACES = {"Mumbai": (72.88, 19.08), "Alibag": (72.87, 18.64), "Lonavala": (73.41, 18.75),
          "Pune": (73.86, 18.52), "Nashik": (73.79, 19.99), "Mahabaleshwar": (73.66, 17.92)}


def halo():
    return [pe.withStroke(linewidth=2.2, foreground="white")]


# ------------------------------------------------------------------ plot 1
def distribution_plot(daily: pd.Series, n_years: int) -> Path:
    mon = daily[(daily.index.month >= 6) & (daily.index.month <= 9)].dropna()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.8), dpi=130)
    top = float(np.ceil(mon.max() / 20) * 20)
    counts, edges = np.histogram(mon, bins=np.arange(0, top + 10, 10))
    a1.bar(edges[:-1], counts, width=9, align="edge", color="#2b6cb0")
    a1.set_yscale("log")
    a1.set_xlabel("rain in one day at Mumbai (mm)")
    a1.set_ylabel("number of days (log scale)")
    a1.set_title(f"Daily monsoon rain at Mumbai, {mon.index.year.min()}-{mon.index.year.max()}  "
                 f"({len(mon):,} June-September days)", fontsize=10)
    for x, label in ((64.5, "heavy"), (115.6, "very heavy"), (204.5, "extremely heavy")):
        a1.axvline(x, color="#d7191c", ls="--", lw=1)
        a1.text(x + 3, a1.get_ylim()[1] * 0.55, label, rotation=90, color="#d7191c", fontsize=8, va="top")
    top_day = mon.idxmax()
    a1.annotate(f"highest: {mon.max():.0f} mm\n{top_day.date()}", (mon.max(), 1), (mon.max() - 200, 4),
                arrowprops=dict(arrowstyle="->", color="#333333"), fontsize=9)
    a1.spines[["top", "right"]].set_visible(False)

    rows = []
    for name, lo, hi in CLASSES:
        n = int(((mon >= lo) & (mon < hi)).sum())
        rows.append((name, n, 100 * n / len(mon), n / n_years))
    text = "Days per class (share of days, days per year)\n" + "\n".join(
        f"{nm}\n   {n:,} days ({p:.1f} %, {py:.1f} per year)" for nm, n, p, py in rows)
    a1.text(0.985, 0.97, text, transform=a1.transAxes, ha="right", va="top", fontsize=7.5,
            bbox=dict(facecolor="white", edgecolor="#cccccc"))

    logr = np.log1p(mon.to_numpy())
    a2.hist(logr, bins=np.linspace(0, np.log1p(top), 45), color="#2b6cb0")
    ticks = [0, 1, 5, 10, 25, 50, 100, 250, 500]
    ticks = [t for t in ticks if np.log1p(t) <= np.log1p(top)]
    a2.set_xticks(np.log1p(ticks))
    a2.set_xticklabels([str(t) for t in ticks])
    a2.set_xlabel("rain (mm), drawn on a log(1 + rain) axis")
    a2.set_ylabel("number of days")
    a2.set_title("After the log(1 + rain) transform the FNO will use: the long tail is tamed", fontsize=10)
    a2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = FIG / "rain_distribution_mumbai.png"
    fig.savefig(out)
    plt.close(fig)
    print("\nDaily monsoon rain at Mumbai - how many days in each IMD class")
    for nm, n, p, py in rows:
        print(f"   {nm:<40} {n:>6,} days  {p:5.1f} %   {py:5.1f} per year")
    print(f"   highest day: {mon.max():.0f} mm on {top_day.date()};  median of rainy days (>= 2.5 mm): "
          f"{mon[mon >= 2.5].median():.1f} mm;  99th percentile: {mon.quantile(0.99):.0f} mm")
    return out


# ------------------------------------------------------------------ maps
def outline():
    try:
        import geopandas as gpd

        return gpd.read_file(BOUNDARY).to_crs(4326)
    except Exception:
        return None


def dot_map(lon2d, lat2d, values, title, cmap, label, out_name, note_lines, ring) -> Path:
    city = outline()
    fig, ax = plt.subplots(figsize=(8.6, 8.0), dpi=150)
    ax.set_facecolor("#f2f2f2")
    ok = np.isfinite(values)
    sc = ax.scatter(lon2d[ok], lat2d[ok], c=values[ok], s=430, cmap=cmap, edgecolors="#555555",
                    linewidths=0.4, zorder=3)
    if ring is not None:
        ax.scatter([ring[0]], [ring[1]], s=760, facecolors="none", edgecolors="black", linewidths=2.2, zorder=4)
    if city is not None:
        city.boundary.plot(ax=ax, color="#d7191c", linewidth=1.8, zorder=5)
    else:
        ax.add_patch(plt.Rectangle((MUMBAI[0], MUMBAI[1]), MUMBAI[2] - MUMBAI[0], MUMBAI[3] - MUMBAI[1],
                                   fill=False, edgecolor="#d7191c", lw=1.8, zorder=5))
    for name, (x, y) in PLACES.items():
        ax.plot(x, y, marker="D", color="black", markersize=4, zorder=6)
        ax.text(x + 0.05, y + 0.04, name, fontsize=8.5, zorder=6, path_effects=halo())
    half = STEP / 2
    ax.set_xlim(lon2d.min() - half - 0.05, lon2d.max() + half + 0.05)
    ax.set_ylim(lat2d.min() - half - 0.05, lat2d.max() + half + 0.05)
    ax.set_aspect("equal")
    ax.grid(color="white", lw=0.8, zorder=0)
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_title(title, fontsize=11)
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(label)
    ax.text(0.015, 0.015, "\n".join(note_lines), transform=ax.transAxes, fontsize=8, va="bottom",
            bbox=dict(facecolor="white", edgecolor="#cccccc", alpha=0.95), zorder=7)
    ax.text(0.985, 0.012, "red line = Greater Mumbai; grey = no data (sea); dot = one 0.25 deg IMD cell",
            transform=ax.transAxes, ha="right", fontsize=6.5, color="#444444", zorder=7)
    fig.tight_layout()
    out = MAPS / out_name
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    argparse.ArgumentParser().parse_args()
    nc = RAIN / "imd_konkan_box.nc"
    if not nc.exists():
        raise SystemExit("data\\rain\\imd_konkan_box.nc is missing - run scripts\\11_prepare_rain.py first.")
    ds = xr.open_dataset(nc)
    rain = ds["rain"].load()
    ds.close()
    time = pd.DatetimeIndex(rain["time"].values)
    lat, lon = rain["lat"].values, rain["lon"].values
    data = rain.values                                           # (time, lat, lon)
    n_years = len(set(time.year))
    print(f"Rain file: {time[0].date()} to {time[-1].date()}  ({n_years} years), "
          f"grid {len(lat)} x {len(lon)} cells of {STEP} deg")

    lon_ok = (lon + STEP / 2 > MUMBAI[0]) & (lon - STEP / 2 < MUMBAI[2])
    lat_ok = (lat + STEP / 2 > MUMBAI[1]) & (lat - STEP / 2 < MUMBAI[3])
    mumbai = np.nanmean(data[:, lat_ok][:, :, lon_ok].reshape(len(time), -1), axis=1)
    daily = pd.Series(mumbai, index=time)

    out1 = distribution_plot(daily, n_years)
    print(f"saved: {out1}")

    # ---- per-cell numbers
    valid = np.isfinite(data).mean(axis=0) > 0.5
    monsoon = (time.month >= 6) & (time.month <= 9)
    mean_junsep = np.where(valid, np.nansum(data[monsoon], axis=0) / n_years, np.nan)
    filled = np.where(np.isfinite(data), data, -1.0)
    max_idx = filled.argmax(axis=0)
    max_1day = np.where(valid, np.take_along_axis(filled, max_idx[None], axis=0)[0], np.nan)
    max_date = np.vectorize(lambda i: str(time[i].date()))(max_idx)
    lon2d, lat2d = np.meshgrid(lon, lat)

    cells = pd.DataFrame({"lat": lat2d.ravel(), "lon": lon2d.ravel(), "mean_junsep_mm": mean_junsep.ravel(),
                          "max_1day_mm": max_1day.ravel(), "max_1day_date": max_date.ravel()})
    cells = cells[np.isfinite(cells["mean_junsep_mm"])].reset_index(drop=True)
    cells[["mean_junsep_mm", "max_1day_mm"]] = cells[["mean_junsep_mm", "max_1day_mm"]].round(1)
    cells.to_csv(TAB / "rain_cells.csv", index=False)
    try:
        import geopandas as gpd

        gdf = gpd.GeoDataFrame(cells, geometry=gpd.points_from_xy(cells["lon"], cells["lat"]), crs="EPSG:4326")
        gdf.to_file(RAIN / "rain_cells_points.gpkg", layer="rain_cells", driver="GPKG")
        print(f"saved: {RAIN / 'rain_cells_points.gpkg'}  (open in QGIS: {len(gdf)} points)")
    except Exception as err:
        print(f"(point layer not written: {' '.join(str(err).split())[:200]})")
    print(f"saved: {TAB / 'rain_cells.csv'}")

    def at_mumbai(a):
        return float(np.nanmean(a[np.ix_(lat_ok, lon_ok)]))

    i_mean = np.unravel_index(np.nanargmax(mean_junsep), mean_junsep.shape)
    i_max = np.unravel_index(np.nanargmax(max_1day), max_1day.shape)
    print("\nWhere is the rain highest?")
    print(f"   wettest on average : {mean_junsep[i_mean]:.0f} mm per Jun-Sep at lat {lat[i_mean[0]]:.2f}, "
          f"lon {lon[i_mean[1]]:.2f};  Mumbai: {at_mumbai(mean_junsep):.0f} mm;  "
          f"driest cell: {np.nanmin(mean_junsep):.0f} mm")
    print(f"   highest single day : {max_1day[i_max]:.0f} mm on {max_date[i_max]} at lat {lat[i_max[0]]:.2f}, "
          f"lon {lon[i_max[1]]:.2f};  Mumbai cells: {at_mumbai(max_1day):.0f} mm (average of 4 cells)")
    print("   top 5 cells by average Jun-Sep rain:")
    for _, r in cells.sort_values("mean_junsep_mm", ascending=False).head(5).iterrows():
        print(f"      lat {r.lat:.2f}, lon {r.lon:.2f}: {r.mean_junsep_mm:.0f} mm")

    out2 = dot_map(lon2d, lat2d, mean_junsep,
                   f"Average June-September rain, {time[0].year}-{time[-1].year} (IMD 0.25 deg)",
                   "YlGnBu", "average June-September rain (mm)", "rain_map_mean_junsep.png",
                   [f"Wettest (circled): {mean_junsep[i_mean]:.0f} mm",
                    f"Mumbai: {at_mumbai(mean_junsep):.0f} mm", f"Driest: {np.nanmin(mean_junsep):.0f} mm"],
                   (lon[i_mean[1]], lat[i_mean[0]]))
    out3 = dot_map(lon2d, lat2d, max_1day,
                   f"Highest one-day rain ever recorded, {time[0].year}-{time[-1].year} (IMD 0.25 deg)",
                   "YlOrRd", "highest rain in one day (mm)", "rain_map_max_1day.png",
                   [f"Highest (circled): {max_1day[i_max]:.0f} mm", f"on {max_date[i_max]}",
                    f"Mumbai cells: {at_mumbai(max_1day):.0f} mm"],
                   (lon[i_max[1]], lat[i_max[0]]))
    print(f"saved: {out2}\nsaved: {out3}")


if __name__ == "__main__":
    main()

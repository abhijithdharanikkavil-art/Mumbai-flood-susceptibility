r"""Step 26: LINE GRAPH of PREDICTED rain against TRUE rain, day by day, over Mumbai.

WHAT YOU GET.  One picture per version of the prediction, one panel (one line graph) per TEST year 2021 ... 2025:
    blue line    = the rain that really fell      (IMD rain map, average of the 4 grid cells over Mumbai, mm per day)
    orange line  = the rain the FNO predicted     (same days, same 4 cells)
The closer the orange line follows the blue line, the better the model. Every panel shows the days 1 June ... 30 September.
The test years were never used for training, so this is an honest test of the model.

TWO PICTURES (both made in one run):
    raw      the FNO output as it comes out of the model
    mapped   the same output after quantile mapping (the curve learned on the validation years 2019-2020, saved by script 22/17)

Reads  : data/rain/fno_rain_predictions_<tag>.nc           (only reads; made by the training scripts)
         outputs/models/fno_rain_qm_<tag>.npz              (only reads; the quantile-mapping curve)
Writes : outputs/figures/fno_pred_vs_true_<tag>_raw.png
         outputs/figures/fno_pred_vs_true_<tag>_mapped.png      (a NEW file name; no earlier picture is touched)

Run with no options (VS Code Run button works too): the wind + humidity model (era7_windq_2001).
Options:  --tag r2b_resid     draw another model (model E = r2b_resid, the control = era0_ctrl_2001, ...)
          --only raw          only the raw picture      (--only mapped = only the mapped picture)
"""
from __future__ import annotations

import argparse
import textwrap
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data" / "rain"
MODELS = ROOT / "outputs" / "models"
FIG = ROOT / "outputs" / "figures"

DEFAULT_TAG = "era7_windq_2001"
MUMBAI_CELLS = [(19.0, 72.75), (19.0, 73.0), (19.25, 72.75), (19.25, 73.0)]   # the 4 IMD cells over Mumbai (same list as script 15)
HEAVY = 64.5                                                                    # IMD "very heavy rain" level, mm per day

BLUE, ORANGE, GREY, INK = "#0072B2", "#E69F00", "#8A8A8A", "#222222"
NAMES = {
    "era7_windq_2001": "FNO + ERA5 wind and humidity at 850 hPa (trained 2001-2018)",
    "era0_ctrl_2001": "Control: model E settings, no extra input (trained 2001-2018)",
    "era1_season_2001": "FNO + season number (trained 2001-2018)",
    "r2b_resid": "Model E: rain history only (trained 1981-2018)",
}


def apply_qm(x, pq, oq):
    """Quantile mapping, same rule as script 17: follow the curve; above the curve's top, shift instead of cutting."""
    y = np.interp(x, pq, oq)
    hi = x > pq[-1]
    y[hi] = oq[-1] + (x[hi] - pq[-1])
    return y


def stats(o, p):
    """o, p = daily 4-cell averages."""
    ok = np.isfinite(o) & np.isfinite(p)
    o, p = o[ok], p[ok]
    corr = float(np.corrcoef(o, p)[0, 1]) if o.std() > 0 and p.std() > 0 else float("nan")
    return {"corr": corr, "rmse": float(np.sqrt(np.mean((p - o) ** 2))), "bias": float(np.mean(p - o)),
            "tot_o": float(o.sum()), "tot_p": float(p.sum()), "peak_o": float(o.max()), "peak_p": float(p.max())}


def save_png(fig, name):
    png = FIG / name
    try:
        fig.savefig(png, dpi=130)
    except OSError as err:                                                       # e.g. the old picture is open in another program
        png = FIG / f"{Path(name).stem}_{time.strftime('%H%M%S')}.png"
        print(f"  Note: {name} could not be written ({err.__class__.__name__}); saved as {png.name} instead.")
        fig.savefig(png, dpi=130)
    return png


def draw(tag, kind, dates, o_avg, p_avg, fname):
    years = sorted(set(dates.year))
    ny = len(years)
    ymax = float(np.nanmax([o_avg.max(), p_avg.max()])) * 1.12
    show_heavy = ymax > HEAVY

    fig, axes = plt.subplots(ny, 1, figsize=(15, 2.55 * ny + 2.9), sharey=True)
    axes = np.atleast_1d(axes)
    rows = []
    for ax, yr in zip(axes, years):
        m = np.asarray(dates.year == yr)
        d, o, p = dates[m], o_avg[m], p_avg[m]
        s = stats(o, p)
        rows.append({"year": yr, **s})
        if show_heavy:
            ax.axhline(HEAVY, color=GREY, ls=(0, (2, 3)), lw=1.2, zorder=1)
        ax.plot(d, o, color=BLUE, lw=2.3, zorder=3)
        ax.plot(d, p, color=ORANGE, lw=1.6, zorder=4)
        ax.set_xlim(pd.Timestamp(f"{yr}-06-01"), pd.Timestamp(f"{yr}-09-30"))
        ax.set_ylim(0, ymax)
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("1 %b"))
        ax.grid(color="#E4E4E4", lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=10, colors=INK)
        ax.set_ylabel("rain, mm per day", fontsize=10, color=INK)
        ax.set_title(f"{yr}      correlation {s['corr']:.2f}      error (RMSE) {s['rmse']:.1f} mm per day      "
                     f"season total:  true {s['tot_o']:.0f} mm,  predicted {s['tot_p']:.0f} mm",
                     loc="left", fontsize=11, color=INK, pad=6)

    label = NAMES.get(tag, tag)
    kind_text = "raw model output" if kind == "raw" else "after quantile mapping"
    fig.text(0.01, 0.975, f"Predicted vs true daily rain over Mumbai, test years {years[0]}-{years[-1]}",
             fontsize=17, fontweight="bold", color=INK, va="top")
    fig.text(0.01, 0.945, f"{label}   |   {kind_text}", fontsize=12, color=INK, va="top")

    handles = [Line2D([0], [0], color=BLUE, lw=2.3, label="TRUE rain (what really fell, IMD rain map)"),
               Line2D([0], [0], color=ORANGE, lw=1.6, label=f"PREDICTED rain (FNO, {kind_text})")]
    if show_heavy:
        handles.append(Line2D([0], [0], color=GREY, lw=1.2, ls=(0, (2, 3)), label=f"{HEAVY:g} mm per day = very heavy rain (IMD)"))
    leg = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.915), ncol=len(handles), frameon=True,
                     fontsize=11, title="What the lines mean", title_fontsize=11, borderpad=0.7, columnspacing=2.2)
    leg.get_frame().set_edgecolor("#BBBBBB")
    leg._legend_box.align = "left"

    note = ("HOW TO READ:  each panel is one year, 1 June to 30 September. Rain is the average of the 4 grid cells (about 25 km each) over Mumbai. "
            "The model sees only the 3 days before (rain, plus ERA5 wind and humidity where the name says so). "
            "The closer the orange line follows the blue line, the better. correlation: 1 = the ups and downs match perfectly. "
            "error (RMSE): the typical miss in mm per day, smaller is better. "
            "These numbers use the 4-cell average shown here, so they differ a little from the earlier tables, which score the 4 cells one by one.")
    fig.text(0.01, 0.012, "\n".join(textwrap.wrap(note, 165)), fontsize=9.5, color="#333333", va="bottom", linespacing=1.5)
    fig.subplots_adjust(left=0.065, right=0.99, top=0.835 if ny >= 4 else 0.76, bottom=0.10 if ny >= 4 else 0.2, hspace=0.62)
    png = save_png(fig, fname)
    plt.close(fig)
    return png, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--only", choices=["raw", "mapped"], default=None)
    args = ap.parse_args()
    tag = args.tag
    FIG.mkdir(parents=True, exist_ok=True)

    p = DATA / f"fno_rain_predictions_{tag}.nc"
    if not p.exists():
        raise SystemExit(f"{p.name} not found in data/rain - nothing to draw. Check the tag name (default {DEFAULT_TAG}).")
    ds = xr.open_dataset(p)
    obs, fno = ds["obs_mm"].values, ds["fno_mm"].values
    split = ds["split"].values
    when = pd.to_datetime(ds["time"].values)
    lat, lon = ds["lat"].values, ds["lon"].values
    ds.close()

    te = split == 2
    if te.sum() == 0:
        raise SystemExit("This prediction file has no test days (split 2) - nothing to draw.")
    mi = [int(np.abs(lat - la).argmin()) for la, lo in MUMBAI_CELLS]
    mj = [int(np.abs(lon - lo).argmin()) for la, lo in MUMBAI_CELLS]
    dates = when[te]
    o4 = obs[te][:, mi, mj]                                         # (days, 4 cells)
    f4 = fno[te][:, mi, mj]
    if not (np.isfinite(o4).all() and np.isfinite(f4).all()):
        raise SystemExit("Some Mumbai cells have no value on test days - stopping (the cell list may not fit this file).")

    versions = {"raw": f4}
    qm = MODELS / f"fno_rain_qm_{tag}.npz"
    if qm.exists():
        z = np.load(qm)
        versions["mapped"] = apply_qm(f4, z["pred_quantiles"], z["obs_quantiles"])
    else:
        print(f"Note: {qm.name} not found, so the 'mapped' picture is skipped.")
    if args.only:
        versions = {k: v for k, v in versions.items() if k == args.only}
        if not versions:
            raise SystemExit(f"--only {args.only}: that version is not available for {tag}.")

    o_avg = o4.mean(axis=1)
    print(f"Model: {NAMES.get(tag, tag)}   (tag {tag})")
    print(f"Test days: {len(dates)}  ({dates[0].date()} to {dates[-1].date()})   Mumbai = average of {len(MUMBAI_CELLS)} IMD cells\n")
    for kind, arr in versions.items():
        # for comparison with the earlier tables: all 4 cells one by one
        pooled_rmse = float(np.sqrt(np.mean((arr - o4) ** 2)))
        pooled_corr = float(np.corrcoef(o4.ravel(), arr.ravel())[0, 1])
        png, rows = draw(tag, kind, dates, o_avg, arr.mean(axis=1), f"fno_pred_vs_true_{tag}_{kind}.png")
        tab = pd.DataFrame(rows).rename(columns={"corr": "correlation", "rmse": "RMSE_mm", "bias": "bias_mm", "tot_o": "total_true_mm",
                                                 "tot_p": "total_pred_mm", "peak_o": "peak_true_mm", "peak_p": "peak_pred_mm"})
        print(f"=== {kind.upper()} ({'model output as it is' if kind == 'raw' else 'after quantile mapping'}) ===")
        print(tab.round(2).to_string(index=False))
        print(f"  all years, 4-cell average : correlation {stats(o_avg, arr.mean(axis=1))['corr']:.3f}   RMSE {stats(o_avg, arr.mean(axis=1))['rmse']:.2f} mm per day")
        print(f"  earlier tables (4 cells scored one by one): correlation {pooled_corr:.3f}   RMSE {pooled_rmse:.2f} mm per day")
        print(f"  Saved: outputs/figures/{png.name}\n")


if __name__ == "__main__":
    main()

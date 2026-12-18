r"""Step 25: a clear picture of the rain-model comparison (script 22), with every colour explained in plain words.

Run (or press the VS Code Run button, no arguments needed):
    .\.venv\Scripts\python.exe scripts\25_plot_fno_E_era5_clear.py

Reads   : outputs/tables/fno_E_era5_comparison.csv      (made by script 22; it is only read)
Writes  : outputs/figures/fno_E_era5_comparison_clear.png   (a NEW file; the old picture of script 22 is not touched)

Four panels, one number on top of every bar, a legend in every panel, a green band behind a model that beat the control:
  1  typical rain error, raw model output            (Mumbai 4 cells | all land cells)        lower is better
  2  typical rain error, after quantile mapping      (Mumbai 4 cells | all land cells)        lower is better
  3  catching heavy rain >= 64.5 mm/day in Mumbai    (raw | after quantile mapping | persistence)  higher is better
  4  overfitting check: validation loss minus training loss                                 smaller is better
Option: --csv PATH   another comparison table
"""
from __future__ import annotations

import argparse
import textwrap
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "outputs" / "tables" / "fno_E_era5_comparison.csv"
FIG = ROOT / "outputs" / "figures"

BLUE, SKY, GREY, ORANGE = "#0072B2", "#56B4E9", "#8A8A8A", "#E69F00"          # colour-blind safe set (Okabe-Ito)
GREEN_BAND, GREEN_TXT, INK, MUTED, GRID, DASH = "#009E73", "#00694D", "#222222", "#555555", "#DDDDDD", "#333333"

# friendly names (three short lines under every group of bars)
NICE = {
    "r2b_resid": "Model E (frozen)\nrain only\ntrained 1981-2018",
    "era0_ctrl_2001": "CONTROL\n(E, rain only)\ntrained 2001-2018",
    "era1_season_2001": "Control +\nseason number\ntrained 2001-2018",
    "era7_windq_2001": "Control + ERA5\nwind and humidity\ntrained 2001-2018",
}


def say(msg: str = "") -> None:
    print(msg.encode("ascii", "replace").decode("ascii"), flush=True)


def label_for(row) -> str:
    if row.tag in NICE:
        return NICE[row.tag]
    return "\n".join(textwrap.wrap(str(row.run), 18)[:3])


def style(ax, title, sub):
    ax.set_title(title, fontsize=12.5, fontweight="bold", color=INK, loc="left", pad=22)
    ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=9.5, color=MUTED, ha="left", va="bottom")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", labelsize=9, colors=MUTED)


def grouped(ax, x, series, fmt):
    """series = [(values, colour, legend label)], bars side by side, the value written on top of every bar."""
    k = len(series)
    w = 0.78 / k
    for j, (vals, col, lab) in enumerate(series):
        pos = x + (j - (k - 1) / 2) * w
        ax.bar(pos, vals, w * 0.92, color=col, label=lab, zorder=3)
        for p, v in zip(pos, vals):                                           # white backing so a dashed line never cuts a number
            ax.annotate(fmt(v), (p, v), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9,
                        color=INK, zorder=6, bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.9))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--csv", default=str(CSV))
    args = ap.parse_args()
    csv = Path(args.csv)
    if not csv.exists():
        say(f"Cannot find {csv}. Run scripts\\22_fno_E_era5.py first.")
        return
    df = pd.read_csv(csv)
    df = df[df["raw_mum_RMSE"].notna()].reset_index(drop=True)
    n = len(df)
    x = np.arange(n)
    names = [label_for(r) for r in df.itertuples()]
    better = [i for i, r in df.iterrows() if r["raw_verdict"] == "BETTER" or r["map_verdict"] == "BETTER"]
    pers_rmse, pers_csi = float(df["pers_mum_RMSE"].iloc[0]), float(df["pers_mum_CSI"].iloc[0])

    fig, axs = plt.subplots(2, 2, figsize=(max(15.0, 3.6 * n + 4.5), 11.0))
    fig.subplots_adjust(left=0.065, right=0.985, top=0.885, bottom=0.2, hspace=0.62, wspace=0.17)
    fig.suptitle("Rain model: does adding ERA5 wind and humidity help?   (test years 2021-2025, 610 days)",
                 fontsize=15.5, fontweight="bold", color=INK, x=0.065, ha="left", y=0.975)

    def finish(ax, ymax, with_band, vs_cols=None):
        ax.set_xlim(-0.6, n - 0.4)
        ax.set_ylim(0, ymax)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=9, color=INK)
        ax.tick_params(axis="x", length=0)
        for i in better:
            ax.axvspan(i - 0.5, i + 0.5, color=GREEN_BAND, alpha=0.12, zorder=0, lw=0)
            if with_band:
                txt = "BETTER than\nthe control"
                if vs_cols:
                    txt += f"\nMumbai {df.loc[i, vs_cols[0]]:+.1f} %\nall land {df.loc[i, vs_cols[1]]:+.1f} %"
                ax.text(i, ymax * 0.985, txt, ha="center", va="top", fontsize=9.5, fontweight="bold", color=GREEN_TXT, zorder=5)

    # 1 and 2: error, raw and after quantile mapping
    for ax, kind, ttl in ((axs[0, 0], "raw", "1. Typical rain error - raw model output"),
                          (axs[0, 1], "map", "2. Typical rain error - after quantile mapping")):
        style(ax, ttl, "RMSE in mm/day: lower is better")
        grouped(ax, x, [(df[f"{kind}_mum_RMSE"].values, BLUE, "Mumbai (4 grid cells)"),
                        (df[f"{kind}_all_RMSE"].values, SKY, "All land cells of the box (205)")], lambda v: f"{v:.1f}")
        ax.axhline(pers_rmse, color=DASH, ls="--", lw=1.2, zorder=2, label=f"Persistence (copy yesterday), Mumbai: {pers_rmse:.1f}")
        finish(ax, 58, True, (f"{kind}_mum_vs", f"{kind}_all_vs"))
        ax.set_ylabel("RMSE (mm/day)", fontsize=9.5, color=MUTED)
        ax.legend(loc="upper left", fontsize=9, frameon=False, title="What the colours mean", title_fontsize=9.5,
                  alignment="left")

    # 3: heavy rain
    ax = axs[1, 0]
    style(ax, "3. Catching heavy rain (>= 64.5 mm/day) in Mumbai", "CSI score: higher is better (1 = perfect, 0 = nothing caught)")
    grouped(ax, x, [(df["raw_mum_CSI"].values, GREY, "Raw model output"),
                    (df["map_mum_CSI"].values, ORANGE, "After quantile mapping")], lambda v: f"{v:.3f}")
    ax.axhline(pers_csi, color=DASH, ls="--", lw=1.2, zorder=2, label=f"Persistence (copy yesterday): {pers_csi:.3f}")
    top = max(df["map_mum_CSI"].max(), df["raw_mum_CSI"].max(), pers_csi) * 1.75
    finish(ax, top, False)
    ax.set_ylabel("CSI", fontsize=9.5, color=MUTED)
    ax.legend(loc="upper left", fontsize=9, frameon=False, title="What the colours mean", title_fontsize=9.5, alignment="left")

    # 4: overfitting
    ax = axs[1, 1]
    style(ax, "4. Overfitting check", "validation loss minus training loss: smaller is better")
    grouped(ax, x, [(df["gap"].values, "#5B6B7B", "gap")], lambda v: f"{v:.3f}")
    finish(ax, float(df["gap"].max()) * 1.45, False)
    ax.set_ylabel("loss gap", fontsize=9.5, color=MUTED)
    ax.text(0.025, 0.965, "A bigger gap = the model fits the training years\nbetter than the validation years (overfitting).\n"
            "One bar per model.", transform=ax.transAxes, fontsize=9, color=MUTED, ha="left", va="top")

    key = ("HOW TO READ.  RMSE = the typical size of the rain error, in mm/day (lower is better).  CSI = how well heavy-rain days are caught "
           "(1 = perfect).  Raw = the model output as it comes.  After quantile mapping = the same output corrected with a curve learned on the "
           "validation years 2019-2020 (it catches more heavy rain but adds some bias).  Persistence = simply using yesterday's rain as the forecast.  "
           "CONTROL = the frozen model E trained on the same years (2001-2018) as the ERA5 versions, so the comparison is fair.  "
           "ERA5 wind and humidity = u, v and q at 850 hPa on the days t-3, t-2, t-1.  Green band = better than the control by more than the "
           "random run-to-run change (about 2 %).")
    fig.text(0.065, 0.02, "\n".join(textwrap.wrap(key, 205)), fontsize=9, color=MUTED, ha="left", va="bottom", linespacing=1.45)

    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / "fno_E_era5_comparison_clear.png"
    try:
        fig.savefig(out, dpi=150)
    except OSError as err:                                                    # e.g. the old picture is open in another program
        out = FIG / f"fno_E_era5_comparison_clear_{time.strftime('%H%M%S')}.png"
        say(f"Note: the usual file could not be written ({err.__class__.__name__}); saved under a new name instead.")
        fig.savefig(out, dpi=150)
    plt.close(fig)
    say(f"Saved {out.relative_to(ROOT)}   ({n} models; green band: {', '.join(df.loc[better, 'run']) if better else 'none'})")


if __name__ == "__main__":
    main()

r"""Step 30: builds the FINAL design PDF of the FNO rain model (4 pages, A4).

The first PDF (outputs/models/FNO_rain_model_design.pdf, 16 Dec, "nothing trained yet") described the plan. This one describes the
model that was really built and frozen: FNO + ERA5 wind and humidity, run 'era7_windq_2001'.

Reads  : outputs/tables/fno_E_era5_comparison.csv           (scores of E, the control and the frozen model, and of persistence)
         outputs/tables/fno_rain_test_metrics.csv and fno_rain_categorical_scores.csv      (scores of the first model, v1)
Writes : outputs/models/FNO_rain_model_design_final.pdf     (NEW name; the old PDF is kept)

The numbers about the network (254,209 per model, 13 input channels ...) were read from the saved frozen model
outputs/models/fno_rain_best_era7_windq_2001.pt on 17 Dec 2026 and are typed in below.

Run with no options (VS Code Run button works too). It only draws; it trains nothing and changes no other file.
"""
from __future__ import annotations

import os
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

warnings.filterwarnings("ignore")
matplotlib.rcParams["pdf.fonttype"] = 42

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"
OUT = ROOT / "outputs" / "models" / "FNO_rain_model_design_final.pdf"
TOTAL = 4
W, H, MX = 8.27, 11.69, 0.6                      # A4 in inches, side margin
CW = W - 2 * MX                                  # content width

INK, GREY, HEAD = "#1d1d1d", "#666666", "#1F3A5F"
GROUPS = {"data": ("#DCEBF7", "#0072B2"), "model": ("#FBEBC8", "#C98400"),
          "test": ("#D3EFE5", "#007A5A"), "link": ("#F3DDE9", "#A0467A")}
GROUP_NAMES = {"data": "Data preparation", "model": "Model and training", "test": "Testing and mapping", "link": "Freeze and link to XGBoost"}


# ---------------------------------------------------------------------------------------------------------
class Page:
    """One A4 page drawn in inches, y counted downwards from the top edge."""

    def __init__(self, n: int):
        self.n = n
        self.fig = plt.figure(figsize=(W, H))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(H, 0)
        self.ax.axis("off")
        self.rend = self.fig.canvas.get_renderer()
        self.text(MX, 0.36, "FNO rainfall model: final design and results  |  whole-Greater-Mumbai flood susceptibility project", 7.5, color=GREY)
        self.text(W - MX, 0.36, f"Page {n} of {TOTAL}", 7.5, color=GREY, ha="right")
        self.ax.plot([MX, W - MX], [0.52, 0.52], color="#BBBBBB", lw=0.6)

    # ---- text ----
    def text(self, x, y, s, size=9.0, weight="normal", color=INK, ha="left", va="top", style="normal", **kw):
        return self.ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va, fontstyle=style, **kw)

    def tw(self, s, size, weight="normal"):
        t = self.ax.text(0, 0, s, fontsize=size * 10, fontweight=weight)                 # measured at 10 x size: hinting rounds small text
        w = t.get_window_extent(self.rend).width / self.fig.dpi / 10
        t.remove()
        return w

    def wrap(self, s, width, size, weight="normal", first=0.0):
        lines, cur, lim = [], "", width * 0.965
        for word in s.split():
            cand = (cur + " " + word).strip()
            avail = lim - (first if not lines else 0.0)
            if cur and self.tw(cand, size, weight) > avail:
                lines.append(cur)
                cur = word
            else:
                cur = cand
        if cur:
            lines.append(cur)
        return lines

    def para(self, x, y, width, s, size=9.0, color=INK, lead=1.4, weight="normal"):
        for ln in self.wrap(s, width, size, weight):
            self.text(x, y, ln, size, weight, color)
            y += size * lead / 72
        return y

    def bullet(self, x, y, width, lead_txt, body, size=8.6, lead=1.38, gap=0.045):
        tx, w = x + 0.15, width - 0.15
        self.text(x, y, "•", size)
        space = self.tw("a a", size) - self.tw("aa", size)                      # a trailing space is not counted by the text extent
        lw = self.tw(lead_txt, size, "bold") + space if lead_txt else 0.0
        lines = self.wrap(body, w, size, first=lw)
        if lead_txt:
            self.text(tx, y, lead_txt, size, "bold")
        for i, ln in enumerate(lines):
            self.text(tx + (lw if i == 0 else 0.0), y, ln, size)
            y += size * lead / 72
        return y + gap

    def heading(self, x, y, s, size=12.5):
        self.text(x, y, s, size, "bold", HEAD)
        return y + size * 1.55 / 72

    # ---- shapes ----
    def rbox(self, x, y, w, h, fc, ec, lw=1.1, r=0.06, z=1):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))

    def arrow(self, x0, y0, x1, y1, color=GREY, lw=1.2, head=True):
        self.ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=3,
                         arrowprops=dict(arrowstyle="-|>" if head else "-", color=color, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=9))

    def box(self, x, y, w, h, group, title, body, tsize=8.3, bsize=7.3, centre=False):
        fc, ec = GROUPS[group]
        self.rbox(x, y, w, h, fc, ec)
        cx = x + w / 2 if centre else x + 0.08
        ha = "center" if centre else "left"
        yy = y + 0.07
        for ln in self.wrap(title, w - 0.14, tsize, "bold"):
            self.text(cx, yy, ln, tsize, "bold", ha=ha)
            yy += tsize * 1.3 / 72
        yy += 0.02
        for ln in self.wrap(body, w - 0.14, bsize):
            self.text(cx, yy, ln, bsize, color="#333333", ha=ha)
            yy += bsize * 1.3 / 72

    def box_height(self, w, title, body, tsize=8.3, bsize=7.3):
        nt = len(self.wrap(title, w - 0.14, tsize, "bold"))
        nb = len(self.wrap(body, w - 0.14, bsize))
        return 0.07 + nt * tsize * 1.3 / 72 + 0.02 + nb * bsize * 1.3 / 72 + 0.08

    # ---- table ----
    def table(self, x, y, cols, header, rows, size=8.0, pad=0.045, hl=None, aligns=None, bold_col0=False):
        hl = hl or {}
        aligns = aligns or ["left"] * len(cols)
        lh = size * 1.28 / 72

        def cell_lines(txt, wcol, weight="normal"):
            return self.wrap(str(txt), wcol - 2 * pad, size, weight)

        def draw_row(yy, cells, fill, weight, color, bold0=False):
            lines = [cell_lines(c, cols[i], "bold" if (weight == "bold" or (bold0 and i == 0)) else "normal") for i, c in enumerate(cells)]
            h = max(len(l) for l in lines) * lh + 2 * pad
            if fill:
                self.ax.add_patch(Rectangle((x, yy), sum(cols), h, fc=fill, ec="none", zorder=0.5))
            cx = x
            for i, ls in enumerate(lines):
                for k, ln in enumerate(ls):
                    if aligns[i] == "left":
                        tx, ha = cx + pad, "left"
                    elif aligns[i] == "center":
                        tx, ha = cx + cols[i] / 2, "center"
                    else:
                        tx, ha = cx + cols[i] - pad, "right"
                    self.text(tx, yy + pad + k * lh, ln, size, "bold" if (weight == "bold" or (bold0 and i == 0)) else "normal", color, ha=ha)
                cx += cols[i]
            return h

        y = y + draw_row(y, header, HEAD, "bold", "white")
        for i, r in enumerate(rows):
            fill = hl.get(i, "#F2F5F8" if i % 2 == 0 else None)
            y += draw_row(y, r, fill, "normal", INK, bold0=bold_col0)
            self.ax.plot([x, x + sum(cols)], [y, y], color="#D5DAE0", lw=0.5, zorder=0.6)
        return y


# ---------------------------------------------------------------------------------------------------------
def load_scores():
    comp = pd.read_csv(TAB / "fno_E_era5_comparison.csv").set_index("tag")
    met = pd.read_csv(TAB / "fno_rain_test_metrics.csv")
    cat = pd.read_csv(TAB / "fno_rain_categorical_scores.csv")
    mum = met[(met.region == "Mumbai 4 cells") & (met.method == "FNO")].iloc[0]
    alll = met[(met.region == "all land cells") & (met.method == "FNO")].iloc[0]
    c = cat[(cat.region == "Mumbai 4 cells") & (cat.method == "FNO") & (cat.threshold_mm == 64.5)].iloc[0]
    v1 = dict(mum=mum.RMSE_mm, all=alll.RMSE_mm, pod=c.POD, csi=c.CSI)
    row = lambda tag, ver: dict(mum=comp.loc[tag, f"{ver}_mum_RMSE"], all=comp.loc[tag, f"{ver}_all_RMSE"],
                                pod=comp.loc[tag, f"{ver}_mum_POD"], csi=comp.loc[tag, f"{ver}_mum_CSI"])
    sc = {"pers": row("era7_windq_2001", "pers"), "v1": v1, "E_raw": row("r2b_resid", "raw"), "E_map": row("r2b_resid", "map"),
          "ctrl": row("era0_ctrl_2001", "raw"), "W_raw": row("era7_windq_2001", "raw"), "W_map": row("era7_windq_2001", "map")}
    # the frozen numbers quoted everywhere else in the project
    assert abs(sc["W_raw"]["mum"] - 26.093) < 0.01 and abs(sc["W_map"]["csi"] - 0.435) < 0.001 and abs(sc["pers"]["mum"] - 34.399) < 0.01
    return sc


def f1_from_csi(csi):
    return 2 * csi / (1 + csi)


# ---------------------------------------------------------------------------------------------------------
def page1(sc):
    p = Page(1)
    p.text(MX, 0.72, "FNO Rainfall Model", 23, "bold", HEAD)
    p.text(MX, 1.2, "Final design, structure and results of the frozen rain model (run era7_windq_2001)", 12.5, color=INK)
    p.text(MX, 1.46, "Rain-prediction part of the whole-Mumbai flood susceptibility project  |  17 December 2026  |  status: trained, tested and frozen",
           8, color=GREY)

    y = p.heading(MX, 1.78, "1.  The model in one stroke")
    y = p.para(MX, y, CW,
               "The model looks at the last three days of two kinds of maps over a 16 × 16 block of 0.25° cells that covers Mumbai and the Konkan "
               "coast: the IMD rain, and ERA5 weather at 850 hPa (wind u, v and humidity q: the monsoon low-level jet and the moisture it carries). "
               "From these it predicts the rain map of day t. Rain is first compressed with a logarithm, because a few extreme days would otherwise "
               "dominate everything, and every input is rescaled with a mean and standard deviation taken from the training years only. A Fourier "
               "Neural Operator (FNO) then reads the whole map at once: it moves the picture into the frequency domain, learns how large-scale "
               "patterns (monsoon bands, Ghats rainfall, the coastal gradient) change from one day to the next, and moves back to a map. It does not "
               "predict the rain from scratch: it predicts the change from yesterday's rain, and three FNOs with different random starts are averaged. "
               "The output is converted back to millimetres and judged against persistence (yesterday's rain). Two forms are kept: the raw output "
               "and a quantile-mapped output that finds more heavy rain. The model is now frozen; its rain is used later as an input feature of the "
               "separate XGBoost flood model.", size=8.6)

    y = p.heading(MX, y + 0.12, "2.  Overall block diagram")
    steps = [
        ("data", "1  IMD daily rain", "0.25° grid, 1981–2025, cut to 16 × 16 cells"),
        ("data", "2  ERA5 weather", "wind u, v and humidity q at 850 hPa, daily, 2001–2025"),
        ("data", "3  Log + normalise", "rain: log(1 + R); every input z-scored, training years only"),
        ("data", "4  Make samples", "3 past days of rain, u, v, q + land mask = 13 channels → rain on day t"),
        ("data", "5  Split by year", "Train 2001–18\nVal 2019–20\nTest 2021–25"),
        ("model", "6  FNO × 3 models", "width 32, 3 Fourier layers, 8 × 8 modes, ≈254 k weights each; learns the change from yesterday"),
        ("model", "7  Loss function", "masked, weighted MSE; heavy rain counts more; best epoch kept by validation"),
        ("test", "8  Test and compare", "RMSE, F1, CSI, ROC-AUC in mm, against persistence"),
        ("test", "9  Quantile mapping", "curve from 2019–20 stretches heavy rain (the mapped form)"),
        ("link", "10  Freeze, hand-off", "files fingerprinted; predicted rain → XGBoost (separate model)"),
    ]
    bw, gap = 1.27, (CW - 5 * 1.27) / 4
    for r in (0, 1):
        sub = steps[5 * r:5 * r + 5]
        hh = max(p.box_height(bw, t, b.replace("\n", " ") if "\n" not in b else b) for _, t, b in sub)
        hh = max(hh, 0.95)
        for i, (g, t, b) in enumerate(sub):
            x = MX + i * (bw + gap)
            p.rbox(x, y, bw, hh, *GROUPS[g], lw=1.2)
            yy = y + 0.07
            for ln in p.wrap(t, bw - 0.14, 8.3, "bold"):
                p.text(x + 0.08, yy, ln, 8.3, "bold")
                yy += 8.3 * 1.3 / 72
            yy += 0.02
            for part in b.split("\n"):
                for ln in p.wrap(part, bw - 0.14, 7.3):
                    p.text(x + 0.08, yy, ln, 7.3, color="#333333")
                    yy += 7.3 * 1.3 / 72
            if i < 4:
                p.arrow(x + bw + 0.02, y + hh / 2, x + bw + gap - 0.02, y + hh / 2)
        if r == 0:
            xm = MX + 4 * (bw + gap) + bw / 2                     # elbow from box 5 down and back to box 6
            ye = y + hh + 0.2
            p.arrow(xm, y + hh, xm, ye, head=False)
            p.arrow(xm, ye, MX + bw / 2, ye, head=False)
            p.arrow(MX + bw / 2, ye, MX + bw / 2, y + hh + 0.4)
            y += hh + 0.4
        else:
            y += hh
    y += 0.12
    x = MX
    for g, name in GROUP_NAMES.items():
        p.rbox(x, y, 0.16, 0.12, *GROUPS[g], lw=1.0, r=0.02)
        p.text(x + 0.22, y - 0.005, name, 7.5, color="#333333")
        x += 0.22 + p.tw(name, 7.5) + 0.3

    y = p.heading(MX, y + 0.3, "3.  What each step gained")
    y = p.para(MX, y, CW, "Test years 2021–2025 (610 days, never used for training); Mumbai = the 4 IMD cells, pooled. RMSE in mm per day, smaller is better. "
                          "Recall, CSI and F1 are for heavy rain (64.5 mm per day or more, IMD \"heavy\"), larger is better.", size=8.0, color="#333333")
    rows = [("Persistence: copy yesterday's rain", sc["pers"]), ("First FNO (v1): rain only, one model", sc["v1"]),
            ("Model E (rain only, 3 models, trained 1981–2018)", sc["E_raw"]),
            ("Model E after quantile mapping", sc["E_map"]),
            ("Control: model E, trained 2001–2018, no ERA5", sc["ctrl"]),
            ("FINAL (frozen): E + ERA5 wind and humidity, raw", sc["W_raw"]),
            ("FINAL (frozen): E + ERA5 wind and humidity, mapped", sc["W_map"])]
    body = [[n, f"{d['mum']:.2f}", f"{d['all']:.2f}", f"{d['pod']:.3f}", f"{d['csi']:.3f}", f"{f1_from_csi(d['csi']):.3f}"] for n, d in rows]
    hdr = ["Version", "Mumbai RMSE", "All-land RMSE", "Recall (heavy)", "CSI", "F1"]
    cols = [3.4, 0.74, 0.74, 0.74, 0.74, 0.74]
    cols[-1] = CW - sum(cols[:-1])
    y = p.table(MX, y + 0.04, cols, hdr, body, size=7.8, hl={5: "#CFEBDD", 6: "#CFEBDD"}, aligns=["left"] + ["center"] * 5) + 0.1
    y = p.bullet(MX, y, CW, "Tried and dropped (no gain on the test years):",
                 "a smaller model with stronger weight decay; six changes from the FNO guide (padding, fewer modes, bigger weight decay, input noise, "
                 "channel MLP with dropout, Tucker factorisation); a season number; a heavier loss weight.", size=8.0)
    p.bullet(MX, y, CW, "Honest note:",
             "17 versions were compared on the same test years, so the final scores are slightly optimistic; the held-out year of the XGBoost "
             "flood model will give a second check.", size=8.0)
    return p


def page2():
    p = Page(2)
    p.text(MX, 0.68, "Detailed block diagram", 17, "bold", HEAD)
    p.text(MX, 1.02, "Every step from raw data to the hand-off to XGBoost, with the data shape after each step (right column).", 8.6, color=GREY)
    rows = [
        ("A", "data", "Raw IMD daily rain, cut to the Mumbai–Konkan box",
         "One file per year on the all-India grid (129 × 135 cells of 0.25°), 1981–2025. Day D = the 24 hours ending 08:30 IST of day D. "
         "Missing values (−999) and sea cells become NaN. The box is 16 × 16 cells (lon 72.0–75.75°E, lat 17.25–21.0°N); Mumbai is covered by "
         "only 4 cells. A mask records 1 = land (205 cells), 0 = sea (51 cells).",
         "16,436 days × 16 × 16 rain + one 16 × 16 land mask"),
        ("B", "data", "ERA5 wind and humidity at 850 hPa",
         "Daily means of wind u, v and specific humidity q at 850 hPa (the monsoon low-level jet and its moisture) on the same 16 × 16 box, "
         "1 May–30 Sep of 2001–2025, joined from the yearly files (script 24) and checked against the rain grid. One gap, v on 12–16 July "
         "2008 (5 days), is filled by a straight line in time.",
         "3,825 days × 16 × 16 for each of u, v, q"),
        ("C", "data", "Log transform and normalise",
         "Rain: x = log(1 + R) (0 mm → 0, 100 mm → 4.6, 546 mm → 6.3), then z = (x − 1.280) / 1.376 with one mean and one std from the Jun–Sep "
         "land cells of the training years only. u, v and q: each gets its own z-score from the training years. Sea cells of rain are set to 0.",
         "mean 0, std 1 (training years)"),
        ("D", "data", "Build samples (one per Jun–Sep day t)",
         "Input = z of rain, u850, v850 and q850 on days t−3, t−2, t−1 (12 channels) + the land mask (1) = 13 channels. Target = z of rain on "
         "day t. Only days before t are used, so nothing of the day to predict leaks in. 122 target days per monsoon.",
         "input 13 × 16 × 16, target 1 × 16 × 16; 3,050 samples"),
        ("E", "data", "Split by whole years",
         "Train 2001–2018 (18 years), validation 2019–2020 (2 years), test 2021–2025 (5 years); whole years stay together so neighbouring days "
         "never leak between sets. ERA5 starts in 2001, so training starts in 2001 (the rain-only model E could start in 1981).",
         "train 2,196 | val 244 | test 610 samples"),
        ("F", "model", "FNO forward pass: the change from yesterday",
         "Add 2 position channels (x, y) → 15 channels → lifting to 32 channels → 3 Fourier layers (FFT, keep 8 × 8 modes, learned weights, "
         "inverse FFT, plus a 1 × 1 linear path, add, GELU) → projection to 1 channel. Then the z of rain on day t−1 is added: the network only "
         "learns what changes. Details on page 3.",
         "15 × 16 × 16 → 32 × 16 × 16 → 1 × 16 × 16; + yesterday"),
        ("G", "model", "Training: three models and the loss",
         "Three FNOs with different random starts (seeds 0, 1, 2) are trained; the prediction is their average. Loss = masked weighted MSE "
         "(page 4). AdamW, learning rate 1e-3, weight decay 1e-4, batch 32, up to 200 epochs; the validation loss keeps the best model "
         "(epochs 11, 9, 11); learning rate halved after 8 stalled epochs, stop after 20.",
         "69 batches per epoch (2,196 / 32), then validation"),
        ("H", "test", "Test once, compare with persistence",
         "The averaged model is run once on 2021–2025; the z-score and the log are undone to give mm. Baseline: persistence (rain of day t−1). "
         "Scores: RMSE, MAE, bias, correlation, NSE, KGE, and for rain of at least 10, 35, 64.5 and 115.6 mm: precision, recall, F1, CSI, FAR, ROC-AUC.",
         "predictions in mm for 610 test days"),
        ("I", "test", "Quantile mapping (the second form)",
         "The raw model under-predicts heavy rain. A curve of 147 quantile pairs (predicted → measured), fitted on the validation years 2019–2020 "
         "(all land cells), is applied to the test years. The hit rate at 64.5 mm rises from 0.49 to 0.68, at the price of more false alarms and about "
         "+6 mm wet bias in Mumbai. Raw or mapped for XGBoost is decided later.",
         "mapped mm for the same 610 days"),
        ("J", "link", "Freeze and hand-off (separate model)",
         "The model is frozen: its files are fingerprinted (SHA-256, script 27) in FROZEN_rain_model.json and must not change. The predicted rain "
         "at Mumbai's cells becomes a feature of the XGBoost flood model, later. No gradient flows between the two models; the flood labels never "
         "re-train the FNO.",
         "Mumbai cells' rain → XGBoost feature"),
    ]
    rw, gap = 1.55, 0.1
    lw_ = CW - rw - gap
    y = 1.22
    for letter, g, title, desc, shape in rows:
        fc, ec = GROUPS[g]
        d_lines = p.wrap(desc, lw_ - 0.6, 7.5)
        s_lines = p.wrap(shape, rw - 0.16, 7.5, "bold")
        h_left = 0.06 + 8.6 * 1.3 / 72 + 0.03 + len(d_lines) * 7.5 * 1.32 / 72 + 0.07
        h_right = 0.06 + 0.14 + len(s_lines) * 0.135 + 0.07
        h = max(h_left, h_right, 0.5)
        p.rbox(MX, y, lw_, h, fc, ec)
        p.ax.add_patch(Rectangle((MX + 0.1, y + 0.09), 0.28, 0.28, fc=ec, ec="none", zorder=2))
        p.text(MX + 0.24, y + 0.23, letter, 10.5, "bold", "white", ha="center", va="center", zorder=3)
        p.text(MX + 0.5, y + 0.06, title, 8.6, "bold")
        yy = y + 0.06 + 8.6 * 1.3 / 72 + 0.03
        for ln in d_lines:
            p.text(MX + 0.5, yy, ln, 7.5, color="#222222")
            yy += 7.5 * 1.32 / 72
        xr = MX + lw_ + gap
        p.rbox(xr, y, rw, h, "#F4F6F8", "#9AA5B1", lw=0.9)
        p.text(xr + 0.08, y + 0.05, "Shape after this step", 6.6, color=GREY)
        yy = y + 0.05 + 0.14
        for ln in s_lines:
            p.text(xr + 0.08, yy, ln, 7.5, "bold", "#222222")
            yy += 0.135
        y += h + 0.05

    # timeline of the years
    y += 0.07
    p.text(MX, y, "Year timeline of the split (IMD rain 1981–2025, ERA5 2001–2025)", 9.3, "bold", HEAD)
    y += 0.3
    x0 = lambda yr: MX + (yr - 1981) / (2026 - 1981) * CW
    bar_h = 0.28
    segs = [(1981, 2001, "#E4E4E4", "#9A9A9A", "1981–2000: rain only (model E)"), (2001, 2019, "#9CC9E8", "#0072B2", "Train 2001–2018 (18 years)"),
            (2019, 2021, "#F5D38A", "#C98400", ""), (2021, 2026, "#9FD9C2", "#007A5A", "Test 2021–25")]
    for a, b, fc, ec, lab in segs:
        lab_size = 7.4 if b - a > 6 else 6.8
        p.ax.add_patch(Rectangle((x0(a), y), x0(b) - x0(a), bar_h, fc=fc, ec=ec, lw=1.0))
        if lab:
            p.text((x0(a) + x0(b)) / 2, y + bar_h / 2, lab, lab_size, "bold", INK, ha="center", va="center")
    p.text((x0(2019) + x0(2021)) / 2, y - 0.03, "Val", 6.8, "bold", "#8a5a00", ha="center", va="bottom")
    for yr, ha, dx in ((1981, "left", 0), (2001, "center", 0), (2019, "right", 0.02), (2021, "left", -0.02), (2025, "right", 0)):
        p.text(x0(yr) + dx, y + bar_h + 0.03, str(yr), 7, color=GREY, ha=ha)
    y += bar_h + 0.22
    p.ax.add_patch(Rectangle((x0(2017), y), x0(2026) - x0(2017), 0.13, fc="#F3DDE9", ec="#A0467A", lw=0.9))
    p.text(x0(2017) - 0.06, y + 0.065, "Sentinel-1 flood-label years 2017–2025 (used later by XGBoost)", 7.2, color="#7a3560", ha="right", va="center")
    y += 0.2
    p.text(MX, y, "Validation (2 years) tunes the training, stops it at the right time and fits the mapping curve; the test years (5) are used for the scores.",
           7.4, color=GREY)
    return p


def page3():
    p = Page(3)
    p.text(MX, 0.68, "Inside the FNO", 17, "bold", HEAD)
    p.text(MX, 1.04, "The model structure as one picture: the full network on top, one Fourier layer opened up below.", 8.6, color=GREY)

    # ---- network
    y0 = 2.0
    labels = [("Input", "13 channels + 2 position = 15, 16 × 16", "data"), ("Lifting", "15 → 64 → 32 channels", "model"),
              ("Fourier × 3", "32 channels, 16 × 16", "model"), ("Projection", "32 → 64 → 1 channel", "model"),
              ("+ yesterday", "z of rain on day t−1", "test"), ("Output", "rain on day t, 1 channel, 16 × 16", "link")]
    bw = 1.0
    gap = (CW - 6 * bw) / 5
    bh = 0.8
    xs = [MX + i * (bw + gap) for i in range(6)]
    for x, (t, b, g) in zip(xs, labels):
        p.box(x, y0, bw, bh, g, t, b, tsize=8.4, bsize=7.2, centre=True)
    for i in range(5):
        p.arrow(xs[i] + bw + 0.02, y0 + bh / 2, xs[i + 1] - 0.02, y0 + bh / 2)
    ytop = y0 - 0.3                                               # the skip path from the input to the "+ yesterday" box
    p.arrow(xs[0] + bw / 2, y0, xs[0] + bw / 2, ytop, head=False, color="#007A5A")
    p.arrow(xs[0] + bw / 2, ytop, xs[4] + bw / 2, ytop, head=False, color="#007A5A")
    p.arrow(xs[4] + bw / 2, ytop, xs[4] + bw / 2, y0 - 0.01, color="#007A5A")
    p.text((xs[0] + xs[4]) / 2 + bw / 2, ytop - 0.03, "skip path: yesterday's rain is passed straight to the end (channel t−1)", 7.2,
           color="#007A5A", ha="center", va="bottom")

    # ---- one Fourier layer
    y1 = 3.25
    p.text(MX, y1, "One Fourier layer (the same design is used 3 times, each with its own weights)", 9.3, "bold", HEAD)
    y1 += 0.32
    p.text(MX + 1.0, y1, "Global path: every cell can influence every other cell", 7.6, "bold", "#C98400")
    gy, gh = y1 + 0.2, 0.78
    top = [("FFT", "map → waves"), ("Keep 8×8 modes", "lowest frequencies only"), ("Learned weights", "32×32×8×5 complex"),
           ("Inverse FFT", "waves → map")]
    gx0, gw, ggap = MX + 1.0, 1.1, 0.18
    for i, (t, b) in enumerate(top):
        x = gx0 + i * (gw + ggap)
        p.box(x, gy, gw, gh, "model", t, b, tsize=7.9, bsize=7.2, centre=True)
        if i < 3:
            p.arrow(x + gw + 0.02, gy + gh / 2, x + gw + ggap - 0.02, gy + gh / 2)
    ly = gy + gh + 0.42
    p.text(MX + 1.0, ly - 0.2, "Local path: each cell mixed on its own (32 → 32)", 7.6, "bold", "#007A5A")
    lw_total = 4 * gw + 3 * ggap
    p.box(gx0, ly, lw_total, 0.46, "test", "1 × 1 linear", "mixes the 32 channels at every cell separately; carries the local detail", tsize=7.9, bsize=7.2, centre=True)
    # input box and the join
    gmid, lmid = gy + gh / 2, ly + 0.23
    ymid = (gmid + lmid) / 2
    p.box(MX, ymid - 0.3, 0.8, 0.6, "data", "Input", "32 ch, 16 × 16", tsize=8.2, bsize=7.2, centre=True)
    xl = gx0 - 0.1
    p.arrow(MX + 0.8, ymid, xl, ymid, head=False)
    p.arrow(xl, ymid, xl, gmid, head=False)
    p.arrow(xl, gmid, gx0 - 0.02, gmid)
    p.arrow(xl, ymid, xl, lmid, head=False)
    p.arrow(xl, lmid, gx0 - 0.02, lmid)
    xe = gx0 + lw_total                                                   # right end of both paths
    xa = xe + 0.3                                                         # the Add circle
    p.arrow(xe + 0.02, gmid, xa, gmid, head=False)
    p.arrow(xe + 0.02, lmid, xa, lmid, head=False)
    p.arrow(xa, gmid, xa, ymid - 0.14)
    p.arrow(xa, lmid, xa, ymid + 0.14)
    p.ax.add_patch(Circle((xa, ymid), 0.14, fc="white", ec=GREY, lw=1.2, zorder=4))
    p.text(xa, ymid, "+", 11, "bold", INK, ha="center", va="center", zorder=5)
    p.box(xa + 0.3, ymid - 0.17, 0.62, 0.34, "model", "GELU", "", tsize=8.0, centre=True)
    p.arrow(xa + 0.14, ymid, xa + 0.29, ymid)
    p.text(xa + 0.61, ymid + 0.23, "to the next layer", 6.8, color=GREY, ha="center")
    yf = ly + 0.7
    p.text(MX, yf, r"$v_{l+1}=\mathrm{GELU}\!\left(W\,v_l+\mathcal{F}^{-1}\!\left(R\cdot\mathcal{F}(v_l)\right)\right)$", 10.5)
    p.para(MX + 3.75, yf + 0.0, CW - 3.75, "v = feature maps, W = 1 × 1 linear weights (local path), F = FFT, R = learned complex weights on the kept modes "
                                           "(global path)", size=7.2, color=GREY)

    # ---- explanation
    y = yf + 0.5
    y = p.heading(MX, y, "How one Fourier layer works", 11)
    items = [
        ("FFT:", "turns each of the 32 channel maps (16 × 16) into frequencies, i.e. a sum of wave patterns of different sizes. Large waves = big "
                 "rain bands; small waves = cell-to-cell detail."),
        ("Keep 8 × 8 modes:", "only the lowest frequencies are kept (roughly the smoother half). The finest noise is dropped, which is a sensible "
                                  "filter for rain on a coarse 0.25° grid."),
        ("Learned weights:", "for every pair (input channel, output channel) and every kept frequency the model learns one complex number. Because a wave "
                             "spans the whole box, one layer already links the Ghats, the coast and the sea."),
        ("Inverse FFT and 1 × 1 path:", "the inverse FFT turns the filtered frequencies back into a map; the 1 × 1 linear path mixes the 32 channels "
                                            "at each cell and carries the local detail that the cut-off removed."),
        ("Add + GELU:", "the two paths are added and passed through a smooth non-linearity, so the model can represent non-linear rain behaviour. Three "
                        "such layers are stacked."),
        ("Wind and humidity:", "the u, v and q channels enter exactly like the rain channels: the lifting layer mixes all 15 channels at every cell "
                               "before the first Fourier layer."),
        ("Change from yesterday:", "the network output is added to yesterday's normalised rain, so an output of zero means \"same as yesterday\" and the "
                                  "model only has to learn what changes."),
    ]
    for lead, body in items:
        y = p.bullet(MX, y, CW, lead, body, size=8.2, gap=0.035)

    y = p.heading(MX, y + 0.08, "Where the weights are (read from the saved frozen model)", 11)
    rows = [["Position embedding", "adds 2 fixed channels (x, y)", "0 (not learned)"],
            ["Lifting", "15 → 64 → 32 (1×1 layers)", "3,104"],
            ["Fourier layers: spectral weights", "32 × 32 × 8 × 5 complex, per layer, 3 layers", "245,760 (complex = 2 numbers)"],
            ["Fourier layers: linear path + bias", "32 → 32 per layer + bias, 3 layers", "3,168"],
            ["Projection", "32 → 64 → 1 (1×1 layers)", "2,177"],
            ["Total, one model", "", "254,209"],
            ["All three models", "3 × 254,209; the prediction is their average", "762,627"]]
    y = p.table(MX, y, [2.4, 2.9, CW - 5.3], ["Part", "Shape", "Numbers"], rows, size=7.8, hl={5: "#E3ECF5"}, bold_col0=False)
    p.text(MX, y + 0.07, "About 97 % of the numbers of one model sit in the Fourier weights.", 7.8, color=GREY)
    return p


def page4():
    p = Page(4)
    p.text(MX, 0.68, "Parameters, loss function and how the model is used", 16, "bold", HEAD)
    p.text(MX, 1.0, "All values are those of the frozen model (run era7_windq_2001); everything was trained on CPU.", 8.4, color=GREY)
    y = p.heading(MX, 1.3, "4.  Parameters used", 11.5)
    rows = [["Rain box", "16 × 16 cells, 0.25°", "Lon 72.0–75.75°E, lat 17.25–21.0°N; 205 land + 51 sea cells; Mumbai = 4 cells"],
            ["Input and target", "3 past days → day t; 13 channels", "rain, u850, v850, q850 on days t−3 … t−1 = 12, plus the land mask; 2 position channels are "
                                                                     "added inside the FNO; t = every Jun–Sep day"],
            ["Transformation, normalisation", "log(1 + R) on rain; z-score per variable", "mean and std from Jun–Sep of 2001–2018 (rain, log scale: "
                                                                                            "mean 1.280, std 1.376); ERA5 not logged"],
            ["FNO size", "width 32; 3 Fourier layers; 8 × 8 modes", "Lifting 15→64→32, projection 32→64→1; hidden size 64 = 2 × width; channel MLP off"],
            ["Output", "change from yesterday", "prediction = z of rain on day t−1 + FNO output (residual)"],
            ["Models averaged", "3 (seeds 0, 1, 2)", "Best epochs 11, 9, 11; validation loss 0.512 each"],
            ["Training", "AdamW, lr 1e-3, weight decay 1e-4, batch 32", "Learning rate halved after 8 epochs without validation gain; up to 200 epochs, "
                                                                         "stop after 20 without gain"],
            ["Numbers to learn", "254,209 per model", "762,627 for the three models (complex numbers counted as 2)"],
            ["Years", "2001–18 / 2019–20 / 2021–25", "train 2,196 / validation 244 / test 610 samples"],
            ["Quantile mapping", "147 levels, fitted on 2019–20", "all land cells pooled; linear between levels; above the top level the curve is shifted, not cut"]]
    y = p.table(MX, y + 0.02, [1.5, 2.2, CW - 3.7], ["Parameter", "Value", "Note"], rows, size=7.6, bold_col0=True)

    y = p.heading(MX, y + 0.16, "5.  Loss function", 11.5)
    p.text(MX, y + 0.02, r"$L=\dfrac{\sum_{b,i,j}\,w_{b,i,j}\,m_{i,j}\,(\hat{y}_{b,i,j}-y_{b,i,j})^{2}}{\sum_{b,i,j}\,w_{b,i,j}\,m_{i,j}}$", 10.5)
    p.para(MX + 3.6, y + 0.1, CW - 3.6, "masked, weighted mean squared error on the normalised log-rain map", size=7.8, color=GREY)
    y += 0.85
    y = p.bullet(MX, y, CW, "y, y-hat, m:", "true and predicted normalised log rain for sample b at cell (i, j); m is the mask, 1 on land and 0 on sea. Sea cells "
                                            "have no rain, so they are left out of the loss completely.", size=8.0, gap=0.025)
    y = p.bullet(MX, y, CW, "w (weight):", "w = 1 + x, where x = log(1 + R) of the true rain (before normalising). Wetter cells count more: "
                                           "0 mm → 1.0, 10 mm → 3.4, 100 mm → 5.6, 300 mm → 6.7.", size=8.0, gap=0.025)
    y = p.bullet(MX, y, CW, "Why and where used:", "an ordinary MSE on log rain is dominated by the many dry and light days; the weights push the model to get wet "
                                                    "cells right, which matter most for flooding, but stay below 7 so that one cell cannot take over. The loss drives training, "
                                                    "validation and model choice; the final judgement uses the test scores in millimetres.", size=8.0)

    y = p.heading(MX, y + 0.05, "6.  Integrated or separate?  Separate.", 11.5)
    y = p.bullet(MX, y, CW, "Separate model:", "the FNO is trained alone, on rain and ERA5 weather, with the rain loss above. Its predicted rain at "
                                               "Mumbai's cells is later added as one feature column of the XGBoost flood model.", size=8.0, gap=0.025)
    y = p.bullet(MX, y, CW, "Why not integrated:", "XGBoost is made of decision trees, which cannot pass gradients back to a neural network. The two parts "
                                                    "also use different data: about 3,050 rain samples for the FNO, about 9 flood-label years for XGBoost.", size=8.0, gap=0.025)
    y = p.bullet(MX, y, CW, "Check to do later:", "XGBoost will be trained on observed rain but fed FNO-predicted rain; the predictions of the training "
                                                   "years 2001–2018 are in-sample, so the change in skill will be measured.", size=8.0)

    y = p.heading(MX, y + 0.05, "7.  Limits to keep in mind", 11.5)
    y = p.bullet(MX, y, CW, "Small data:", "about 3,000 samples and a 16 × 16 box, so the model is small and stopped early (about 10 epochs).", size=8.0, gap=0.025)
    y = p.bullet(MX, y, CW, "Coarse rain:", "only 4 IMD cells cover Mumbai, and cell averages smooth peaks (26 July 2005: 546 mm in the cell average "
                                            "against 944 mm at the gauge).", size=8.0, gap=0.025)
    y = p.bullet(MX, y, CW, "Heavy rain is still the hardest:", "the raw model finds about half of the days with 64.5 mm or more (recall 0.49), and the "
                                                                  "wettest predicted test day (20 Aug 2025) is about twice too high (328–443 mm against 146–232 mm measured).",
                 size=8.0, gap=0.025)
    y = p.bullet(MX, y, CW, "Version choice used the test years:", "17 versions were compared on 2021–2025, so the scores are slightly optimistic.", size=8.0, gap=0.025)
    p.bullet(MX, y, CW, "Only two ERA5 groups:", "wind and humidity at 850 hPa; no water-vapour column, pressure, sea-surface temperature or CAPE.", size=8.0)
    return p
def main() -> None:
    sc = load_scores()
    tmp = OUT.with_suffix(".pdf.tmp")
    pages = [page1(sc), page2(), page3(), page4()]
    with PdfPages(tmp) as pdf:
        for pg in pages:
            pdf.savefig(pg.fig)
            plt.close(pg.fig)
        info = pdf.infodict()
        info["Title"] = "FNO rainfall model: final design and results"
        info["Subject"] = "Whole-Greater-Mumbai flood susceptibility project: frozen rain model era7_windq_2001"
    try:
        os.replace(tmp, OUT)
        target = OUT
    except OSError as err:                                                       # e.g. the old copy is open in a PDF viewer
        target = OUT.with_name(f"FNO_rain_model_design_final_{time.strftime('%H%M%S')}.pdf")
        os.replace(tmp, target)
        print(f"Note: {OUT.name} could not be replaced ({err.__class__.__name__}: it may be open in a viewer). Saved as {target.name} instead.")
    print(f"Saved: {target.relative_to(ROOT).as_posix()}  ({target.stat().st_size / 1024:.0f} KB, {TOTAL} pages)")
    print("The first PDF (FNO_rain_model_design.pdf) is kept as it was.")


if __name__ == "__main__":
    main()

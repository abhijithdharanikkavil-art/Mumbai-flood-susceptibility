"""Step 15: train and test the FNO rain model (the design is in outputs/models/FNO_rain_model_design.pdf).

This is the ENGINE. The first run of it (no options) made the original results ("v1_original"). To try improved
versions without losing the old results, use script 16 (it calls this file with different options and a different --tag).
Every run with a --tag writes its OWN files (file names end in _<tag>), so earlier results are never overwritten.
If the files of a tag already exist, the run stops (add --force to redo it).

What one run does (the same steps as the PDF):
  1  read the 16 x 16 IMD rain box, 1981-2025, find the land cells (sea cells are empty)
  2  log transform           x = log(1 + R)
  3  normalise               z = (x - mean) / std   (one mean and one std, Jun-Sep days of the TRAINING years, land cells)
  4  make samples            input = z of days t-3, t-2, t-1 + land mask (4 x 16 x 16), target = z of day t, every Jun-Sep day t
                             (fix 7: optional extra channels = ERA5 weather of days t-3..t-1 and/or a season number, see --extra)
  5  split by whole years    train --train-first..--train-last | validation 2019-2020 | test 2021-2025
  6  FNO model               width, Fourier layers and modes as options (neuralop package, classic block)
  7  loss                    masked weighted MSE: sea cells ignored, weight = 1 + log(1 + R_true); AdamW; early stopping
  8  test, once, in mm       FNO vs persistence (rain of day t-1) vs climatology (train-year mean, same place, +-7 days)
  9  save                    model, predictions, tables and a 4-panel picture

Options (all optional):  --tag NAME  --epochs 200  --patience 20  --batch 32  --lr 0.001  --weight-decay 0.0001
                         --width 32  --layers 3  --modes 8  --seeds 1 (>1 = average of several models)
                         --residual (fix 4: learn only the change from yesterday)
                         --weight-power 1 (fix 5: 2 = heavy rain counts much more in the loss)
                         --extra moist,wind850,pressure,sst,cape,q850,wind10,season  (fix 7: any of these, comma separated;
                              everything except 'season' needs the ERA5 file from scripts 19 + 20)  --extra-lags 3  --rain-lags 3
                         --train-first 2001  --train-last 2018  --seed 0  --force

Files of a run (suffix _<tag>):
    outputs/models/fno_rain_best_<tag>.pt                 the best model(s) + everything needed to use them again
    data/rain/fno_rain_predictions_<tag>.nc               observed and predicted rain (mm), every Jun-Sep day, with a split tag
    outputs/tables/fno_rain_training_history_<tag>.csv    train and validation loss per epoch
    outputs/tables/fno_rain_test_metrics_<tag>.csv        RMSE, MAE, bias, correlation for the three methods
    outputs/tables/fno_rain_categorical_scores_<tag>.csv  hit rate / false alarms / CSI at 10, 35, 64.5 mm
    outputs/figures/fno_rain_evaluation_<tag>.png         loss curve, scatter, Q-Q plot, one monsoon time series
"""
from __future__ import annotations

import argparse
import copy
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import xarray as xr

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
NC = ROOT / "data" / "rain" / "imd_konkan_box.nc"
MODELS = ROOT / "outputs" / "models"
TAB = ROOT / "outputs" / "tables"
FIG = ROOT / "outputs" / "figures"
for d in (MODELS, TAB, FIG):
    d.mkdir(parents=True, exist_ok=True)

MUMBAI_CELLS = [(19.0, 72.75), (19.0, 73.0), (19.25, 72.75), (19.25, 73.0)]   # the 4 IMD cells over Mumbai (lat, lon)
THRESH = (10.0, 35.0, 64.5)                                                   # mm/day: moderate, rather heavy, IMD heavy
HIST = 3                                                                      # past days of rain used as input (original)
ERA5 = ROOT / "data" / "era5" / "era5_konkan_box.nc"                          # made by script 20 from the ERA5 download (script 19)
# Fix 7, extra inputs: group name -> variables of the ERA5 file (daily means on the same 16 x 16 box).
# 'season' is not in the file: it is the day of the monsoon season (0 on 1 June ... 1 on 30 September), no download needed.
EXTRA_GROUPS = {"moist": ["tcwv"], "wind850": ["u850", "v850"], "q850": ["q850"], "pressure": ["msl"], "sst": ["sst"],
                "cape": ["cape"], "wind10": ["u10", "v10"]}
EXTRA_VARS = ["tcwv", "u850", "v850", "q850", "msl", "sst", "cape", "u10", "v10"]


def out_paths(tag: str) -> dict:
    suf = f"_{tag}" if tag else ""
    return {"model": MODELS / f"fno_rain_best{suf}.pt",
            "pred": ROOT / "data" / "rain" / f"fno_rain_predictions{suf}.nc",
            "hist": TAB / f"fno_rain_training_history{suf}.csv",
            "met": TAB / f"fno_rain_test_metrics{suf}.csv",
            "cat": TAB / f"fno_rain_categorical_scores{suf}.csv",
            "fig": FIG / f"fno_rain_evaluation{suf}.png"}


# ---------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------
def load_box():
    if not NC.exists():
        raise SystemExit(f"Cannot find {NC}\nRun scripts\\11_prepare_rain.py first.")
    ds = xr.open_dataset(NC)
    R = ds["rain"].values.astype("float32")
    time_ = pd.DatetimeIndex(ds["time"].values)
    lat, lon = ds["lat"].values, ds["lon"].values
    ds.close()
    if R.shape[1:] != (16, 16):
        raise SystemExit(f"Expected a 16 x 16 box, got {R.shape[1:]}")
    if not (np.diff(time_.values) == np.timedelta64(1, "D")).all():
        raise SystemExit("The rain file has gaps in the daily time axis - cannot build 3-day histories.")
    return R, time_, lat, lon


def parse_extra(text):
    """'moist,wind850,season' -> (['tcwv', 'u850', 'v850'], True). Single variable names are accepted too."""
    names, season = [], False
    for tok in [t.strip() for t in (text or "").split(",") if t.strip()]:
        if tok == "season":
            season = True
        elif tok in EXTRA_GROUPS:
            names += [v for v in EXTRA_GROUPS[tok] if v not in names]
        elif tok in EXTRA_VARS:
            if tok not in names:
                names.append(tok)
        else:
            raise SystemExit(f"Unknown --extra item '{tok}'. Use: season, {', '.join(EXTRA_GROUPS)} "
                             f"or a variable name ({', '.join(EXTRA_VARS)}).")
    return names, season


def load_extra(names, time_, lat, lon):
    """Daily ERA5 fields placed on the rain time axis: dict name -> (days, 16, 16) float32, NaN where there is no value."""
    if not ERA5.exists():
        raise SystemExit(f"Cannot find {ERA5}\nDownload the ERA5 data (script 19) and merge it (script 20) first.")
    ds = xr.open_dataset(ERA5)
    missing = [n for n in names if n not in ds.data_vars]
    if missing:
        raise SystemExit(f"The ERA5 file has no variable(s) {missing}. It has: {list(ds.data_vars)}")
    if not (np.allclose(ds["lat"].values, lat, atol=1e-3) and np.allclose(ds["lon"].values, lon, atol=1e-3)):
        raise SystemExit("The ERA5 grid is not the same as the rain grid - run script 20 again.")
    out = {n: ds[n].reindex(time=time_).values.astype("float32") for n in names}
    ds.close()
    return out


def season_channel(time_):
    """Day of the monsoon season as a number: 0 on 1 June ... 1 on 30 September (a calendar value, known in advance)."""
    year = time_.year.values.astype("int64")
    jun1 = ((year - 1970).astype("datetime64[Y]").astype("datetime64[M]") + np.timedelta64(5, "M")).astype("datetime64[D]")
    d = (time_.values.astype("datetime64[D]") - jun1).astype("int64")
    return np.clip(d / 121.0, 0.0, 1.0).astype("float32")


def make_samples(z, x, finite, land, idx, power=1.0, hist=HIST, extras=(), extra_lags=3, season=None):
    """Samples for target-day indices idx. Input channels in this order (all from days BEFORE day t, so no leakage):
    z of rain on days t-hist ... t-1, the land mask, then for every extra variable its z on days t-extra_lags ... t-1,
    then the season number (if used). With the defaults this is the original 4-channel input.
    Returns inputs (N, channels, 16, 16), target (N,1,16,16), weights, mask."""
    n = len(idx)
    landf = np.broadcast_to(land.astype("float32"), (n, 16, 16))
    chans = [z[idx - k] for k in range(hist, 0, -1)] + [landf]
    for zf in extras:
        chans += [zf[idx - k] for k in range(extra_lags, 0, -1)]
    if season is not None:
        chans.append(np.broadcast_to(season[idx][:, None, None], (n, 16, 16)))
    X = np.stack(chans, axis=1).astype("float32")
    Y = z[idx][:, None].astype("float32")
    W = ((1.0 + x[idx][:, None]) ** power).astype("float32")                    # weight = (1 + log(1 + R_true)) ** power
    M = (land[None, None] & finite[idx][:, None]).astype("float32")             # land cells with a real target
    return X, Y, W, M


# ---------------------------------------------------------------------------------------------------------
# model, loss, training
# ---------------------------------------------------------------------------------------------------------
class Residual(torch.nn.Module):
    """Fix 4: the network only learns the CHANGE from yesterday: prediction = z of day t-1 + network output."""

    def __init__(self, net, hist=HIST):
        super().__init__()
        self.net = net
        self.hist = hist

    def forward(self, x):
        return self.net(x) + x[:, self.hist - 1:self.hist]                      # channel hist-1 = z of rain on day t-1


def make_model(cfg):
    from neuralop.models import FNO

    hist = cfg.get("hist", HIST)
    net = FNO(n_modes=(cfg["modes"], cfg["modes"]), hidden_channels=cfg["width"], in_channels=cfg.get("in_channels", hist + 1),
              out_channels=1, n_layers=cfg["layers"], use_channel_mlp=False)
    return Residual(net, hist) if cfg.get("residual") else net


def unwrap(model):
    """The FNO itself (inside the fix-4 wrapper if there is one): its weights are what is saved and loaded."""
    return model.net if isinstance(model, Residual) else model


def count_numbers(model):
    return sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())


def wmse(pred, y, w, m):
    wm = w * m
    return ((pred - y) ** 2 * wm).sum() / wm.sum().clamp_min(1e-8)


def run_epoch(model, X, Y, W, M, bs, opt=None, rng=None):
    """One pass over the data. With an optimiser: training. Without: validation. Returns the weighted mean loss."""
    train = opt is not None
    model.train(train)
    n = len(X)
    order = rng.permutation(n) if train else np.arange(n)
    num = den = 0.0
    for s in range(0, n, bs):
        b = order[s:s + bs]
        xb, yb, wb, mb = X[b], Y[b], W[b], M[b]
        with torch.set_grad_enabled(train):
            pred = model(xb)
            loss = wmse(pred, yb, wb, mb)
        if train:
            opt.zero_grad()
            loss.backward()
            opt.step()
        wm = wb * mb
        num += float(((pred.detach() - yb) ** 2 * wm).sum())
        den += float(wm.sum())
    return num / max(den, 1e-8)


def predict(model, X, bs=256):
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(X), bs):
            out.append(model(X[s:s + bs]))
    return torch.cat(out).numpy()[:, 0]


def train_member(seed, T, cfg, args, label):
    """Train one model (one random start) with early stopping on the validation loss."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_model(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=8)
    best, best_state, best_ep, bad = float("inf"), None, 0, 0
    hist = []
    t_start = time.time()
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, *T[0], bs=args.batch, opt=opt, rng=rng)
        va = run_epoch(model, *T[1], bs=256)
        if not np.isfinite(tr):
            raise SystemExit("Training loss became NaN - try a smaller --lr.")
        sched.step(va)
        lr_now = opt.param_groups[0]["lr"]
        hist.append({"member": seed, "epoch": ep, "train_loss": tr, "val_loss": va, "lr": lr_now})
        improved = va < best - 1e-5
        if improved:
            best, best_state, best_ep, bad = va, copy.deepcopy(unwrap(model).state_dict()), ep, 0
        else:
            bad += 1
        if ep == 1 or ep % 5 == 0 or (improved and ep < 10):
            print(f"   {label}epoch {ep:>3}  train {tr:.4f}  val {va:.4f}  lr {lr_now:.1e}  {time.time() - t0:.1f} s"
                  f"{'  <- best so far' if improved else ''}")
        if bad >= args.patience:
            print(f"   {label}stopped at epoch {ep}: no validation gain for {args.patience} epochs")
            break
    print(f"   {label}best model: epoch {best_ep}, validation loss {best:.4f}  (training took {time.time() - t_start:.0f} s)")
    return {"state": best_state, "hist": hist, "best_ep": best_ep, "best": best, "seed": seed}


# ---------------------------------------------------------------------------------------------------------
# scores
# ---------------------------------------------------------------------------------------------------------
def continuous_scores(o, p):
    o, p = o.astype("float64"), p.astype("float64")
    return {"RMSE_mm": float(np.sqrt(np.mean((p - o) ** 2))), "MAE_mm": float(np.mean(np.abs(p - o))),
            "bias_mm": float(np.mean(p - o)),
            "corr": float(np.corrcoef(o, p)[0, 1]) if o.std() > 0 and p.std() > 0 else float("nan"),
            "RMSE_log": float(np.sqrt(np.mean((np.log1p(p) - np.log1p(o)) ** 2)))}


def categorical_scores(o, p, th):
    hit = int(((o >= th) & (p >= th)).sum())
    miss = int(((o >= th) & (p < th)).sum())
    fa = int(((o < th) & (p >= th)).sum())
    pod = hit / (hit + miss) if hit + miss else float("nan")
    far = fa / (hit + fa) if hit + fa else float("nan")
    csi = hit / (hit + miss + fa) if hit + miss + fa else float("nan")
    return {"events": hit + miss, "POD": pod, "FAR": far, "CSI": csi}


def tick_axis(ax, which):
    vals = [0, 1, 5, 10, 25, 50, 100, 250]
    pos = np.log1p(vals)
    if which in ("x", "both"):
        ax.set_xticks(pos)
        ax.set_xticklabels([str(v) for v in vals])
    if which in ("y", "both"):
        ax.set_yticks(pos)
        ax.set_yticklabels([str(v) for v in vals])


# ---------------------------------------------------------------------------------------------------------
def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="name of this run; its files get _<tag> at the end of the name")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--modes", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=1, help="number of models to train and average")
    ap.add_argument("--residual", action="store_true", help="fix 4: learn only the change from yesterday's rain")
    ap.add_argument("--weight-power", type=float, default=1.0,
                    help="fix 5: loss weight = (1 + log(1+R)) ** this power; 1 = original, 2 = heavy rain counts much more")
    ap.add_argument("--extra", default="",
                    help="fix 7: extra input channels, comma separated: season, moist, wind850, q850, pressure, sst, cape, wind10 "
                         "(or single variable names). All except season need the ERA5 file made by scripts 19 and 20.")
    ap.add_argument("--extra-lags", type=int, default=3, help="past days of every extra variable used as input (1-7)")
    ap.add_argument("--rain-lags", type=int, default=3, help="past days of rain used as input (3 = original)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-first", type=int, default=2001)
    ap.add_argument("--train-last", type=int, default=2018)
    ap.add_argument("--val-first", type=int, default=2019)
    ap.add_argument("--val-last", type=int, default=2020)
    ap.add_argument("--test-first", type=int, default=2021)
    ap.add_argument("--test-last", type=int, default=2025)
    ap.add_argument("--force", action="store_true", help="redo a run whose files already exist")
    args = ap.parse_args(argv)
    hist = args.rain_lags
    if not 1 <= hist <= 10 or not 1 <= args.extra_lags <= 7:
        raise SystemExit("--rain-lags must be 1-10 and --extra-lags 1-7.")
    extra_names, use_season = parse_extra(args.extra)

    P = out_paths(args.tag)
    if P["model"].exists() and not args.force:
        print(f"The run '{args.tag or '(no tag)'}' already exists ({P['model'].name}). Nothing was changed.\n"
              "Give a new name with --tag NAME to keep both, or add --force to redo this one.")
        return

    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    # ---- 1. read ----------------------------------------------------------------------------------------
    print(f"RUN '{args.tag or 'original'}'")
    print("Step 1  read the rain box")
    R, time_, lat, lon = load_box()
    finite = np.isfinite(R)
    land = finite.mean(axis=0) >= 0.9
    Rfill = np.where(finite, R, 0.0).clip(min=0).astype("float32")
    print(f"   {len(time_)} days {time_[0].date()} to {time_[-1].date()}, box 16 x 16, land cells {int(land.sum())}, sea cells {int((~land).sum())}")

    # ---- 2-3. transform and normalise ---------------------------------------------------------------------
    year, month = time_.year.values, time_.month.values
    junsep = (month >= 6) & (month <= 9)
    x = np.log1p(Rfill)
    train_days = junsep & (year >= args.train_first) & (year <= args.train_last)
    if train_days.sum() == 0:
        raise SystemExit("No training days found - check --train-first / --train-last.")
    vals = x[train_days][:, land]
    mu, sd = float(vals.mean()), float(vals.std())
    z = ((x - mu) / sd).astype("float32")
    z[:, ~land] = 0.0
    print(f"Step 2  log(1 + R); Step 3  normalise with mean {mu:.3f} and std {sd:.3f} "
          f"(Jun-Sep days {args.train_first}-{args.train_last}, land cells only)")

    # ---- 3b. extra inputs (fix 7): ERA5 fields, normalised like the rain, from the training years only -------------------------
    extras, extra_stats, day_ok = [], {}, {}
    if extra_names:
        raw = load_extra(extra_names, time_, lat, lon)
        for n in extra_names:
            a = raw[n]
            v_tr = a[train_days]
            v_tr = v_tr[np.isfinite(v_tr)]
            if v_tr.size == 0:
                raise SystemExit(f"ERA5 variable '{n}' has no values in the training years {args.train_first}-{args.train_last}. "
                                 f"Use --train-first with a year the ERA5 file covers.")
            m_e, s_e = float(v_tr.mean()), float(v_tr.std())
            extras.append(np.where(np.isfinite(a), (a - m_e) / max(s_e, 1e-6), 0.0).astype("float32"))   # missing (sst over land) = 0
            extra_stats[n] = (m_e, s_e)
            day_ok[n] = np.isfinite(a).any(axis=(1, 2))
            print(f"Step 3b extra input '{n}': mean {m_e:.4g}, std {s_e:.4g} (Jun-Sep, training years)")
    season = season_channel(time_) if use_season else None
    if use_season:
        print("Step 3b extra input 'season': day of the monsoon season, 0 on 1 June to 1 on 30 September")

    # ---- 4-5. samples and split -----------------------------------------------------------------------------
    idx_all = np.where(junsep & (year >= args.train_first) & (year <= args.test_last))[0]
    idx_all = idx_all[idx_all >= max(hist, args.extra_lags if extras else 0)]
    for n in extra_names:                                                       # every day the inputs reach back to must have ERA5 data
        need = np.unique(np.concatenate([idx_all - k for k in range(1, args.extra_lags + 1)]))
        bad = need[~day_ok[n][need]]
        if len(bad):
            yrs = sorted({int(y_) for y_ in year[bad]})
            raise SystemExit(f"ERA5 variable '{n}' has no data for {len(bad)} needed days (years {yrs[:8]}{'...' if len(yrs) > 8 else ''}).\n"
                             f"Download those years (script 19 --first .. --last ..) and run script 20 again, "
                             f"or use --train-first {max(yrs) + 1}.")
    X, Y, W, M = make_samples(z, x, finite, land, idx_all, args.weight_power, hist=hist, extras=extras,
                              extra_lags=args.extra_lags, season=season)
    yr_all = year[idx_all]
    split = np.full(len(idx_all), -1)
    split[(yr_all >= args.train_first) & (yr_all <= args.train_last)] = 0
    split[(yr_all >= args.val_first) & (yr_all <= args.val_last)] = 1
    split[(yr_all >= args.test_first) & (yr_all <= args.test_last)] = 2
    names = {0: "train", 1: "validation", 2: "test"}
    desc = f"{hist} past days of rain + land mask"
    if extras:
        desc += f" + {len(extras)} ERA5 variable(s) ({', '.join(extra_names)}) x {args.extra_lags} past days"
    if use_season:
        desc += " + season number"
    print(f"Step 4  samples = {desc} -> rain of day t (every Jun-Sep day); {X.shape[1]} input channels")
    print("Step 5  split by whole years")
    for k in (0, 1, 2):
        yy = yr_all[split == k]
        if len(yy):
            print(f"   {names[k]:<10} {int(yy.min())}-{int(yy.max())}  {len(yy)} samples")
        else:
            print(f"   {names[k]:<10} no samples")
    if (split == 0).sum() == 0 or (split == 1).sum() == 0:
        raise SystemExit("Need training and validation samples - check the year options.")
    T = {k: [torch.from_numpy(a[split == k]) for a in (X, Y, W, M)] for k in (0, 1, 2)}

    # ---- 6-7. model and training ------------------------------------------------------------------------------
    cfg = {"width": args.width, "layers": args.layers, "modes": args.modes, "residual": bool(args.residual),
           "hist": hist, "in_channels": int(X.shape[1])}
    n_real = count_numbers(make_model(cfg))
    print(f"Step 6  FNO: width {args.width}, {args.layers} Fourier layers, {args.modes} x {args.modes} modes, "
          f"{n_real:,} numbers to learn (complex = 2 numbers); {args.seeds} model(s) to train")
    if args.residual:
        print("        fix 4 ON: the network learns only the change from yesterday (prediction = yesterday + network)")
    print(f"Step 7  training: masked weighted MSE with weight (1 + log(1+R)) ** {args.weight_power:g}, AdamW lr {args.lr:g} "
          f"weight decay {args.weight_decay:g}, batch {args.batch}, up to {args.epochs} epochs, "
          f"early stop after {args.patience} epochs without validation gain")
    members = []
    t_all = time.time()
    for k in range(args.seeds):
        label = f"[model {k + 1}/{args.seeds}] " if args.seeds > 1 else ""
        members.append(train_member(args.seed + k, T, cfg, args, label))
    print(f"   all training took {time.time() - t_all:.0f} s")
    hist_df = pd.concat([pd.DataFrame(m["hist"]) for m in members], ignore_index=True)
    hist_df.to_csv(P["hist"], index=False)

    # ---- 8. predictions in mm and baselines ----------------------------------------------------------------
    print("Step 8  predictions in mm, and the two baselines")
    Xt = torch.from_numpy(X)
    model = make_model(cfg)
    zps = []
    for m in members:
        unwrap(model).load_state_dict(m["state"])
        zps.append(predict(model, Xt))
    zp = np.mean(zps, axis=0)                                                 # average of the models (normalised log rain)

    def to_mm(zv):
        return np.expm1(np.clip(zv * sd + mu, 0, None)).astype("float32")

    fno_mm = to_mm(zp)
    obs_mm = Rfill[idx_all]
    persist_mm = Rfill[idx_all - 1]
    doy = time_.dayofyear.values
    tr_all_days = (year >= args.train_first) & (year <= args.train_last)
    sums = np.zeros((368, 16, 16))
    cnts = np.zeros((368, 16, 16))
    for d in range(1, 367):
        sel = tr_all_days & (doy == d)
        if sel.any():
            sums[d] = np.nansum(R[sel], axis=0)
            cnts[d] = np.isfinite(R[sel]).sum(axis=0)
    clim_mm = np.zeros_like(obs_mm)
    for d in np.unique(doy[idx_all]):
        lo, hi = max(1, d - 7), min(366, d + 7)
        s, c = sums[lo:hi + 1].sum(axis=0), cnts[lo:hi + 1].sum(axis=0)
        clim_mm[doy[idx_all] == d] = (s / np.maximum(c, 1)).astype("float32")
    for a in (fno_mm, persist_mm, clim_mm):
        a[:, ~land] = 0.0

    mi = [int(np.abs(lat - la).argmin()) for la, lo in MUMBAI_CELLS]
    mj = [int(np.abs(lon - lo).argmin()) for la, lo in MUMBAI_CELLS]
    mum = np.zeros((16, 16), bool)
    mum[mi, mj] = True

    if args.seeds > 1:
        v = split == 1
        ens_val = float(wmse(torch.from_numpy(zp[v])[:, None], T[1][1], T[1][2], T[1][3]))
        single = ", ".join("%.4f" % m["best"] for m in members)
        print(f"   validation loss: average of the {args.seeds} models {ens_val:.4f}  (single models: {single})")

    te = split == 2
    if te.sum() == 0:
        print("   (no test samples in this rain file - scores skipped)")
    else:
        valid = (land[None] & finite[idx_all])[te]                              # (Ntest,16,16)
        regions = {"all land cells": valid, "Mumbai 4 cells": valid & mum[None]}
        methods = {"persistence": persist_mm[te], "climatology": clim_mm[te], "FNO": fno_mm[te]}
        o_te = obs_mm[te]
        if args.seeds > 1:
            print("   single models on the test years (RMSE mm: all land cells / Mumbai 4 cells):")
            for k, zk in enumerate(zps):
                pk = to_mm(zk)[te]
                pk[:, ~land] = 0.0
                a = continuous_scores(o_te[regions["all land cells"]], pk[regions["all land cells"]])["RMSE_mm"]
                b = continuous_scores(o_te[regions["Mumbai 4 cells"]], pk[regions["Mumbai 4 cells"]])["RMSE_mm"]
                print(f"      model {k + 1}: best epoch {members[k]['best_ep']}, {a:.2f} / {b:.2f}")
        rows, crow = [], []
        for rname, rmask in regions.items():
            for mname, pm in methods.items():
                r = {"region": rname, "method": mname}
                r.update(continuous_scores(o_te[rmask], pm[rmask]))
                rows.append(r)
                for th in THRESH:
                    c = {"region": rname, "method": mname, "threshold_mm": th}
                    c.update(categorical_scores(o_te[rmask], pm[rmask], th))
                    crow.append(c)
        met = pd.DataFrame(rows)
        cat = pd.DataFrame(crow)
        met.to_csv(P["met"], index=False)
        cat.to_csv(P["cat"], index=False)
        print(f"\nTEST RESULTS, {args.test_first}-{args.test_last} ({int(te.sum())} days; used once, never for tuning)  run '{args.tag or 'original'}'")
        print("   RMSE, MAE, bias in mm/day (bias = predicted minus observed); RMSE_log = error on the log(1+R) scale")
        print(met.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print("\n   Hit rate (POD), false-alarm ratio (FAR) and CSI for days at or above each threshold")
        print(cat.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # ---- 9. save --------------------------------------------------------------------------------------------
    print("\nStep 9  save")
    torch.save({"state_dicts": [m["state"] for m in members], "config": cfg, "mu": mu, "sd": sd, "land": land,
                "lat": lat, "lon": lon, "hist": hist, "extra": extra_names, "season": use_season,
                "extra_lags": args.extra_lags, "extra_stats": extra_stats, "train_years": (args.train_first, args.train_last),
                "val_years": (args.val_first, args.val_last), "test_years": (args.test_first, args.test_last),
                "best_epochs": [m["best_ep"] for m in members], "best_val_losses": [m["best"] for m in members],
                "seeds": [m["seed"] for m in members], "args": vars(args)},
               P["model"])
    nan_sea = np.where(land[None], 1.0, np.nan).astype("float32")
    out = xr.Dataset(
        {"obs_mm": (("time", "lat", "lon"), obs_mm * nan_sea), "fno_mm": (("time", "lat", "lon"), fno_mm * nan_sea),
         "persistence_mm": (("time", "lat", "lon"), persist_mm * nan_sea),
         "climatology_mm": (("time", "lat", "lon"), clim_mm * nan_sea),
         "split": (("time",), split.astype("int8"))},
        coords={"time": time_[idx_all], "lat": lat, "lon": lon})
    out["split"].attrs = {"meaning": "0 = train, 1 = validation, 2 = test, -1 = not used"}
    out.attrs = {"note": "FNO rain model; predictions for training years are in-sample, only split 2 is a fair test"}
    out.to_netcdf(P["pred"])
    print(f"   {P['model'].relative_to(ROOT)}")
    print(f"   {P['pred'].relative_to(ROOT)}")
    print(f"   {P['hist'].relative_to(ROOT)}, {P['met'].name}, {P['cat'].name}")

    # ---- picture --------------------------------------------------------------------------------------------
    fig, axs = plt.subplots(2, 2, figsize=(13, 10))
    ax = axs[0, 0]
    for m in members:
        h = pd.DataFrame(m["hist"])
        ax.plot(h.epoch, h.train_loss, color="#534AB7", lw=1, alpha=0.8)
        ax.plot(h.epoch, h.val_loss, color="#D85A30", lw=1, alpha=0.8)
        ax.axvline(m["best_ep"], color="grey", ls="--", lw=0.6)
    ax.plot([], [], color="#534AB7", label="training")
    ax.plot([], [], color="#D85A30", label="validation")
    ax.set_xlabel("epoch")
    ax.set_ylabel("masked weighted MSE (normalised log rain)")
    ax.set_title(f"Loss curve, run '{args.tag or 'original'}' (dashed = best epoch)")
    ax.legend()
    ax.grid(alpha=0.3)
    if te.sum():
        v = (land[None] & finite[idx_all])[te]
        o_all = o_te[v]
        ax = axs[0, 1]
        sel = rng.choice(len(o_all), size=min(20000, len(o_all)), replace=False)
        ax.scatter(np.log1p(o_all[sel]), np.log1p(methods["FNO"][v][sel]), s=4, alpha=0.25, color="#534AB7", label="FNO, all land cells")
        vm = v & mum[None]
        ax.scatter(np.log1p(o_te[vm]), np.log1p(methods["FNO"][vm]), s=6, alpha=0.5, color="#D85A30", label="FNO, Mumbai 4 cells")
        lim = np.log1p(max(o_all.max(), 100) * 1.05)
        ax.plot([0, lim], [0, lim], color="k", lw=0.8)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        tick_axis(ax, "both")
        ax.set_xlabel("observed rain (mm/day)")
        ax.set_ylabel("FNO rain (mm/day)")
        ax.set_title("Test years: predicted against observed")
        ax.legend(loc="upper left")
        ax.grid(alpha=0.3)

        ax = axs[1, 0]
        q = np.r_[np.linspace(0.05, 0.95, 19), 0.97, 0.98, 0.99, 0.995, 0.999]
        qo = np.quantile(o_all, q)
        for mname, col in (("FNO", "#534AB7"), ("persistence", "#888888"), ("climatology", "#1D9E75")):
            ax.plot(np.log1p(qo), np.log1p(np.quantile(methods[mname][v], q)), "o-", ms=3, color=col, label=mname)
        lim = np.log1p(max(qo.max(), 60) * 1.1)
        ax.plot([0, lim], [0, lim], color="k", lw=0.8)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        tick_axis(ax, "both")
        ax.set_xlabel("observed quantile (mm/day)")
        ax.set_ylabel("predicted quantile (mm/day)")
        ax.set_title("Q-Q plot, all land cells (below the line = rain under-predicted)")
        ax.text(0.98, 0.03, "persistence is on the line by construction\n(its values are yesterday's observed rain)",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="#555555")
        ax.legend(loc="upper left")
        ax.grid(alpha=0.3)

        ax = axs[1, 1]
        t_te = time_[idx_all][te]
        mean_obs = o_te[:, mi, mj].mean(axis=1)
        yrs = np.unique(t_te.year)
        totals = {y_: mean_obs[t_te.year == y_].sum() for y_ in yrs}
        wy = max(totals, key=totals.get)
        s = t_te.year == wy
        ax.bar(t_te[s], mean_obs[s], width=1.0, color="#B3B3B3", label="observed")
        ax.plot(t_te[s], methods["FNO"][:, mi, mj].mean(axis=1)[s], color="#534AB7", lw=1.4, label="FNO")
        ax.plot(t_te[s], methods["persistence"][:, mi, mj].mean(axis=1)[s], color="#D85A30", lw=0.8, alpha=0.8, label="persistence")
        ax.set_ylabel("rain (mm/day), mean of the 4 Mumbai cells")
        ax.set_title(f"Wettest test monsoon at Mumbai: {wy} (Jun-Sep)")
        ax.legend()
        ax.grid(alpha=0.3)
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(P["fig"], dpi=130)
    plt.close(fig)
    print(f"   {P['fig'].relative_to(ROOT)}")
    print(f"\nRun '{args.tag or 'original'}' done.")


if __name__ == "__main__":
    main()

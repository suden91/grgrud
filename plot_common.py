#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""plot_common.py — shared utilities for the paper figures.

Every plot script pulls its style, colours, and bootstrap from this module, so a
style change is made in this one place.

Design principles
-----------------
1. Labels/legends are all in English, so figures are consistent regardless of the
   manuscript body language.
2. Save as vector PDF. figsize matches the text width (\textwidth ~= 6.27in) and
   the font is fixed at 9pt, so \includegraphics[width=\textwidth]{...} in LaTeX
   matches the body font size without scaling. (a .png --out extension saves a
   raster instead.)
3. Dual encoding by colour + line style, so the models stay distinguishable
   in black-and-white print and under colour-vision deficiency. Only the proposed
   model is solid and bold, drawing the eye to GR-GRU-D (key grgrud_markov).
4. All bootstraps are cluster resamples — v2.1 (F6): the cluster is the PATIENT
   (cluster ids from folds/groups/cluster_<split>.parquet via cluster_map.py).
   This must match how the table CIs are computed (timepoints within a patient
   are not independent), so per-timepoint
   resampling is never used.

Depends on: numpy, pandas, pyarrow, matplotlib
"""
from __future__ import annotations

import sys
from typing import Dict, Iterable, Sequence

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =====================================================================
# 1. Model registry — single source of truth for paper labels and order.
#    Display order: see MODEL_ORDER (v2 keys).
# =====================================================================
# Keys follow model_registry.py. The proposed model (paper's GR-GRU-D) is the key
# grgrud_markov. Order: baselines -> controls -> proposed.
MODEL_ORDER = ["grud", "grud_fc", "grgrud_static", "grgrud_markov", "cwlstm",
               "grud_platt", "grud_ts", "grgrud_markov_platt", "grgrud_markov_ts"]

DISPLAY = {
    "grud": "GRU-D",
    "grud_fc": "GRU-D-FC",
    "grgrud_markov": "GR-GRU-D",          # proposed (Markov transition)
    "grgrud_static": "Static-prior",
    "cwlstm": "CW-LSTM",
    "grud_platt": "GRU-D + Platt",
    "grud_ts": "GRU-D + TS",
    "grgrud_markov_platt": "GR-GRU-D + Platt",
    "grgrud_markov_ts": "GR-GRU-D + TS",
}

# Proposed model: the only solid + bold line (deep red). Colour + line style
# dual encoding keeps arms distinguishable in greyscale / for CVD readers.
COLORS = {
    "grud": "#4C72B0",           # blue
    "grud_fc": "#64B5CD",        # light blue (deterministic control)
    "grgrud_markov": "#C44E52",  # red (proposed)
    "grgrud_static": "#8172B2",  # purple (optional arm)
    "cwlstm": "#55A868",         # green
    "grud_platt": "#8C564B",     # brown
    "grud_ts": "#17BECF",
    "grgrud_markov_platt": "#E377C2",
    "grgrud_markov_ts": "#BCBD22",
}
LINESTYLES = {
    "grud": (0, (5, 2)),
    "grud_fc": (0, (2, 1)),
    "grgrud_markov": "solid",
    "grgrud_static": (0, (3, 1, 1, 1, 1, 1)),
    "cwlstm": (0, (1, 1.6)),
    "grud_platt": (0, (6, 2, 1, 2)),
    "grud_ts": (0, (6, 2, 1, 2)),
    "grgrud_markov_platt": (0, (8, 2)),
    "grgrud_markov_ts": (0, (8, 2)),
}
LINEWIDTHS = {k: 1.6 for k in MODEL_ORDER}
LINEWIDTHS["grgrud_markov"] = 2.3
MARKERS = {"grud": "s", "grud_fc": "v", "grgrud_markov": "o", "grgrud_static": "p", "cwlstm": "^", "grud_platt": "P", "grud_ts": "X",
           "grgrud_markov_platt": "*", "grgrud_markov_ts": "h"}

# export_timepoint_predictions.py saves the valid-label mask as 'y_valid'. Older
# scripts/docs used 'valid', so accept both.
VALID_COLS = ("y_valid", "valid")


def style_of(key: str) -> dict:
    """Style dict ready to splat into plot()."""
    return dict(
        color=COLORS.get(key, "0.3"),
        linestyle=LINESTYLES.get(key, "solid"),
        linewidth=LINEWIDTHS.get(key, 1.6),
        label=DISPLAY.get(key, key),
    )


def ordered(keys: Iterable[str]) -> list:
    """Sort input keys into paper order (keys not in the registry keep their
    original order at the end)."""
    keys = list(keys)
    known = [k for k in MODEL_ORDER if k in keys]
    unknown = [k for k in keys if k not in MODEL_ORDER]
    return known + unknown


# =====================================================================
# 2. Figure style — sized to the text width
# =====================================================================
TEXTWIDTH_IN = 6.27   # LaTeX \textwidth (a4, margin=1in)
COLWIDTH_IN = 3.05    # one panel width in a two-column layout

RC = {
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "figure.dpi": 120,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,   # embed TrueType fonts (often a journal requirement)
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
}


def apply_style() -> None:
    """Call on the first line of each plot script's main()."""
    plt.rcParams.update(RC)


def save(fig, out: str) -> None:
    """Save by extension (.pdf recommended). dpi is ignored for vector output."""
    fig.savefig(out)
    print(f"[saved] {out}")
    plt.close(fig)


# =====================================================================
# 3. CLI helpers
# =====================================================================
def parse_kv(items: Sequence[str], flag: str) -> Dict[str, object]:
    """['key=path', ...] -> {'key': 'path', ...} (order preserved).

    A comma-separated value ('key=p1,p2,...') is a SEED SET and is parsed to a
    list of paths; a single path stays a plain string (unchanged behaviour)."""
    out: Dict[str, object] = {}
    for it in items:
        if "=" not in it:
            sys.exit(f"{flag} format error: '{it}' (expected key=path[,path2,...])")
        k, v = it.split("=", 1)
        k = k.strip()
        if k not in DISPLAY:
            print(f"[warn] unknown model key '{k}' (known: {list(DISPLAY)})")
        paths = [s.strip() for s in v.split(",") if s.strip()]
        if not paths:
            sys.exit(f"{flag} format error: '{it}' (empty path)")
        out[k] = paths[0] if len(paths) == 1 else paths
    return out


def as_path_list(pathspec) -> list:
    """parse_kv value -> list of paths (str -> [str]; list stays a list)."""
    return [pathspec] if isinstance(pathspec, str) else list(pathspec)


def load_preds(path: str, columns: Sequence[str], meta: pd.DataFrame | None = None) -> pd.DataFrame:
    """Read only the required columns from a prediction parquet.

    Opening 5.4M x 78 whole would strain a laptop's memory, so read named columns
    only. When meta (per-stay y_stay/event_grid etc.) is given, join it on stay_id.
    When a valid-label mask column exists, keep only those timepoints.
    export_timepoint_predictions.py saves it as 'y_valid', so accept both names.
    """
    import pyarrow.parquet as pq  # lazy: needed only when reading parquet

    avail = set(pq.ParquetFile(path).schema.names)
    vcol = next((c for c in VALID_COLS if c in avail), None)
    want = [c for c in list(columns) + ([vcol] if vcol else []) if c in avail]
    missing = [c for c in columns if c not in avail and (meta is None or c not in meta.columns)]
    if missing:
        sys.exit(f"{path}: required column(s) missing {missing} (have: {sorted(avail)})")
    df = pd.read_parquet(path, columns=want)
    if vcol is not None:
        n0 = len(df)
        df = df[df[vcol] == 1].drop(columns=[vcol])
        print(f"[load] {path}: {n0:,} -> {len(df):,} rows (filtered by {vcol}==1)")
    else:
        print(f"[load] {path}: {len(df):,} rows (no valid-mask column; using all)")
    if meta is not None:
        need = [c for c in columns if c not in df.columns]
        if need:
            df = df.merge(meta[["stay_id"] + need].drop_duplicates("stay_id"),
                          on="stay_id", how="left")
            df = df.dropna(subset=need)
    return df


def load_pred_set(pathspec, columns: Sequence[str], meta: pd.DataFrame | None = None):
    """Seed-set version of load_preds -> (df, p_cols).

    pathspec is a parse_kv value (str or list of paths). The returned frame has
    the requested non-'p' columns plus p_s0..p_s{k-1}; row order is the FIRST
    file's order, so a single-path input reproduces load_preds exactly (with
    'p' renamed to 'p_s0'). Additional seeds are aligned on (stay_id, grid) and
    y must match EXACTLY across seeds — a mismatch means the split moved
    between seed runs, so we abort instead of averaging incomparable curves.
    """
    paths = as_path_list(pathspec)
    if len(paths) == 1:
        df = load_preds(paths[0], list(columns), meta)
        return df.rename(columns={"p": "p_s0"}), ["p_s0"]
    # multi-seed: alignment keys are required regardless of the caller's columns
    need = list(dict.fromkeys(list(columns) + ["stay_id", "grid", "y"]))
    df = load_preds(paths[0], need, meta).rename(columns={"p": "p_s0"})
    for i, path in enumerate(paths[1:], start=1):
        d = load_preds(path, ["stay_id", "grid", "y", "p"]).rename(
            columns={"p": f"p_s{i}", "y": "_y_i"})
        n0 = len(df)
        df = df.merge(d, on=["stay_id", "grid"], how="inner", validate="1:1")
        if not (len(df) == n0 == len(d)):
            sys.exit(
                f"seed-set (stay_id, grid) key mismatch: {paths[0]} has {n0:,} "
                f"valid rows, {path} has {len(d):,}, aligned {len(df):,} — the "
                "seed runs did not score the same external set."
            )
        if not np.array_equal(df["y"].to_numpy(), df["_y_i"].to_numpy()):
            sys.exit(
                f"y differs between seeds ({paths[0]} vs {path}) — the split "
                "moved between seed runs; refusing to aggregate."
            )
        df = df.drop(columns=["_y_i"])
    return df, [f"p_s{i}" for i in range(len(paths))]


# =====================================================================
# 4. Cluster bootstrap (v2.1: clusters = patients)
#    Same procedure as the table CIs: draw N clusters with replacement and
#    include all timepoints of the drawn clusters together. Pass PER-ROW
#    CLUSTER IDS (cluster_map.cluster_ids); passing stay ids resamples stays.
# =====================================================================
def stay_index_map(stay_ids: np.ndarray) -> np.ndarray:
    """Per-cluster row-index arrays (object array), reused across bootstrap
    iterations. `stay_ids` = per-row cluster ids (the name is kept for
    backward compatibility)."""
    order = np.argsort(stay_ids, kind="stable")
    sorted_ids = stay_ids[order]
    _, starts = np.unique(sorted_ids, return_index=True)
    groups = np.split(order, starts[1:])
    out = np.empty(len(groups), dtype=object)
    for i, g in enumerate(groups):
        out[i] = g
    return out


def cluster_bootstrap_metric(y: np.ndarray, p: np.ndarray, stay_ids: np.ndarray,
                             fn, n_boot: int = 1000, seed: int = 42) -> np.ndarray:
    """Compute fn(y_b, p_b) -> scalar over n_boot cluster resamples
    (stay_ids = per-row cluster ids).

    Returns an (n_boot,) array. Samples with zero positives (or zero negatives)
    are left as NaN.
    """
    idx_by_stay = stay_index_map(np.asarray(stay_ids))
    n = len(idx_by_stay)
    rng = np.random.RandomState(seed)
    out = np.full(n_boot, np.nan, dtype=float)
    for b in range(n_boot):
        pick = rng.randint(0, n, size=n)
        rows = np.concatenate(idx_by_stay[pick])
        y_b, p_b = y[rows], p[rows]
        s = y_b.sum()
        if s == 0 or s == len(y_b):
            continue
        out[b] = float(fn(y_b, p_b))
    return out


def cluster_bootstrap_curve(y: np.ndarray, p: np.ndarray, stay_ids: np.ndarray,
                            curve_fn, grid: np.ndarray,
                            n_boot: int = 200, seed: int = 42,
                            lo_pct: float = 2.5, hi_pct: float = 97.5):
    """Pointwise CI band for a curve (PR/ROC).

    curve_fn(y_b, p_b, grid) -> array the same length as grid (e.g. precision at
    each recall grid point). Curves are expensive per iteration, so n_boot
    defaults to 200 (enough for a stable band).
    """
    idx_by_stay = stay_index_map(np.asarray(stay_ids))
    n = len(idx_by_stay)
    rng = np.random.RandomState(seed)
    boot = np.full((n_boot, len(grid)), np.nan, dtype=float)
    for b in range(n_boot):
        pick = rng.randint(0, n, size=n)
        rows = np.concatenate(idx_by_stay[pick])
        y_b, p_b = y[rows], p[rows]
        if y_b.sum() == 0:
            continue
        boot[b] = curve_fn(y_b, p_b, grid)
    lo = np.nanpercentile(boot, lo_pct, axis=0)
    hi = np.nanpercentile(boot, hi_pct, axis=0)
    return lo, hi


def cluster_bootstrap_curve_seedmean(y: np.ndarray, P: np.ndarray, stay_ids: np.ndarray,
                                     curve_fn, grid: np.ndarray,
                                     n_boot: int = 200, seed: int = 42,
                                     lo_pct: float = 2.5, hi_pct: float = 97.5):
    """Pointwise CI band for a SEED-SET curve (P is an (n, k) matrix).

    Same cluster resampling (and RNG stream) as cluster_bootstrap_curve, but
    each replicate hands curve_fn the resampled (n_b, k) matrix, and curve_fn
    must return the seed-mean curve — "per-resample per-seed curve, then mean"
    (NOT a curve of seed-averaged probabilities). With k=1 and a curve_fn that
    reduces to the single-seed computation, the band is identical to
    cluster_bootstrap_curve's.
    """
    idx_by_stay = stay_index_map(np.asarray(stay_ids))
    n = len(idx_by_stay)
    rng = np.random.RandomState(seed)
    boot = np.full((n_boot, len(grid)), np.nan, dtype=float)
    for b in range(n_boot):
        pick = rng.randint(0, n, size=n)
        rows = np.concatenate(idx_by_stay[pick])
        y_b, P_b = y[rows], P[rows]
        if y_b.sum() == 0:
            continue
        boot[b] = curve_fn(y_b, P_b, grid)
    lo = np.nanpercentile(boot, lo_pct, axis=0)
    hi = np.nanpercentile(boot, hi_pct, axis=0)
    return lo, hi


def nanmean_curves(curves: Sequence[np.ndarray]) -> np.ndarray:
    """Elementwise seed mean of per-seed curves, ignoring NaN positions (a bin
    empty for one seed does not blank the mean); all-NaN positions stay NaN."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(np.stack(list(curves), axis=0), axis=0)


# =====================================================================
# 5. Panel labels (a), (b) ...
# =====================================================================
def panel_title(ax, label: str, text: str = "") -> None:
    """Prefix a panel title with (a), (b). The label sits inside the axes, so it
    never overlaps anything.

        panel_title(ax, "(a)", "False-alarm burden")  ->  "(a) False-alarm burden"
    """
    title = f"{label} {text}".strip()
    ax.set_title(title, loc="left", pad=6)


def panel_label(ax, text: str, dx: float = -0.17, dy: float = 1.16) -> None:
    """(legacy) Float (a),(b) outside the axes. New code uses panel_title."""
    ax.text(dx, dy, text, transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="top", ha="left")

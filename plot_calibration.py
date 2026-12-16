#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""plot_calibration.py — Figure: reliability diagram (calibration curve) on the external test set.

The main table reports AUROC / AUPRC / Brier as scalars. Brier bundles
discrimination and calibration together, so to show directly that "generative
regularization improved calibration while preserving discrimination" we plot the
*shape* of calibration. Calibration slope/intercept are just two coefficients that
approximate this curve by a single straight line on the logit axis, and cannot
capture the nonlinear departure in the low-probability region (= the mechanism
central to this paper). Hence we plot the curve.

How to read it
--------------
  - The diagonal is perfect calibration. A curve *below* the diagonal
    (predicted > observed) means risk over-estimation.
  - The timepoint positive rate is around 2%, so predicted probabilities cluster
    near 0. Equal-width bins leave most bins empty and waste resolution, so we use
    quantile (equal-frequency) bins. Each bin holds the same number of timepoints;
    x is the bin's mean predicted probability and y is the bin's actual event rate.
  - The figure is a single panel over the full probability range, matching the
    reliability diagram reported in the paper.

Scalar summary (ECE)
  The legend shows the sample-weighted expected calibration error
  ECE = Σ_b (n_b/N)|mean_pred_b − obs_rate_b|, which can be moved into a single
  table cell. (Bins are the same quantile bins as the curve.)

Confidence band: the same cluster bootstrap as the main table — v2.1 (F6)
patients via --cluster_map (folds/groups/cluster_<split>.parquet). Bin edges
are fixed on the full sample; each resample recomputes only the observed event rate
inside those fixed bins to draw a pointwise band (same idea as fixing the
recall/FPR grid for PR/ROC curves).

Input: the per-timepoint prediction parquet produced by export_timepoint_predictions.py
       required columns: stay_id, y, p   (if y_valid exists, only valid timepoints are used)

Example:
  python plot_calibration.py \
      --pred grud=artifacts_v2/preds/external/preds_grud_s1.parquet \
      --pred grgrud_markov=artifacts_v2/preds/external/preds_grgrud_markov_s1.parquet \
      --pred cwlstm=artifacts_v2/preds/external/preds_cwlstm_s1.parquet \
      --n_bins 20 --n_boot 2000 --out figs/fig_calibration.pdf

Output geometry: a single square panel drawn at its final print size, so it should
  be included in LaTeX at 1:1 (no width override).

Cost note: at 8.9M timepoints the band bootstrap is dominated by the per-resample
  concat of stay indices.
  - curve only, no band: --n_boot 0 (seconds)
  - band: --n_boot 2000 is the reported setting (roughly tens of minutes per model);
    --n_boot 200 is already visually sufficient if you only need a quick look.
"""
from __future__ import annotations

import argparse

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import brier_score_loss

import cluster_map as cm
import plot_common as pc

# Final print size of the single reliability panel (inches, square). Roughly half
# the LaTeX \textwidth, so the figure is included at 1:1 without rescaling and its
# tick/label font sizes match the body text.
PANEL_IN = 3.3


# ---------------------------------------------------------------------
# Observed event rate / mean predicted probability over fixed bin edges
#   edges: ascending edges of length nbins+1 (fixed on the full-sample quantiles)
# ---------------------------------------------------------------------
def _bin_index(p: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bin index (0..nbins-1) for each predicted probability. Out-of-range values
    are clipped into the end bins."""
    idx = np.searchsorted(edges, p, side="right") - 1
    return np.clip(idx, 0, len(edges) - 2)


def observed_rate_in_bins(y: np.ndarray, p: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Observed event rate inside fixed bins (empty bins = NaN). Length = nbins."""
    idx = _bin_index(p, edges)
    nb = len(edges) - 1
    sums = np.bincount(idx, weights=y, minlength=nb).astype(float)
    cnts = np.bincount(idx, minlength=nb).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        obs = np.where(cnts > 0, sums / cnts, np.nan)
    return obs


def bin_summary(y: np.ndarray, p: np.ndarray, edges: np.ndarray):
    """Full-sample bin summary: (mean_pred, obs_rate, count). Length = nbins."""
    idx = _bin_index(p, edges)
    nb = len(edges) - 1
    cnts = np.bincount(idx, minlength=nb).astype(float)
    psum = np.bincount(idx, weights=p, minlength=nb).astype(float)
    ysum = np.bincount(idx, weights=y, minlength=nb).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_pred = np.where(cnts > 0, psum / cnts, np.nan)
        obs_rate = np.where(cnts > 0, ysum / cnts, np.nan)
    return mean_pred, obs_rate, cnts


def quantile_edges(p: np.ndarray, n_bins: int) -> np.ndarray:
    """Equal-frequency bin edges. Tied edges collapse, so the effective bin count
    may drop."""
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(p, qs)
    edges = np.unique(edges)                      # drop tied edges
    edges[0] = min(edges[0], 0.0)                 # include 0
    edges[-1] = np.nextafter(edges[-1], np.inf)   # include the right end (searchsorted 'right')
    return edges


def expected_calibration_error(mean_pred, obs_rate, count) -> float:
    """Sample-weighted ECE = Σ_b (n_b/N)|mean_pred_b − obs_rate_b| (empty bins excluded)."""
    m = count > 0
    w = count[m] / count[m].sum()
    return float(np.sum(w * np.abs(mean_pred[m] - obs_rate[m])))


# ---------------------------------------------------------------------
# Per-model computation
# ---------------------------------------------------------------------
def compute(preds: dict, keys: list, n_bins: int, n_boot: int, seed: int,
            cmap=None) -> dict:
    """Per-model reliability curve. A seed-set input (key=p1,p2,...) draws the
    seed MEAN of the per-seed curves (bin edges fixed per seed on that seed's
    full sample; quantile bins align bin-wise across seeds), and the band uses
    the same cluster (patient) bootstrap with the per-resample seed-mean curve. A
    single-path input reproduces the previous single-seed output exactly."""
    out = {}
    for key in keys:
        df, p_cols = pc.load_pred_set(preds[key], ["stay_id", "y", "p"])
        k = len(p_cols)
        y = (df["y"].to_numpy() >= 0.5).astype(np.float64)   # y is stored as float
        P = df[p_cols].to_numpy(dtype=np.float64)            # (n, k) seed set
        stay = cm.cluster_ids(df["stay_id"].to_numpy(), cmap, where=f"calibration {key}")
        del df

        # Per-seed curve on per-seed fixed quantile edges, then bin-wise seed
        # mean (quantile bins are index-aligned across seeds).
        edges_list = [quantile_edges(P[:, j], n_bins) for j in range(k)]
        nb_list = [len(e) - 1 for e in edges_list]
        nb = min(nb_list)
        if len(set(nb_list)) > 1:
            print(f"[{key}][warn] effective bin counts differ across seeds "
                  f"{nb_list} (tied quantile edges); truncating to {nb}")
        mp_s, ob_s, cnt_s, ece_s, bri_s = [], [], [], [], []
        for j in range(k):
            mean_pred_j, obs_rate_j, count_j = bin_summary(y, P[:, j], edges_list[j])
            ece_s.append(expected_calibration_error(mean_pred_j, obs_rate_j, count_j))
            bri_s.append(float(brier_score_loss(y, P[:, j])))
            mp_s.append(mean_pred_j[:nb])
            ob_s.append(obs_rate_j[:nb])
            cnt_s.append(count_j[:nb])
        mean_pred = pc.nanmean_curves(mp_s)
        obs_rate = pc.nanmean_curves(ob_s)
        count = pc.nanmean_curves(cnt_s)
        ece = float(np.mean(ece_s))
        brier = float(np.mean(bri_s))
        prev = float(y.mean())
        print(f"[{key}] n={y.size:,} seeds={k} prevalence={prev:.4f} bins={nb} "
              f"ECE={ece:.4f} Brier={brier:.4f}"
              + (f" (seed SD: ECE {np.std(ece_s):.4f})" if k > 1 else ""))

        band = None
        if n_boot > 0:
            # Fixed per-seed bin edges; each resample recomputes only the
            # observed rates and averages them over seeds -> pointwise band
            # ("per-resample per-seed curve, then mean"). curve_fn's grid
            # argument is unused, so we pass a length-matched placeholder.
            grid = np.arange(nb)

            def curve_fn(y_b, P_b, _grid, _edges=edges_list, _nb=nb):
                return pc.nanmean_curves(
                    [observed_rate_in_bins(y_b, P_b[:, j], _edges[j])[:_nb]
                     for j in range(P_b.shape[1])])

            band = pc.cluster_bootstrap_curve_seedmean(
                y, P, stay, curve_fn, grid, n_boot=n_boot, seed=seed)
            print(f"[{key}] bootstrap band done (n_boot={n_boot})")

        out[key] = dict(mean_pred=mean_pred, obs_rate=obs_rate, count=count,
                        ece=ece, brier=brier, prev=prev, band=band, n_seeds=k)
    return out


# ---------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------
def _valid(*arrs):
    """Keep only positions finite in all arrays (drop empty bins / NaN)."""
    m = np.ones_like(arrs[0], dtype=bool)
    for a in arrs:
        m &= np.isfinite(a)
    return (a[m] for a in arrs)


def draw(res: dict, keys: list, out: str) -> None:
    """Single reliability panel over the full probability range.

    Drawn at final print size (PANEL_IN square), so the figure needs no width
    override in LaTeX.
    """
    fig, ax = plt.subplots(1, 1, figsize=(PANEL_IN, PANEL_IN))

    xmax = 0.0
    for key in keys:
        r = res[key]
        st = pc.style_of(key)
        mp, ob = r["mean_pred"], r["obs_rate"]

        x, yv = list(_valid(mp, ob))
        st_curve = dict(st, label=f"{st['label']} (ECE = {r['ece']:.3f})",
                        marker=pc.MARKERS.get(key, "o"), markersize=3.5)
        ax.plot(x, yv, **st_curve)
        if r["band"] is not None:
            lo, hi = r["band"]
            xb, lob, hib = list(_valid(mp, lo, hi))
            ax.fill_between(xb, lob, hib, color=st["color"], alpha=0.15, linewidth=0)
        xmax = max(xmax, float(np.nanmax(mp)))

    # Reference line (perfect-calibration diagonal)
    hi_lin = min(1.0, xmax * 1.08)
    ax.plot([0, hi_lin], [0, hi_lin], color="0.45", linestyle=(0, (2, 2)), linewidth=0.8)

    ax.set_title("Reliability", loc="left", pad=6)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed event rate")
    ax.set_xlim(0, hi_lin)
    ax.set_ylim(0, hi_lin)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper left")

    fig.tight_layout()
    pc.save(fig, out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", action="append", required=True,
                    help="key=preds.parquet (repeatable; key from the plot_common "
                         "registry). A comma-separated list per key "
                         "(key=p_s1.parquet,p_s2.parquet,...) is a SEED SET: "
                         "curves/ECE are per-seed values averaged over seeds and "
                         "the band uses per-resample seed means")
    ap.add_argument("--n_bins", type=int, default=20,
                    help="number of quantile bins (default 20)")
    ap.add_argument("--n_boot", type=int, default=2000,
                    help="cluster (patient) bootstrap replicates for the band (0 = no band)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="fig_calibration.pdf")
    cm.add_cluster_args(ap)
    args = ap.parse_args()
    unit, cmap = cm.resolve(args.cluster_unit, args.cluster_map)
    print(f"[calibration] band resampling: {cm.method_name(unit)}")

    pc.apply_style()
    preds = pc.parse_kv(args.pred, "--pred")
    keys = pc.ordered(preds.keys())
    res = compute(preds, keys, args.n_bins, args.n_boot, args.seed, cmap=cmap)
    draw(res, keys, args.out)


if __name__ == "__main__":
    main()

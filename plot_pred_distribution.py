#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""plot_pred_distribution.py — predicted-probability distributions by outcome.

The default mode is exceedance (survival-probability curve); a histogram is
selected with --mode hist. In low-prevalence data 99% of the negative timepoints
cluster near 0, so a histogram is dominated by that peak and the differing tail is
buried in step noise. The exceedance P(p_hat > t) plots the tail mass itself, so on
a log y-axis the vertical gap is the magnitude of over-assignment.

The paper does not report calibration metrics (slope/intercept), so this is the
figure that shows *why* Brier improves. It overlays each model's predicted-
probability distribution, split by the per-timepoint label y (death within the
next 24 hours).

How to read it:
  - In the negative panel (y=0), a thinner right tail means "less over-assigned risk
    at negative timepoints" (= reduced over-confidence -> the substance of the Brier
    improvement).
  - In the positive panel (y=1), a distribution further right means the at-risk group
    is scored higher (discrimination is retained).
  Reading both panels together shows that Brier did not improve merely by shrinking
  all probabilities uniformly.

Input: per-timepoint prediction parquet produced by
       export_timepoint_predictions.py. Required columns: p, y (if valid is present,
       only valid timepoints are used).

Example:
  python plot_pred_distribution.py \
      --pred grud=artifacts_v2/preds/external/preds_grud_s1.parquet \
      --pred grgrud_markov=artifacts_v2/preds/external/preds_grgrud_markov_s1.parquet \
      --pred cwlstm=artifacts_v2/preds/external/preds_cwlstm_s1.parquet \
      --out figs/fig_pred_dist.pdf
"""
from __future__ import annotations

import argparse

import numpy as np
import matplotlib.pyplot as plt

import plot_common as pc


def load_by_outcome(preds: dict) -> dict:
    """Load as {key: {1: P_pos, 0: P_neg}} with (n, k) seed-set matrices (k=1
    for a single-path input), reading only the required columns. Curves and
    scalars downstream are per-seed values averaged over seeds."""
    data = {}
    for key, pathspec in preds.items():
        df, p_cols = pc.load_pred_set(pathspec, ["p", "y"])
        P = df[p_cols].to_numpy(dtype=float)
        y = df["y"].to_numpy()
        pos = P[y >= 0.5]
        neg = P[y < 0.5]
        data[key] = {1: pos, 0: neg}
        print(f"[{key}] n_pos={pos.shape[0]:,} n_neg={neg.shape[0]:,} "
              f"seeds={P.shape[1]} "
              f"| mean_p(neg)={neg.mean():.4f} p99(neg)={np.percentile(neg, 99):.4f}")
    return data


def exceedance(p: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """P(p_hat > t) for t in grid. One sort + searchsorted handles 8.7M instantly."""
    ps = np.sort(p)
    idx = np.searchsorted(ps, grid, side="right")
    return 1.0 - idx / ps.size


def report_alarm_burden(data: dict, keys: list, thresholds=(0.1, 0.25, 0.5)) -> None:
    """Print, as a table, the negative-timepoint exceedance (= false-alarm burden)
    and the positive-timepoint exceedance (= detection rate).

    data holds (n, k) seed-set matrices; (arr > t).mean() over the matrix IS the
    per-seed exceedance averaged over seeds (every seed has the same n)."""
    print("\n=== Exceedance P(p_hat > t) ===")
    head = "model      " + "".join(f"  neg>{t:<5.2f}" for t in thresholds) \
                         + "".join(f"  pos>{t:<5.2f}" for t in thresholds)
    print(head)
    for k in keys:
        neg, pos = data[k][0], data[k][1]
        row = f"{pc.DISPLAY[k]:<10}"
        row += "".join(f"  {(neg > t).mean():>9.4f}" for t in thresholds)
        row += "".join(f"  {(pos > t).mean():>9.4f}" for t in thresholds)
        print(row)
    print()


def draw_exceedance(data: dict, keys: list, clip: float, out: str,
                    ymin: float = 1e-4, min_count: int = 50,
                    lr_max: float | None = None) -> None:
    """(a) Exceedance at negative timepoints = false-alarm burden.
       (b) Positive likelihood ratio LR+(t) = P(p>t|y=1) / P(p>t|y=0).

    (a) shows "less over-assigned risk on negatives"; (b) shows "that reduction is
    not a uniform shrinkage but comes with improved separation". Both panels
    together rule out the objection that Brier only dropped by uniformly shrinking
    the probabilities.

    Extreme tails (observations < min_count) are noise, so they are clipped to NaN.
    """
    grid = np.linspace(0.0, clip, 400)
    fig, axes = plt.subplots(1, 2, figsize=(pc.TEXTWIDTH_IN, 2.9))
    ax_neg, ax_lr = axes

    for key in keys:
        neg, pos = data[key][0], data[key][1]   # (n, k) seed-set matrices
        k = neg.shape[1]
        # Per-seed curves, then the seed mean (k=1 == previous single-seed plot).
        en_s = [exceedance(neg[:, j], grid) for j in range(k)]
        ep_s = [exceedance(pos[:, j], grid) for j in range(k)]
        st = pc.style_of(key)

        ax_neg.plot(grid, pc.nanmean_curves(en_s), **st)

        # LR+ per seed (each with its own low-count mask), then the seed mean.
        # Grid points masked in every seed stay NaN.
        lrs = []
        for e_neg, e_pos in zip(en_s, ep_s):
            ok = (e_neg * neg.shape[0] >= min_count) \
                & (e_pos * pos.shape[0] >= min_count) & (e_neg > 0)
            lr = np.full_like(grid, np.nan, dtype=float)
            lr[ok] = e_pos[ok] / e_neg[ok]
            lrs.append(lr)
        ax_lr.plot(grid, pc.nanmean_curves(lrs), **st)

    ax_neg.set_yscale("log")
    ax_neg.set_ylim(ymin, 1.0)
    ax_neg.set_xlim(0.0, clip)
    ax_neg.set_xlabel("Probability threshold $t$")
    ax_neg.set_ylabel(r"$P(\hat{p} > t \mid y = 0)$")
    pc.panel_title(ax_neg, "(a)", "False-alarm burden (negative timepoints)")
    ax_neg.legend(loc="upper right")

    ax_lr.set_xlim(0.0, clip)
    if lr_max is not None:
        ax_lr.set_ylim(0.0, lr_max)
    ax_lr.set_xlabel("Probability threshold $t$")
    ax_lr.set_ylabel(r"$\mathrm{LR}^{+}(t)$")
    pc.panel_title(ax_lr, "(b)", "Positive likelihood ratio")

    fig.tight_layout()
    pc.save(fig, out)


def draw(data: dict, keys: list, bins: int, clip: float, out: str) -> None:
    edges = np.linspace(0.0, clip, bins + 1)
    fig, axes = plt.subplots(1, 2, figsize=(pc.TEXTWIDTH_IN, 2.7), sharex=True, sharey=True)

    titles = {
        1: "Positive timepoints (death within 24 h)",
        0: "Negative timepoints (no death within 24 h)",
    }
    for ax, grp, lab in zip(axes, (1, 0), ("(a)", "(b)")):
        for key in keys:
            arr = data[key][grp]   # (n, k) seed-set matrix
            if arr.shape[0] == 0:
                continue
            st = pc.style_of(key)
            if arr.shape[1] == 1:
                # single seed: identical draw call to the previous version
                ax.hist(arr[:, 0], bins=edges, density=True, histtype="step", **st)
            else:
                # seed mean of the per-seed densities on the shared edges
                dens = pc.nanmean_curves([
                    np.histogram(arr[:, j], bins=edges, density=True)[0]
                    for j in range(arr.shape[1])])
                ax.stairs(dens, edges, fill=False, **st)
        ax.set_yscale("log")          # density spans several orders of magnitude
        pc.panel_title(ax, lab, titles[grp])
        ax.set_xlabel("Predicted probability")
        ax.set_xlim(0.0, clip)

    axes[0].set_ylabel("Density (log scale)")
    axes[0].legend(loc="upper right")

    fig.tight_layout()
    pc.save(fig, out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", action="append", required=True,
                    help="key=preds.parquet (repeatable; key from the plot_common "
                         "registry). A comma-separated list per key is a SEED SET: "
                         "curves are per-seed values averaged over seeds")
    ap.add_argument("--mode", choices=("exceedance", "hist"), default="exceedance",
                    help="exceedance: P(p>t) curve (default). hist: density histogram")
    ap.add_argument("--bins", type=int, default=60)
    ap.add_argument("--clip", type=float, default=0.8,
                    help="x-axis upper limit on the threshold (default 0.8)")
    ap.add_argument("--ymin", type=float, default=1e-4,
                    help="lower y limit of the false-alarm panel (default 1e-4)")
    ap.add_argument("--min_count", type=int, default=50,
                    help="drop LR+ where either group has fewer than this many timepoints")
    ap.add_argument("--lr_max", type=float, default=None,
                    help="upper y limit of the LR+ panel (e.g. 60). default: auto")
    ap.add_argument("--out", default="fig_pred_dist.pdf")
    args = ap.parse_args()

    pc.apply_style()
    preds = pc.parse_kv(args.pred, "--pred")
    keys = pc.ordered(preds.keys())
    data = load_by_outcome(preds)
    report_alarm_burden(data, keys)
    if args.mode == "exceedance":
        draw_exceedance(data, keys, args.clip, args.out, args.ymin,
                        args.min_count, args.lr_max)
    else:
        draw(data, keys, args.bins, args.clip, args.out)


if __name__ == "__main__":
    main()

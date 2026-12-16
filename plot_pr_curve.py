#!/usr/bin/env python
"""
plot_pr_curve.py — Precision–recall curves of the compared models (paper Figure, fig:pr).

Two panels: (a) internal test set, (b) external test set. For every model the
per-seed PR curve is computed on the valid time points (y_valid == 1), the
precision is read at a fixed recall grid, and the k seed curves are averaged
("per-seed curve, then mean" — the same seed aggregation as the tables).
The horizontal dotted line is the time-point positive rate (precision of a
random ranking). No bootstrap band is drawn by default (--n_boot > 0 adds a
patient-level cluster-bootstrap band for the proposed model only).

Usage (from grgrud_v2/):
  python plot_pr_curve.py \
    --internal grud=artifacts_v2/preds/internal/preds_grud_s1.parquet,...,preds_grud_s5.parquet \
    --internal grud_fc=...  --internal grgrud_markov=...  --internal cwlstm=... \
    --external grud=artifacts_v2/preds/external/preds_grud_s1.parquet,... \
    ... \
    --proposed grgrud_markov --out artifacts_v2/figs/fig_pr.pdf

Labels default to the paper names (GRU-D, GRU-D-FC, GR-GRU-D, CW-LSTM) and can
be overridden with --label key=Name. Requires plot_common.py (load_pred_set,
apply_style, save) from the same directory.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score

import plot_common as pc

# Paper names / styles for the manuscript (override plot_common's v1-era labels).
PAPER_LABEL = {"grud": "GRU-D", "grud_fc": "GRU-D-FC", "grgrud_markov": "GR-GRU-D",
               "cwlstm": "CW-LSTM", "grud_platt": "GRU-D + Platt",
               "grgrud_markov_platt": "GR-GRU-D + Platt"}
PAPER_ORDER = ["grud", "grud_fc", "cwlstm", "grgrud_markov", "grud_platt", "grgrud_markov_platt"]


def pr_on_grid(y: np.ndarray, p: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Precision at each recall value of `grid` for one seed.

    sklearn returns recall decreasing from 1 to 0 (last point is (recall 0,
    precision 1) by convention and is dropped). For a recall value r we take the
    precision of the operating point whose recall is the smallest value >= r,
    i.e. the raw curve evaluated right-continuously; no interpolation across
    recall gaps, so the seed mean is a mean of attainable operating points."""
    prec, rec, _ = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    order = np.argsort(rec, kind="stable")
    rec, prec = rec[order], prec[order]
    idx = np.searchsorted(rec, grid, side="left")
    out = np.full(len(grid), np.nan)
    ok = idx < len(rec)
    out[ok] = prec[idx[ok]]
    return out


def seed_mean_curve(df, p_cols, grid):
    y = df["y"].to_numpy().astype(int)
    curves, aps = [], []
    for c in p_cols:
        p = df[c].to_numpy().astype(float)
        curves.append(pr_on_grid(y, p, grid))
        aps.append(average_precision_score(y, p))
    return pc.nanmean_curves(curves), float(np.mean(aps)), float(y.mean())


def band_for(df, p_cols, grid, cluster_ids, n_boot, seed):
    y = df["y"].to_numpy().astype(int)
    P = df[p_cols].to_numpy().astype(float)

    def fn(y_b, P_b, g):
        return pc.nanmean_curves([pr_on_grid(y_b, P_b[:, j], g) for j in range(P_b.shape[1])])

    return pc.cluster_bootstrap_curve_seedmean(y, P, cluster_ids, fn, grid, n_boot=n_boot, seed=seed)


def load_cluster_ids(df, cluster_map):
    """Per-row patient cluster ids via cluster_map.py if available, else stay_id."""
    try:
        import cluster_map as cm  # project helper (v2.1 F6)
        return np.asarray(cm.cluster_ids(df["stay_id"].to_numpy(), cluster_map))
    except Exception as e:  # pragma: no cover
        print(f"[warn] cluster_map unavailable ({e}); band resamples stays")
        return df["stay_id"].to_numpy()


def draw_panel(ax, specs, grid, proposed, labels, title, n_boot, boot_seed, cluster_map, summary):
    keys = [k for k in PAPER_ORDER if k in specs] + [k for k in specs if k not in PAPER_ORDER]
    for k in keys:
        cols = ["p", "y", "stay_id"] if n_boot > 0 else ["p", "y"]
        df, p_cols = pc.load_pred_set(specs[k], cols)
        curve, ap, prev = seed_mean_curve(df, p_cols, grid)
        st = pc.style_of(k)
        st["label"] = f"{labels.get(k, st['label'])} (AUPRC {ap:.3f})"
        if k == proposed:
            st.update(linestyle="solid", linewidth=2.3, color="#C44E52", zorder=5)
        ax.plot(grid, curve, **st)
        summary[title][k] = {"auprc_seed_mean": ap, "n_seeds": len(p_cols), "n_valid": int(len(df))}
        if k == proposed and n_boot > 0:
            lo, hi = band_for(df, p_cols, grid, load_cluster_ids(df, cluster_map), n_boot, boot_seed)
            ax.fill_between(grid, lo, hi, color=st["color"], alpha=0.15, linewidth=0, zorder=4)
        if k == keys[0]:
            ax.axhline(prev, color="0.4", linestyle=":", linewidth=1.0, label=f"positive rate ({prev:.3f})")
            summary[title]["positive_rate"] = prev
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Recall (sensitivity)"); ax.set_ylabel("Precision (PPV)")
    ax.grid(True, linewidth=0.4, alpha=0.5)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--internal", action="append", default=[], help="key=preds_s1.parquet,...,preds_s5.parquet")
    ap.add_argument("--external", action="append", default=[], help="key=preds_s1.parquet,...,preds_s5.parquet")
    ap.add_argument("--label", action="append", default=[], help="key=Display name (overrides paper default)")
    ap.add_argument("--proposed", default="grgrud_markov")
    ap.add_argument("--grid", type=int, default=401, help="number of recall grid points on [0,1]")
    ap.add_argument("--n_boot", type=int, default=0, help="cluster-bootstrap band for the proposed model (0 = none)")
    ap.add_argument("--boot_seed", type=int, default=42)
    ap.add_argument("--cluster_map_internal", default=None)
    ap.add_argument("--cluster_map_external", default=None)
    ap.add_argument("--out", default="fig_pr.pdf")
    a = ap.parse_args()
    if not a.internal and not a.external:
        sys.exit("give at least one of --internal / --external")

    pc.apply_style()
    labels = dict(PAPER_LABEL)
    for it in a.label:
        k, v = it.split("=", 1); labels[k.strip()] = v.strip()
    grid = np.linspace(0, 1, a.grid)
    panels = [(t, pc.parse_kv(s, f"--{t}"), cm) for t, s, cm in
              (("internal", a.internal, a.cluster_map_internal), ("external", a.external, a.cluster_map_external)) if s]
    fig, axes = plt.subplots(1, len(panels), figsize=(pc.TEXTWIDTH_IN, 3.0), squeeze=False)
    summary = {}
    titles = {"internal": "Internal test set (MIMIC-IV)", "external": "External test set (eICU-CRD)"}
    for ax, (t, specs, cmap), lab in zip(axes[0], panels, "ab"):
        summary[t] = {}
        draw_panel(ax, specs, grid, a.proposed, labels, t, a.n_boot, a.boot_seed, cmap, summary)
        pc.panel_title(ax, f"({lab})", titles[t])
    fig.tight_layout()
    pc.save(fig, a.out)
    with open(os.path.splitext(a.out)[0] + ".json", "w", encoding="utf-8") as f:
        json.dump({"recall_grid_points": a.grid, "seed_aggregation": "per-seed PR curve on recall grid, then mean",
                   "panels": summary}, f, indent=1)
    print("[saved]", os.path.splitext(a.out)[0] + ".json")


if __name__ == "__main__":
    main()

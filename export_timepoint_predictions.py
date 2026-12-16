#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Timepoint-prediction export for the external (eICU) or — v2 — internal
(MIMIC-IV, patient-disjoint) test set.  `--split external|internal`.
Model keys come from model_registry.py (grud, grud_fc,
grgrud_markov [proposed = paper's GR-GRU-D], cwlstm, grgrud_static).

Restores a model the same way run_main_v12's external-evaluation path does
(checkpoint -> model reconstruction -> inference on the external store) and
saves per-timepoint predicted probabilities as parquet. The output feeds
directly into plot_*.py (--pred).

Saved columns:
  stay_id, grid, p, y, y_valid, y_stay, event_grid
    - p          : per-timepoint predicted probability (sigmoid)
    - y          : per-timepoint label (death within the next 24h)
    - y_valid    : evaluation mask (time_mask * y_mask)
    - y_stay     : stay terminal outcome (1=death, 0=discharge/survival)
    - event_grid : terminal grid of each stay = max grid on the modelling grid

The paired-comparison mode computes the AUROC / AUPRC / Brier / ECE deltas with a
cluster bootstrap. v2.1 (F6): the cluster is the PATIENT (--cluster_map
folds/groups/cluster_<split>.parquet; MIMIC subject_id / eICU uniquepid);
--cluster_unit stay resamples stays and must be given explicitly. Drawing all
metrics from the same resample preserves the correlations between the deltas.

  - AUROC / AUPRC : higher-better (Δ>0 means base superior).
  - Brier / ECE   : lower-better (Δ<0 means base superior). Δ / CI / bootstrap p /
                    Bonferroni correction across the comparison family.
  - calib_slope (target 1), CITL (target 0) and the joint intercept: two-sided-target
    metrics, so no "who-wins" Δ test; reported as per-model point + cluster-bootstrap
    95% CI for both base and other. Clip p to [1e-6, 1-1e-6]:
      slope           : coefficient of the unpenalized logistic regression y ~ a + b·logit(p).
      joint intercept : a from that SAME fit (fit with slope; NOT CITL — only
                        interpretable as "target 0" when the slope is 1). Key: intercept_*.
      CITL (v2.1 F8)  : calibration-in-the-large — a in y ~ offset(logit(p)) + a (slope
                        fixed at 1), i.e. the root of Σ[σ(logit p + a) − y] = 0. a > 0:
                        under-prediction (observed rate > predicted); a < 0: over-prediction.
                        Computed even with --no_calib (cheap 1-D Newton). Key: citl_*.
  - ECE uses the same equal-frequency (quantile) bins as plot_calibration.py; the
    bin edges are fixed on each model's full valid sample (--ece_bins, default 20).
    Both the paired ΔECE (with p / Bonferroni) and the per-model ECE point + 95% CI
    (from the same paired resample) are written, so no separate ECE script is needed.

Cost note: slope/intercept fit a logistic regression per resample, the most
expensive part of the bootstrap. Use --n_boot lower for quick checks, or --no_calib
to skip slope/intercept (AUROC/AUPRC/Brier/ECE are still produced).

[example — export]
  python export_timepoint_predictions.py --model grgrud_markov --split internal \
      --folds_dir artifacts_v2/folds \
      --ckpt artifacts_v2/cv_grgrud_markov/final_model/seed_1/final_best.pt \
      --out artifacts_v2/preds/internal/preds_grgrud_markov_s1.parquet --device cuda:0

[example — paired comparison]
  python export_timepoint_predictions.py \
      --compare_base artifacts_v2/preds/external/preds_grgrud_markov_s1.parquet \
      --compare_to  artifacts_v2/preds/external/preds_grud_s1.parquet \
                    artifacts_v2/preds/external/preds_cwlstm_s1.parquet \
      --n_boot 5000 --n_jobs 10 --cluster_map artifacts_v2/folds/groups/cluster_external.parquet \
      --compare_out artifacts_v2/compare/external/paired_vs_grgrud_markov.json
"""

import argparse
import importlib
import os
import re

import numpy as np
import pandas as pd

import cluster_map as cm

# torch / model_base are needed only in export mode. The paired-comparison mode
# handles prediction parquets only, so load them lazily to keep the script usable
# in a torch-free analysis environment.
try:
    import torch
    import model_base as mb
    from model_base import (
        load_fold_bundle_v12,
        StayDatasetV12,
        make_loader_v12,
        batch_to_device_v12,
        cfg_from_full_dict,
        _external_cv_layout_info,
    )
    _EXPORT_DEPS_ERR = None
except ImportError as _e:  # pragma: no cover - environment dependent
    torch = None
    _EXPORT_DEPS_ERR = _e


def get_model_hooks(model_key: str):
    """model key -> (module, model_class, enforce_cfg_fn, pre_train_fn).
    v2: delegated to model_registry.py (single source of truth)."""
    import model_registry
    return model_registry.get_hooks(model_key)


def export(args):
    if torch is None:
        raise RuntimeError(
            f"export mode requires torch/model_base: {_EXPORT_DEPS_ERR}"
        )
    with torch.no_grad():
        _export_impl(args)


def _export_impl(args):
    device = args.device

    # 1) Restore cfg from the checkpoint.
    ckpt = torch.load(args.ckpt, map_location=device)
    cfg = cfg_from_full_dict(ckpt["cfg"])
    cfg.device = device
    if args.batch_size:
        cfg.batch_size = args.batch_size

    module, model_class, enforce_cfg_fn, pre_train_fn = get_model_hooks(args.model)
    if enforce_cfg_fn is not None:
        enforce_cfg_fn(cfg)

    # 2) Load the bundle containing the external-validation store (via fold_0;
    #    the external test set is shared across folds).
    layout = _external_cv_layout_info(args.folds_dir)
    if layout is None:
        raise RuntimeError(f"{args.folds_dir}: external-CV layout (meta.json) not found")
    fold_dir = layout["fold_dirs"][0]
    bundle = load_fold_bundle_v12(cfg, fold_dir, load_external_test=True,
                                  test_split=args.split)
    print(f"[export] split={args.split} test_path={bundle['test_path']}")
    if pre_train_fn is not None:
        pre_train_fn(cfg, bundle)

    Do = len(bundle["o_cols"])
    Ds = len(bundle["static_cols"])

    # 3) Reconstruct the model and load weights.
    model = model_class(Do=Do, Ds=Ds, cfg=cfg).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    store = bundle["store_te"]
    stays = bundle["stays_te"]
    ds_te = StayDatasetV12(store, stays)
    ld_te = make_loader_v12(cfg, ds_te, shuffle=False, drop_last=False)

    # 4) Per-stay terminal grid and terminal outcome (on the modelling grid,
    #    for both death and discharge).
    event_grid = {}
    y_stay = {}
    for sid in stays:
        sid = int(sid)
        rows = store.stay_to_idx[sid]
        event_grid[sid] = int(store.arr_time[rows].max())
        y_stay[sid] = int(store.stay_to_label[sid])

    # 5) Collect per-timepoint predictions. y_valid = time_mask * y_mask
    rec_stay, rec_grid, rec_p, rec_y, rec_yv = [], [], [], [], []
    for batch in ld_te:
        batch_to_device_v12(batch, device)
        logits, _, _ = model.forward_logits(batch, sample_latent=False)
        prob = torch.sigmoid(logits)  # (B, T)
        B, T = prob.shape
        lengths = batch["lengths"].detach().cpu().numpy().astype(int)
        sids = batch["stay_id"].detach().cpu().numpy().astype(int)
        prob_np = prob.detach().cpu().numpy()
        y_np = batch["y"].detach().cpu().numpy()
        yv_np = (
            (batch["time_mask"] * batch["y_mask"]) > 0.5
        ).detach().cpu().numpy()
        for b in range(B):
            sid = int(sids[b])
            L = int(lengths[b])
            rows = store.stay_to_idx[sid]  # length L, time-ordered
            grids = store.arr_time[rows]   # actual grid values
            rec_stay.append(np.full(L, sid, dtype=np.int64))
            rec_grid.append(grids[:L].astype(np.int64))
            rec_p.append(prob_np[b, :L].astype(np.float32))
            rec_y.append(y_np[b, :L].astype(np.float32))
            rec_yv.append(yv_np[b, :L].astype(np.int8))

    stay_arr = np.concatenate(rec_stay)
    grid_arr = np.concatenate(rec_grid)
    df = pd.DataFrame({
        "stay_id": stay_arr,
        "grid": grid_arr,
        "p": np.concatenate(rec_p),
        "y": np.concatenate(rec_y),
        "y_valid": np.concatenate(rec_yv),
        "y_stay": np.array([y_stay[int(s)] for s in stay_arr], dtype=np.int64),
        "event_grid": np.array([event_grid[int(s)] for s in stay_arr], dtype=np.int64),
    })

    df.to_parquet(args.out, index=False)
    n_death = int(sum(v == 1 for v in y_stay.values()))
    n_disch = int(sum(v == 0 for v in y_stay.values()))
    print(f"[saved] {args.out} | rows={len(df):,} stays={len(stays):,} "
          f"death={n_death:,} discharge={n_disch:,}")

    # Sanity check: AUROC/AUPRC/Brier pooled over valid labels (y_valid==1) only.
    # Must match the external_test metrics in summary.json.
    m = df["y_valid"].to_numpy() == 1
    if m.any() and np.unique(df.loc[m, "y"].to_numpy() >= 0.5).size >= 2:
        from sklearn.metrics import average_precision_score, roc_auc_score
        yv = (df.loc[m, "y"].to_numpy() >= 0.5).astype(int)
        pv = df.loc[m, "p"].to_numpy()
        brier = float(np.mean((pv - yv) ** 2))
        print(f"[check] valid_obs={int(m.sum()):,} | "
              f"AUROC={roc_auc_score(yv, pv):.4f} "
              f"AUPRC={average_precision_score(yv, pv):.4f} "
              f"Brier={brier:.4f} "
              f"(compare against summary.json {args.split}_test)")


# =========================================================================
# Paired cluster (patient) bootstrap (between-model ΔAUROC / ΔAUPRC / ΔBrier / ΔECE
# comparison, plus per-model calibration slope/intercept)
# =========================================================================
def _load_pred_parquet(path: str) -> pd.DataFrame:
    """Load an export parquet and verify y_valid is present."""
    df = pd.read_parquet(path)
    need = {"stay_id", "grid", "p", "y"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing required columns {sorted(missing)}")
    if "y_valid" not in df.columns:
        raise ValueError(
            f"{path}: no y_valid column. This is an old export artifact — "
            "re-export the predictions with this script (comparing without the "
            "evaluation mask disagrees with the summary.json metrics)."
        )
    return df


# ---- seed-set inputs -----------------------------------------------------
# compare/metrics accept per-model SEED SETS: a comma-separated list of
# prediction parquets ("path_s1.parquet,path_s2.parquet,..."). A single path
# (no comma) is the unchanged single-seed case — every code path below reduces
# to the previous implementation exactly when k=1.
def _split_paths(spec: str) -> list:
    """'p1,p2' -> ['p1', 'p2']; a single path stays a one-element list."""
    paths = [s.strip() for s in str(spec).split(",") if s.strip()]
    if not paths:
        raise SystemExit(f"empty prediction-path spec: {spec!r}")
    return paths


def _seed_of(path: str):
    """preds_<key>_s<seed>.parquet -> seed int, else None (provenance only)."""
    m = re.search(r"_s(\d+)\.(?:parquet|pq)$", os.path.basename(path))
    return int(m.group(1)) if m else None


def _set_name(paths: list) -> str:
    """Display name of a seed set: first file's basename minus the _s<seed> tag."""
    stem = os.path.splitext(os.path.basename(paths[0]))[0]
    return re.sub(r"_s\d+$", "", stem)


def _load_pred_set(spec: str, label: str) -> pd.DataFrame:
    """Load a seed set into one frame: stay_id, grid, y, y_valid, p_s0..p_s{k-1}.

    Row order is the FIRST file's order (single-seed inputs therefore keep the
    exact previous row order). Additional seeds are aligned on (stay_id, grid),
    and y / y_valid must match EXACTLY across seeds — a mismatch means the
    external split moved between seed runs, so aggregation would be meaningless
    and we fail immediately.
    """
    paths = _split_paths(spec)
    first = _load_pred_parquet(paths[0])
    df = first[["stay_id", "grid", "p", "y", "y_valid"]].rename(columns={"p": "p_s0"})
    for i, path in enumerate(paths[1:], start=1):
        d = _load_pred_parquet(path)[["stay_id", "grid", "p", "y", "y_valid"]]
        d = d.rename(columns={"p": f"p_s{i}", "y": "_y_i", "y_valid": "_yv_i"})
        n0 = len(df)
        df = df.merge(d, on=["stay_id", "grid"], how="inner", validate="1:1")
        if not (len(df) == n0 == len(d)):
            raise AssertionError(
                f"[{label}] seed-set (stay_id, grid) key mismatch: "
                f"{paths[0]} has {n0:,} rows, {path} has {len(d):,}, "
                f"aligned {len(df):,} — the seed runs did not score the same "
                "external set."
            )
        if not np.array_equal(df["y_valid"].to_numpy(), df["_yv_i"].to_numpy()):
            raise AssertionError(
                f"[{label}] y_valid differs between seeds ({paths[0]} vs {path}) "
                "— the split moved between seed runs; refusing to aggregate."
            )
        if not np.array_equal(df["y"].to_numpy(), df["_y_i"].to_numpy()):
            raise AssertionError(
                f"[{label}] y differs between seeds ({paths[0]} vs {path}) "
                "— the split moved between seed runs; refusing to aggregate."
            )
        df = df.drop(columns=["_y_i", "_yv_i"])
    return df


def _pred_cols(df: pd.DataFrame) -> list:
    return [f"p_s{i}" for i in range(sum(c.startswith("p_s") for c in df.columns))]


def _merge_pair_sets(df_a: pd.DataFrame, df_b: pd.DataFrame,
                     name_a: str, name_b: str):
    """Merge two seed-set frames on (stay_id, grid) + consistency asserts +
    valid-label filter. Returns (merged, pa_cols, pb_cols)."""
    pa_in, pb_in = _pred_cols(df_a), _pred_cols(df_b)
    pa_cols = [f"pa{i}" for i in range(len(pa_in))]
    pb_cols = [f"pb{i}" for i in range(len(pb_in))]
    a = df_a[["stay_id", "grid", *pa_in, "y", "y_valid"]].rename(
        columns={**dict(zip(pa_in, pa_cols)), "y": "y_a", "y_valid": "yv_a"})
    b = df_b[["stay_id", "grid", *pb_in, "y", "y_valid"]].rename(
        columns={**dict(zip(pb_in, pb_cols)), "y": "y_b", "y_valid": "yv_b"})
    m = a.merge(b, on=["stay_id", "grid"], how="inner", validate="1:1")
    if not (len(m) == len(a) == len(b)):
        raise AssertionError(
            f"[{name_a} vs {name_b}] (stay_id, grid) key mismatch: "
            f"a={len(a):,} b={len(b):,} merged={len(m):,} — "
            "check that both predictions come from the same external set/preprocessing."
        )
    if not np.array_equal(m["yv_a"].to_numpy(), m["yv_b"].to_numpy()):
        raise AssertionError(f"[{name_a} vs {name_b}] y_valid masks differ.")
    m = m[m["yv_a"] == 1].reset_index(drop=True)
    if not np.allclose(m["y_a"].to_numpy(), m["y_b"].to_numpy()):
        raise AssertionError(f"[{name_a} vs {name_b}] labels differ at valid timepoints.")
    return m, pa_cols, pb_cols


# ---- ECE (equal-frequency bins, sample-weighted) — same as plot_calibration.py ----
def _quantile_edges(p: np.ndarray, n_bins: int) -> np.ndarray:
    """Equal-frequency bin edges. Tied edges collapse, so the effective bin count
    may drop. Must match plot_calibration.quantile_edges so the figure and the
    table report the same ECE point estimate.
    """
    qs = np.linspace(0.0, 1.0, int(n_bins) + 1)
    edges = np.unique(np.quantile(p, qs))
    edges[0] = min(edges[0], 0.0)
    edges[-1] = np.nextafter(edges[-1], np.inf)
    return edges


def _ece_fixed(y: np.ndarray, p: np.ndarray, edges: np.ndarray) -> float:
    """Sample-weighted ECE over fixed bin edges:
    ECE = Σ_b (n_b/N) |mean_pred_b − obs_rate_b|."""
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    nb = len(edges) - 1
    cnt = np.bincount(idx, minlength=nb).astype(float)
    psum = np.bincount(idx, weights=p, minlength=nb).astype(float)
    ysum = np.bincount(idx, weights=y, minlength=nb).astype(float)
    m = cnt > 0
    if not m.any():
        return float("nan")
    w = cnt[m] / cnt[m].sum()
    gap = np.abs(psum[m] / cnt[m] - ysum[m] / cnt[m])
    return float(np.sum(w * gap))


# ---- calibration slope / joint intercept (logistic recalibration coefficients) ----
def _calib_slope_intercept(y: np.ndarray, p: np.ndarray):
    """(slope, joint intercept) from the logistic regression y ~ a + b·logit(p);
    (nan, nan) if a single class or the fit fails.

    Clip p to [1e-6, 1-1e-6], fit an unpenalized logistic regression of the outcome
    on logit(p) (with intercept): slope = b (target 1). The returned intercept is a
    from the SAME fit — "joint intercept (fit with slope; not CITL)"; it has the
    "target 0" reading only when b = 1. Use _calib_citl for calibration-in-the-large.
    """
    import warnings
    from sklearn.linear_model import LogisticRegression
    yb = (y >= 0.5).astype(int)
    if np.unique(yb).size < 2:
        return float("nan"), float("nan")
    try:
        pc = np.clip(p, 1e-6, 1.0 - 1e-6)
        logit_p = np.log(pc / (1.0 - pc)).reshape(-1, 1)
        # penalty=None => no regularization. Silence only the sklearn deprecation
        # FutureWarning locally; the numeric fit is unchanged.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            lr = LogisticRegression(penalty=None, max_iter=1000)
            lr.fit(logit_p, yb)
        return float(lr.coef_[0][0]), float(lr.intercept_[0])
    except Exception:
        return float("nan"), float("nan")


def _calib_citl(y: np.ndarray, p: np.ndarray, tol: float = 1e-10, max_iter: int = 50) -> float:
    """Calibration-in-the-large (CITL) intercept, v2.1 F8.

    a such that y ~ Bernoulli(σ(logit(p) + a)) with logit(p) as an OFFSET (slope
    fixed at 1), i.e. the root of  g(a) = Σ[σ(logit(p) + a) − y] = 0  (logistic
    MLE of a). p is clipped to [1e-6, 1-1e-6] as for the slope. 1-D Newton with
    g'(a) = Σ σ(1−σ), from a = 0, until |Δa| < tol (max_iter steps).

    Sign: a > 0 -> under-prediction (observed event rate > predicted);
          a < 0 -> over-prediction. Target 0.
    Returns nan for a single class (no finite root) or non-convergence.
    """
    y = np.asarray(y, dtype=np.float64)
    yb = (y >= 0.5).astype(np.float64)
    if yb.size == 0 or yb.min() == yb.max():
        return float("nan")
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    off = np.log(pc / (1.0 - pc))
    a = 0.0
    for _ in range(int(max_iter)):
        s = 1.0 / (1.0 + np.exp(-(off + a)))
        g = float(np.sum(s - yb))
        h = float(np.sum(s * (1.0 - s)))
        if not (h > 0.0):
            return float("nan")
        step = g / h
        a -= step
        if abs(step) < tol:
            return float(a)
    return float("nan")


def _seed_metrics(y, P, edges=None, with_calib=True):
    """Per-seed metrics for one model's (n, k) prediction matrix -> dict of
    k-lists. edges is a per-seed list of fixed ECE bin edges (or None)."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    k = P.shape[1]
    out = {"auroc": [], "auprc": [], "brier": [], "ece": [],
           "slope": [], "intercept": [], "citl": []}
    for j in range(k):
        p = P[:, j]
        out["auroc"].append(float(roc_auc_score(y, p)))
        out["auprc"].append(float(average_precision_score(y, p)))
        out["brier"].append(float(np.mean((p - y) ** 2)))
        out["ece"].append(
            _ece_fixed(y, p, edges[j]) if edges is not None else float("nan"))
        if with_calib:
            s, i = _calib_slope_intercept(y, p)
        else:
            s, i = float("nan"), float("nan")
        out["slope"].append(s)
        out["intercept"].append(i)
        out["citl"].append(_calib_citl(y, p))        # always (cheap), also with --no_calib
    return out


def _paired_metrics(y, Pa, Pb, edges_a=None, edges_b=None, with_calib=True):
    """Seed-mean pooled metric pair. None if a single class.

    Pa/Pb are (n, k) SEED-SET matrices: the statistic for each model is the
    per-seed metric averaged over seeds ("per-resample per-seed metric, then
    mean") — NOT the metric of seed-averaged probabilities, which would measure
    an ensemble's performance instead. k=1 reproduces the previous single-seed
    numbers exactly. AUROC/AUPRC are higher-better and Brier/ECE lower-better.
    calib slope/intercept are two-sided-target (1/0), so the raw values are
    returned rather than a winner. All metrics are computed under the same
    single-class guard and from the same resample, so the delta correlations
    are preserved. ECE is NaN when edges are not provided. edges_a/edges_b are
    per-seed lists of fixed bin edges.
    """
    if np.unique(y).size < 2:
        return None
    a = _seed_metrics(y, Pa, edges=edges_a, with_calib=with_calib)
    b = _seed_metrics(y, Pb, edges=edges_b, with_calib=with_calib)
    return {
        "auroc_a": float(np.mean(a["auroc"])), "auroc_b": float(np.mean(b["auroc"])),
        "auprc_a": float(np.mean(a["auprc"])), "auprc_b": float(np.mean(b["auprc"])),
        "brier_a": float(np.mean(a["brier"])), "brier_b": float(np.mean(b["brier"])),
        "ece_a": float(np.mean(a["ece"])),     "ece_b": float(np.mean(b["ece"])),
        "slope_a": float(np.mean(a["slope"])), "slope_b": float(np.mean(b["slope"])),
        "int_a": float(np.mean(a["intercept"])), "int_b": float(np.mean(b["intercept"])),
        "citl_a": float(np.mean(a["citl"])), "citl_b": float(np.mean(b["citl"])),
    }


def _stay_index_groups(order: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """1-D object array of per-stay row-index arrays.

    np.array(list_of_arrays, dtype=object) silently collapses to a 2-D object
    array when every stay has the same number of rows, and fancy indexing +
    concatenate on that yields object dtype (IndexError). Build explicitly.
    """
    groups = np.split(order, starts[1:])
    out = np.empty(len(groups), dtype=object)
    for i, g in enumerate(groups):
        out[i] = g
    return out


def _paired_boot_chunk(seeds, y, Pa, Pb, stay_indices, n_stays,
                       edges_a=None, edges_b=None, with_calib=True):
    """Cluster-level paired resample results over a seed chunk.

    stay_indices / n_stays are the per-CLUSTER row-index groups and their count
    (patients in v2.1; stays only with --cluster_unit stay). Pa/Pb are (n, k)
    seed-set matrices; each resample draws ONE cluster index set and uses the
    seed-mean metrics from _paired_metrics on it.
    Returns a dict of lists:
      d_roc/d_pr/d_bri/d_ece : Δ = a - b (directional metrics, seed means)
      ea/eb                  : seed-mean ECE values per model (per-model CI)
      sa/sb/ia/ib/ca/cb      : seed-mean slope / joint intercept / CITL values
                               (per-model CI; two-sided target, so not deltas)
    """
    d_roc, d_pr, d_bri, d_ece = [], [], [], []
    ea, eb = [], []
    sa, sb, ia, ib, ca, cb = [], [], [], [], [], []
    for s in seeds:
        rng = np.random.RandomState(int(s))
        sampled = rng.randint(0, n_stays, size=n_stays)
        idx = np.concatenate(stay_indices[sampled])
        mm = _paired_metrics(y[idx], Pa[idx], Pb[idx],
                             edges_a=edges_a, edges_b=edges_b, with_calib=with_calib)
        if mm is None:
            continue
        d_roc.append(mm["auroc_a"] - mm["auroc_b"])
        d_pr.append(mm["auprc_a"] - mm["auprc_b"])
        d_bri.append(mm["brier_a"] - mm["brier_b"])
        d_ece.append(mm["ece_a"] - mm["ece_b"])
        ea.append(mm["ece_a"]);   eb.append(mm["ece_b"])
        sa.append(mm["slope_a"]); sb.append(mm["slope_b"])
        ia.append(mm["int_a"]);   ib.append(mm["int_b"])
        ca.append(mm["citl_a"]);  cb.append(mm["citl_b"])
    return dict(d_roc=d_roc, d_pr=d_pr, d_bri=d_bri, d_ece=d_ece,
                ea=ea, eb=eb, sa=sa, sb=sb, ia=ia, ib=ib, ca=ca, cb=cb)


def _boot_pvalue(deltas: np.ndarray) -> float:
    """Two-sided bootstrap p (percentile sign based, with +1 correction)."""
    n = len(deltas)
    if n == 0:
        return float("nan")
    p_le = (1 + int(np.sum(deltas <= 0.0))) / (n + 1)
    p_ge = (1 + int(np.sum(deltas >= 0.0))) / (n + 1)
    return float(min(1.0, 2.0 * min(p_le, p_ge)))


def _bonferroni(pvals):
    """Bonferroni correction: p_adj = min(1, m * p), where m is the number of
    comparisons in the family (NaN p-values included, so a degenerate comparison
    cannot shrink the correction). NaN entries pass through unchanged."""
    p = np.asarray(pvals, dtype=float)
    ok = np.isfinite(p)
    m = int(p.size)
    adj = np.full_like(p, np.nan)
    adj[ok] = np.minimum(1.0, m * p[ok])
    return adj.tolist()


def compare(args):
    """Paired cluster bootstrap (patients by default) of --compare_base vs each --compare_to
    prediction. Each side may be a SEED SET (comma-separated parquets): the
    resample statistic is then the per-seed metric averaged over seeds (see
    _paired_metrics); a single path is the unchanged single-seed case."""
    import os
    from joblib import Parallel, delayed

    base_paths = _split_paths(args.compare_base)
    name_base = _set_name(base_paths)
    df_base = _load_pred_set(args.compare_base, name_base)
    n_boot = int(args.n_boot)
    n_cores = os.cpu_count() or 1
    n_jobs = n_cores if args.n_jobs < 0 else max(1, args.n_jobs)

    unit, cmap = cm.resolve(args.cluster_unit, args.cluster_map)
    seed_sets = {name_base: base_paths}
    rows = []
    for spec_b in args.compare_to:
        paths_b = _split_paths(spec_b)
        name_b = _set_name(paths_b)
        seed_sets[name_b] = paths_b
        m, pa_cols, pb_cols = _merge_pair_sets(
            df_base, _load_pred_set(spec_b, name_b), name_base, name_b)

        y = (m["y_a"].to_numpy() >= 0.5).astype(int)
        Pa = m[pa_cols].to_numpy(np.float64)   # (n, ka) seed set
        Pb = m[pb_cols].to_numpy(np.float64)   # (n, kb) seed set
        ka, kb = Pa.shape[1], Pb.shape[1]
        stay = m["stay_id"].to_numpy(np.int64)
        clus = cm.cluster_ids(stay, cmap, where=f"compare {name_b}")   # resampling unit

        order = np.argsort(clus, kind="stable")
        uniq, starts = np.unique(clus[order], return_index=True)
        n_clusters = len(uniq)
        n_stays = int(len(np.unique(stay)))
        stay_indices = _stay_index_groups(order, starts)                # per-cluster rows

        # ECE bin edges: fixed per model AND per seed on that seed's full valid
        # sample (same convention as the figure), giving a common grid across
        # resamples.
        with_calib = not args.no_calib
        edges_a = [_quantile_edges(Pa[:, j], args.ece_bins) for j in range(ka)]
        edges_b = [_quantile_edges(Pb[:, j], args.ece_bins) for j in range(kb)]

        if np.unique(y).size < 2:
            raise RuntimeError(f"[{name_b}] valid labels are a single class.")
        # Full-sample per-seed metrics: seed means are the point estimates (the
        # table's main numbers); per-seed values and their SD are reported too.
        seed_a = _seed_metrics(y, Pa, edges=edges_a, with_calib=with_calib)
        seed_b = _seed_metrics(y, Pb, edges=edges_b, with_calib=with_calib)
        point = {
            "auroc_a": float(np.mean(seed_a["auroc"])), "auroc_b": float(np.mean(seed_b["auroc"])),
            "auprc_a": float(np.mean(seed_a["auprc"])), "auprc_b": float(np.mean(seed_b["auprc"])),
            "brier_a": float(np.mean(seed_a["brier"])), "brier_b": float(np.mean(seed_b["brier"])),
            "ece_a": float(np.mean(seed_a["ece"])),     "ece_b": float(np.mean(seed_b["ece"])),
            "slope_a": float(np.mean(seed_a["slope"])), "slope_b": float(np.mean(seed_b["slope"])),
            "int_a": float(np.mean(seed_a["intercept"])), "int_b": float(np.mean(seed_b["intercept"])),
            "citl_a": float(np.mean(seed_a["citl"])), "citl_b": float(np.mean(seed_b["citl"])),
        }

        seeds = np.random.SeedSequence(int(args.boot_seed)).generate_state(n_boot)
        if n_jobs == 1 or n_boot < 256:
            chunks, n_jobs_eff = [seeds], 1
        else:
            n_jobs_eff = n_jobs
            chunks = np.array_split(seeds, min(n_jobs_eff * 8, n_boot))
        print(f"[paired] {name_base} (k={ka}) vs {name_b} (k={kb}): obs={len(y):,} "
              f"stays={n_stays:,} clusters={n_clusters:,} ({unit}) pos_rate={y.mean():.4f} "
              f"n_boot={n_boot} n_jobs={n_jobs_eff} "
              f"calib={'on' if with_calib else 'off'}", flush=True)
        # v2.2 fast path (fast_boot.py): weighted cluster bootstrap on the original rows —
        # same RandomState(seed) draws, same statistics (AUROC/AUPRC/Brier/ECE/CITL agree to
        # ~1e-15 with _paired_boot_chunk; slope/intercept = exact Newton MLE instead of lbfgs).
        import fast_boot as FB
        prep = FB.prepare(y, Pa, Pb, stay_indices, edges_a, edges_b, with_calib)
        results = Parallel(n_jobs=n_jobs_eff, prefer="processes")(
            delayed(FB.paired_boot_chunk)(c, prep) for c in chunks
        )
        cat = lambda k: np.array([v for r in results for v in r[k]], dtype=float)
        d_roc, d_pr, d_bri, d_ece = cat("d_roc"), cat("d_pr"), cat("d_bri"), cat("d_ece")
        ea, eb = cat("ea"), cat("eb")
        sa, sb = cat("sa"), cat("sb")
        ia, ib = cat("ia"), cat("ib")
        ca, cb = cat("ca"), cat("cb")

        def _ci(arr):
            a = np.asarray(arr, dtype=float)
            a = a[np.isfinite(a)]
            if a.size == 0:
                return float("nan"), float("nan")
            return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))

        d_ece_f = d_ece[np.isfinite(d_ece)]
        ece_lo, ece_hi = _ci(d_ece)
        ea_lo, ea_hi = _ci(ea); eb_lo, eb_hi = _ci(eb)
        sa_lo, sa_hi = _ci(sa); sb_lo, sb_hi = _ci(sb)
        ia_lo, ia_hi = _ci(ia); ib_lo, ib_hi = _ci(ib)
        ca_lo, ca_hi = _ci(ca); cb_lo, cb_hi = _ci(cb)

        rows.append({
            "base": name_base, "other": name_b,
            "n_obs": int(len(y)), "n_stays": int(n_stays),
            "cluster_unit": unit, "n_clusters": int(n_clusters),
            "n_boot_valid_roc": int(len(d_roc)),
            "n_boot_valid_pr": int(len(d_pr)),
            "n_boot_valid_brier": int(len(d_bri)),
            "auroc_base": point["auroc_a"], "auroc_other": point["auroc_b"],
            "auprc_base": point["auprc_a"], "auprc_other": point["auprc_b"],
            "brier_base": point["brier_a"], "brier_other": point["brier_b"],
            "d_auroc": point["auroc_a"] - point["auroc_b"],
            "d_auroc_ci_lo": float(np.percentile(d_roc, 2.5)) if len(d_roc) else float("nan"),
            "d_auroc_ci_hi": float(np.percentile(d_roc, 97.5)) if len(d_roc) else float("nan"),
            "d_auroc_p": _boot_pvalue(d_roc),
            "d_auprc": point["auprc_a"] - point["auprc_b"],
            "d_auprc_ci_lo": float(np.percentile(d_pr, 2.5)) if len(d_pr) else float("nan"),
            "d_auprc_ci_hi": float(np.percentile(d_pr, 97.5)) if len(d_pr) else float("nan"),
            "d_auprc_p": _boot_pvalue(d_pr),
            # Brier is lower-better: Δ < 0 means base is superior.
            "d_brier": point["brier_a"] - point["brier_b"],
            "d_brier_ci_lo": float(np.percentile(d_bri, 2.5)) if len(d_bri) else float("nan"),
            "d_brier_ci_hi": float(np.percentile(d_bri, 97.5)) if len(d_bri) else float("nan"),
            "d_brier_p": _boot_pvalue(d_bri),
            # ECE is lower-better: Δ < 0 means base is superior (same convention as Brier).
            # Per-model ECE point + cluster-bootstrap 95% CI (from the same paired resample).
            "ece_base": point["ece_a"], "ece_base_ci_lo": ea_lo, "ece_base_ci_hi": ea_hi,
            "ece_other": point["ece_b"], "ece_other_ci_lo": eb_lo, "ece_other_ci_hi": eb_hi,
            "d_ece": point["ece_a"] - point["ece_b"],
            "d_ece_ci_lo": ece_lo, "d_ece_ci_hi": ece_hi,
            "d_ece_p": _boot_pvalue(d_ece_f),
            "n_boot_valid_ece": int(d_ece_f.size),
            # calib slope (target 1) / CITL (target 0) / joint intercept: two-sided
            # target, so per-model point + CI rather than a Δ test. intercept_* is the
            # joint intercept (fit with slope; not CITL); citl_* is CITL (v2.1 F8).
            "slope_base": point["slope_a"], "slope_base_ci_lo": sa_lo, "slope_base_ci_hi": sa_hi,
            "slope_other": point["slope_b"], "slope_other_ci_lo": sb_lo, "slope_other_ci_hi": sb_hi,
            "intercept_base": point["int_a"], "intercept_base_ci_lo": ia_lo, "intercept_base_ci_hi": ia_hi,
            "intercept_other": point["int_b"], "intercept_other_ci_lo": ib_lo, "intercept_other_ci_hi": ib_hi,
            "citl_base": point["citl_a"], "citl_base_ci_lo": ca_lo, "citl_base_ci_hi": ca_hi,
            "citl_other": point["citl_b"], "citl_other_ci_lo": cb_lo, "citl_other_ci_hi": cb_hi,
            # Seed-set provenance + per-seed spread of the point estimates
            # (k=1: one-element lists, std 0 — the point values above are then
            # identical to the previous single-seed output).
            "n_seeds_base": int(ka), "n_seeds_other": int(kb),
            "seeds_base": [_seed_of(p) for p in base_paths],
            "seeds_other": [_seed_of(p) for p in paths_b],
            "pred_paths_base": list(base_paths),
            "pred_paths_other": list(paths_b),
            "auroc_base_by_seed": seed_a["auroc"],
            "auroc_base_seed_std": float(np.std(seed_a["auroc"])),
            "auroc_other_by_seed": seed_b["auroc"],
            "auroc_other_seed_std": float(np.std(seed_b["auroc"])),
            "auprc_base_by_seed": seed_a["auprc"],
            "auprc_base_seed_std": float(np.std(seed_a["auprc"])),
            "auprc_other_by_seed": seed_b["auprc"],
            "auprc_other_seed_std": float(np.std(seed_b["auprc"])),
            "brier_base_by_seed": seed_a["brier"],
            "brier_base_seed_std": float(np.std(seed_a["brier"])),
            "brier_other_by_seed": seed_b["brier"],
            "brier_other_seed_std": float(np.std(seed_b["brier"])),
            "ece_base_by_seed": seed_a["ece"],
            "ece_base_seed_std": float(np.std(seed_a["ece"])),
            "ece_other_by_seed": seed_b["ece"],
            "ece_other_seed_std": float(np.std(seed_b["ece"])),
            "slope_base_by_seed": seed_a["slope"],
            "slope_base_seed_std": float(np.std(seed_a["slope"])),
            "slope_other_by_seed": seed_b["slope"],
            "slope_other_seed_std": float(np.std(seed_b["slope"])),
            "intercept_base_by_seed": seed_a["intercept"],
            "intercept_base_seed_std": float(np.std(seed_a["intercept"])),
            "intercept_other_by_seed": seed_b["intercept"],
            "intercept_other_seed_std": float(np.std(seed_b["intercept"])),
            "citl_base_by_seed": seed_a["citl"],
            "citl_base_seed_std": float(np.std(seed_a["citl"])),
            "citl_other_by_seed": seed_b["citl"],
            "citl_other_seed_std": float(np.std(seed_b["citl"])),
        })

    # Bonferroni correction (family = --compare_to set, applied independently per metric).
    # Directional metrics (AUROC/AUPRC/Brier/ECE) only; slope/intercept report CI, no p.
    # --multiplicity none (pre-specified exploratory comparisons, e.g. H3(c)):
    # no adjusted p is produced at all, only the raw p.
    bonf = args.multiplicity == "bonferroni"
    for key in ("d_auroc_p", "d_auprc_p", "d_brier_p", "d_ece_p"):
        adj = _bonferroni([r[key] for r in rows]) if bonf else [float("nan")] * len(rows)
        for r, a in zip(rows, adj):
            if bonf:
                r[key + "_bonf"] = a
    pb = (lambda r, k: f" p_bonf={r[k + '_bonf']:.4f}") if bonf else (lambda r, k: "")

    print("\n" + "=" * 94)
    print(f"  PAIRED {cm.method_name(unit).upper()}  (base={name_base}, "
          f"n_boot={n_boot}, seed={int(args.boot_seed)}, percentile 95% CI)")
    print("=" * 94)
    for r in rows:
        print(f"  vs {r['other']}")
        print(f"    AUROC {r['auroc_base']:.4f} vs {r['auroc_other']:.4f} | "
              f"Δ={r['d_auroc']:+.4f} "
              f"({r['d_auroc_ci_lo']:+.4f}, {r['d_auroc_ci_hi']:+.4f}) | "
              f"p={r['d_auroc_p']:.4f}" + pb(r, "d_auroc_p"))
        print(f"    AUPRC {r['auprc_base']:.4f} vs {r['auprc_other']:.4f} | "
              f"Δ={r['d_auprc']:+.4f} "
              f"({r['d_auprc_ci_lo']:+.4f}, {r['d_auprc_ci_hi']:+.4f}) | "
              f"p={r['d_auprc_p']:.4f}" + pb(r, "d_auprc_p"))
        print(f"    Brier {r['brier_base']:.4f} vs {r['brier_other']:.4f} | "
              f"Δ={r['d_brier']:+.4f} "
              f"({r['d_brier_ci_lo']:+.4f}, {r['d_brier_ci_hi']:+.4f}) | "
              f"p={r['d_brier_p']:.4f}" + pb(r, "d_brier_p"))
        print(f"    ECE   {r['ece_base']:.4f} vs {r['ece_other']:.4f} | "
              f"Δ={r['d_ece']:+.4f} "
              f"({r['d_ece_ci_lo']:+.4f}, {r['d_ece_ci_hi']:+.4f}) | "
              f"p={r['d_ece_p']:.4f}" + pb(r, "d_ece_p"))
        print(f"    ECE(per-model) base {r['ece_base']:.4f} "
              f"({r['ece_base_ci_lo']:.4f}, {r['ece_base_ci_hi']:.4f}) | "
              f"other {r['ece_other']:.4f} "
              f"({r['ece_other_ci_lo']:.4f}, {r['ece_other_ci_hi']:.4f})")
        print(f"    Slope     base {r['slope_base']:.4f} "
              f"({r['slope_base_ci_lo']:.4f}, {r['slope_base_ci_hi']:.4f}) | "
              f"other {r['slope_other']:.4f} "
              f"({r['slope_other_ci_lo']:.4f}, {r['slope_other_ci_hi']:.4f})  [target 1]")
        print(f"    CITL      base {r['citl_base']:+.4f} "
              f"({r['citl_base_ci_lo']:+.4f}, {r['citl_base_ci_hi']:+.4f}) | "
              f"other {r['citl_other']:+.4f} "
              f"({r['citl_other_ci_lo']:+.4f}, {r['citl_other_ci_hi']:+.4f})  [target 0]")
        print(f"    Joint intercept (fit with slope; not CITL) base {r['intercept_base']:+.4f} "
              f"({r['intercept_base_ci_lo']:+.4f}, {r['intercept_base_ci_hi']:+.4f}) | "
              f"other {r['intercept_other']:+.4f} "
              f"({r['intercept_other_ci_lo']:+.4f}, {r['intercept_other_ci_hi']:+.4f})")
    print("-" * 94)
    print("  Δ = base - other.  Base is superior when AUROC/AUPRC Δ>0 and Brier/ECE Δ<0.")
    print("  slope (target 1) / CITL (target 0) are two-sided-target: per-model CI only.")
    print("  CITL > 0: under-prediction; < 0: over-prediction.")
    print("=" * 94)

    if args.compare_out:
        import json
        payload = {
            "method": f"paired {cm.method_name(unit)} (percentile CI); "
                      + ("Bonferroni multiple-comparison correction" if bonf
                         else "no multiplicity correction"),
            "cluster_unit": unit, "cluster_map": args.cluster_map,
            "n_clusters": int(rows[0]["n_clusters"]) if rows else None,
            "n_stays": int(rows[0]["n_stays"]) if rows else None,
            "family": args.compare_family,
            "multiplicity": args.multiplicity,
            "metrics": ["auroc", "auprc", "brier", "ece"],
            "calibration_reported": ["calib_slope", "citl", "calib_intercept (joint)"],
            "delta_convention": ("delta = base - other; AUROC/AUPRC higher-better, "
                                 "Brier/ECE lower-better; slope (target 1) / CITL (target 0) / "
                                 "joint intercept reported as per-model point + CI (no delta test)"),
            "ece_bins": int(args.ece_bins),
            "ece_binning": "per-model quantile edges fixed on full valid sample",
            "calib_definition": ("logistic regression y ~ a + b*logit(clip(p,1e-6,1-1e-6)); "
                                 "b = slope (target 1); a = intercept_* = joint intercept "
                                 "(fit with slope; not CITL)"),
            "citl_definition": ("citl_* = a in y ~ offset(logit(clip(p))) + a (slope fixed at 1), "
                                "root of sum(sigmoid(logit p + a) - y) = 0; target 0; "
                                ">0 under-prediction, <0 over-prediction"),
            "n_boot": n_boot, "boot_seed": int(args.boot_seed),
            "correction": args.multiplicity,
            "family_scope": "per-metric across the --compare_to comparisons",
            "family_size_per_metric": len(rows),
            "bonferroni_family": [r["other"] for r in rows] if bonf else [],
            # Seed-set provenance: per-model input parquets and the aggregation
            # rule. Point estimates are per-seed metrics on the full valid
            # sample averaged over seeds; each bootstrap resample draws ONE
            # cluster index set and averages the per-seed metrics computed
            # on it (NOT metrics of seed-averaged probabilities). Single-path
            # inputs (k=1) reproduce the previous single-seed output.
            "seed_aggregation": "per-resample per-seed metric, then mean",
            "bootstrap_impl": "fast_boot weighted cluster bootstrap (same draws; slope/intercept by Newton MLE)",
            "seed_sets": seed_sets,
            "comparisons": rows,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.compare_out)), exist_ok=True)
        with open(args.compare_out, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"[saved] {args.compare_out}")


# =========================================================================
# Per-model external-test metrics (reproduces summary.json's external_test block)
# =========================================================================
# The *_eval stage writes per-model AUROC/AUPRC/Brier + 95% bootstrap CI into
# <out_dir>/summary.json (resampling stays — a training-time diagnostic), but it
# needs the Optuna study DB and retrains the final model. This mode recomputes
# the block straight from the prediction parquet with the same percentile CI and
# default seed as model_base._bootstrap_chunk; v2.1 (F6) resamples PATIENTS
# (--cluster_map). With --cluster_unit stay it reproduces summary.json exactly.
# The paper's numbers come from this mode, not from summary.json.
#
# Equivalence of the input: eval pools timepoints where
# seq_mask * time_mask * y_mask > 0.5, which is exactly the y_valid == 1 subset
# stored in the prediction parquet — the same basis the export [check] line uses.
def _metrics_boot_chunk(seeds, y, P, stay_indices, n_stays):
    """One bootstrap chunk — mirrors model_base._bootstrap_chunk, with the
    resampling unit = cluster (stay_indices: per-cluster rows, n_stays: #clusters).

    P is an (n, k) SEED-SET matrix: each resample draws ONE cluster index
    set and records the per-seed metric averaged over seeds (k=1 reproduces
    the previous single-seed numbers exactly)."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    k = P.shape[1]
    pr, roc, brier, citl = [], [], [], []
    for s in seeds:
        rng = np.random.RandomState(int(s))
        sampled_stay_idx = rng.randint(0, n_stays, size=n_stays)
        sampled_obs_idx = np.concatenate(stay_indices[sampled_stay_idx])
        y_b, P_b = y[sampled_obs_idx], P[sampled_obs_idx]
        if y_b.sum() == 0 or y_b.sum() == len(y_b):
            continue
        pr.append(float(np.mean(
            [average_precision_score(y_b, P_b[:, j]) for j in range(k)])))
        try:
            roc.append(float(np.mean(
                [roc_auc_score(y_b, P_b[:, j]) for j in range(k)])))
        except ValueError:
            pass
        brier.append(float(np.mean(
            [np.mean((P_b[:, j] - y_b) ** 2) for j in range(k)])))
        citl.append(float(np.mean([_calib_citl(y_b, P_b[:, j]) for j in range(k)])))
    return pr, roc, brier, citl


def per_model_metrics(args):
    """Per-model test-set metrics + cluster (patient) bootstrap CI, from preds parquets."""
    import json
    import os

    from joblib import Parallel, delayed
    from sklearn.metrics import average_precision_score, roc_auc_score

    n_boot = int(args.n_boot)
    seed = int(args.boot_seed)
    n_jobs = int(args.n_jobs)

    unit, cmap = cm.resolve(args.cluster_unit, args.cluster_map)
    out = {
        "method": f"{cm.method_name(unit)} (percentile 95% CI)",
        "cluster_unit": unit, "cluster_map": args.cluster_map,
        "source": "prediction parquet (y_valid == 1 subset)",
        "equivalent_to": "summary.json -> external_test (written by the *_eval stage)",
        # Seed sets (key=path1,path2,...): point = per-seed metric on the full
        # sample averaged over seeds; each resample averages the per-seed
        # metrics computed on ONE shared cluster index set. Single-path
        # inputs (k=1) reproduce the previous single-seed output.
        "seed_aggregation": "per-resample per-seed metric, then mean",
        "bootstrap_impl": "fast_boot weighted cluster bootstrap (same draws)",
        "citl_definition": ("a in y ~ offset(logit(clip(p,1e-6,1-1e-6))) + a; target 0; "
                            ">0 under-prediction, <0 over-prediction"),
        "n_boot": n_boot,
        "boot_seed": seed,
        "models": {},
    }

    for spec in args.metrics_pred:
        if "=" not in spec:
            raise SystemExit(f"--metrics_pred expects key=path[,path2,...], got: {spec}")
        key, path = spec.split("=", 1)
        paths = _split_paths(path)
        df = _load_pred_set(path, key)
        df = df[df["y_valid"].to_numpy() == 1]
        p_cols = _pred_cols(df)
        k = len(p_cols)

        y = (df["y"].to_numpy() >= 0.5).astype(float)
        P = df[p_cols].to_numpy().astype(float)   # (n, k) seed set
        stay_ids = df["stay_id"].to_numpy()
        clus = cm.cluster_ids(stay_ids, cmap, where=f"metrics {key}")   # resampling unit

        uniq = np.unique(clus)
        n_clusters = len(uniq)
        n_stays = int(len(np.unique(stay_ids)))
        _groups = [np.where(clus == sid)[0] for sid in uniq]
        stay_indices = np.empty(len(_groups), dtype=object)
        for _i, _g in enumerate(_groups):
            stay_indices[_i] = _g

        # Point estimates: per-seed metric on the full valid sample, then the
        # seed mean (the table's main number); per-seed values + SD alongside.
        two_class = np.unique(y).size >= 2
        pr_seeds = [float(average_precision_score(y, P[:, j])) if two_class else float("nan")
                    for j in range(k)]
        roc_seeds = [float(roc_auc_score(y, P[:, j])) if two_class else float("nan")
                     for j in range(k)]
        bri_seeds = [float(np.mean((P[:, j] - y) ** 2)) if y.size else float("nan")
                     for j in range(k)]
        citl_seeds = [_calib_citl(y, P[:, j]) for j in range(k)]
        point = {
            "n_obs": int(y.size),
            "n_stays": int(n_stays),
            "cluster_unit": unit, "n_clusters": int(n_clusters),
            "event_rate": float(y.mean()) if y.size else float("nan"),
            "pr_auc": float(np.mean(pr_seeds)),
            "roc_auc": float(np.mean(roc_seeds)),
            "brier": float(np.mean(bri_seeds)),
            "citl": float(np.mean(citl_seeds)),    # v2.1 F8 (target 0; >0 under-prediction)
        }

        child_seeds = np.random.SeedSequence(seed).generate_state(n_boot)
        n_cores = os.cpu_count() or 1
        n_jobs_eff = n_cores if n_jobs < 0 else max(1, n_jobs)
        if n_jobs_eff == 1 or n_boot < 256:
            chunks, n_jobs_eff = [child_seeds], 1
        else:
            chunks = np.array_split(child_seeds, min(n_jobs_eff * 8, n_boot))

        print(f"[metrics] {key} (k={k}): obs={point['n_obs']:,} stays={n_stays:,} "
              f"clusters={n_clusters:,} ({unit}) "
              f"event_rate={point['event_rate']:.4f} n_boot={n_boot} "
              f"n_jobs={n_jobs_eff}", flush=True)

        # v2.2 fast path (fast_boot.py): same draws / statistics as _metrics_boot_chunk (~1e-15)
        import fast_boot as FB
        prep = FB.prepare_single(y, P, stay_indices)
        results = Parallel(n_jobs=n_jobs_eff, prefer="processes")(
            delayed(FB.metrics_boot_chunk)(c, prep) for c in chunks
        )
        pr = [v for r in results for v in r[0]]
        roc = [v for r in results for v in r[1]]
        bri = [v for r in results for v in r[2]]
        cit = [v for r in results for v in r[3] if np.isfinite(v)]

        def _pct(a, q):
            return float(np.percentile(a, q)) if len(a) else float("nan")

        point.update({
            "pr_auc_ci_lo": _pct(pr, 2.5),   "pr_auc_ci_hi": _pct(pr, 97.5),
            "roc_auc_ci_lo": _pct(roc, 2.5), "roc_auc_ci_hi": _pct(roc, 97.5),
            "brier_ci_lo": _pct(bri, 2.5),   "brier_ci_hi": _pct(bri, 97.5),
            "citl_ci_lo": _pct(cit, 2.5),    "citl_ci_hi": _pct(cit, 97.5),
            "n_boot_valid_pr": len(pr),
            "n_boot_valid_roc": len(roc),
            "n_boot_valid_brier": len(bri),
            "pred_path": path,
            # Seed-set provenance + per-seed spread (k=1: one-element lists,
            # std 0; the point values above then match the previous output).
            "n_seeds": int(k),
            "seeds": [_seed_of(p_) for p_ in paths],
            "pred_paths": list(paths),
            "pr_auc_by_seed": pr_seeds,   "pr_auc_seed_std": float(np.std(pr_seeds)),
            "roc_auc_by_seed": roc_seeds, "roc_auc_seed_std": float(np.std(roc_seeds)),
            "brier_by_seed": bri_seeds,   "brier_seed_std": float(np.std(bri_seeds)),
            "citl_by_seed": citl_seeds,   "citl_seed_std": float(np.std(citl_seeds)),
        })
        out["models"][key] = point

    print("\n" + "=" * 78)
    print(f"  PER-MODEL EXTERNAL TEST  (n_boot={n_boot}, seed={seed}, percentile 95% CI)")
    print("=" * 78)
    print(f"  {'model':<14}{'AUROC':<24}{'AUPRC':<24}{'Brier':<24}{'CITL'}")
    for key, m in out["models"].items():
        print(f"  {key:<14}"
              f"{m['roc_auc']:.4f} ({m['roc_auc_ci_lo']:.4f}, {m['roc_auc_ci_hi']:.4f})  "
              f"{m['pr_auc']:.4f} ({m['pr_auc_ci_lo']:.4f}, {m['pr_auc_ci_hi']:.4f})  "
              f"{m['brier']:.4f} ({m['brier_ci_lo']:.4f}, {m['brier_ci_hi']:.4f})  "
              f"{m['citl']:+.4f} ({m['citl_ci_lo']:+.4f}, {m['citl_ci_hi']:+.4f})")
    print("=" * 78)
    print("  CITL: target 0, >0 under-prediction. ECE, calibration slope and the joint")
    print("  intercept (per-model point + CI) are in the paired-comparison JSON.")

    if args.metrics_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.metrics_out)), exist_ok=True)
        with open(args.metrics_out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"[saved] {args.metrics_out}")


def main():
    ap = argparse.ArgumentParser()
    # -- export mode --
    import model_registry
    ap.add_argument("--model", choices=sorted(model_registry.ARMS))
    ap.add_argument("--split", choices=("external", "internal"), default="external",
                    help="held-out set to score: external (eICU) or internal (MIMIC-IV)")
    ap.add_argument("--folds_dir")
    ap.add_argument("--ckpt", help="path to final_model/final_best.pt")
    ap.add_argument("--out")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch_size", type=int, default=0, help="0 uses the cfg default")
    # -- paired comparison mode --
    ap.add_argument("--compare_base",
                    help="reference model prediction parquet (e.g. proposed model); "
                         "when given, runs in comparison mode. A comma-separated "
                         "list (p_s1.parquet,p_s2.parquet,...) is treated as a "
                         "SEED SET and aggregated as per-resample per-seed "
                         "metric, then mean")
    ap.add_argument("--compare_to", nargs="+", default=[],
                    help="prediction parquets to compare against "
                         "(Bonferroni correction family, per metric). Each "
                         "entry may be a comma-separated seed set")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--boot_seed", type=int, default=42)
    ap.add_argument("--n_jobs", type=int, default=-1, help="-1=all cores, 1=serial")
    ap.add_argument("--ece_bins", type=int, default=20,
                    help="number of equal-frequency ECE bins "
                         "(match plot_calibration for figure/table consistency)")
    ap.add_argument("--no_calib", action="store_true",
                    help="skip slope/joint-intercept bootstrap (cheaper; ECE and CITL are still produced)")
    ap.add_argument("--compare_out", default=None,
                    help="path to save the comparison JSON (optional)")
    ap.add_argument("--compare_family", default="main",
                    help="family label written to the comparison JSON "
                         "(e.g. main_x3, H3c_exploratory, H4_recalib)")
    ap.add_argument("--multiplicity", choices=("bonferroni", "none"), default="bonferroni",
                    help="bonferroni (default): adjust p per metric across --compare_to; "
                         "none: pre-specified exploratory comparison, raw p only")
    # -- per-model metrics mode --
    ap.add_argument("--metrics_pred", nargs="+", default=[], metavar="KEY=PATH[,PATH2,...]",
                    help="per-model test-set metrics + cluster (patient) bootstrap CI "
                         "from prediction parquets (e.g. grgrud_markov=artifacts_v2/preds/"
                         "external/preds_grgrud_markov_s1.parquet); reproduces summary.json's "
                         "external_test / internal_test block without retraining. A comma-"
                         "separated path list per key is treated as a SEED SET "
                         "(per-resample per-seed metric, then mean)")
    ap.add_argument("--metrics_out", default=None,
                    help="path to save the per-model metrics JSON (optional)")
    cm.add_cluster_args(ap)        # v2.1 F6: --cluster_unit / --cluster_map (compare + metrics)
    args = ap.parse_args()

    if args.metrics_pred:
        per_model_metrics(args)
        return
    if args.compare_base:
        if not args.compare_to:
            ap.error("--compare_base must be used together with --compare_to.")
        compare(args)
        return
    for name in ("model", "folds_dir", "ckpt", "out"):
        if not getattr(args, name):
            ap.error(f"export mode requires --{name}.")
    export(args)


if __name__ == "__main__":
    main()
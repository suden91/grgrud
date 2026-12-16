#!/usr/bin/env python3
"""
shift_interaction.py — is the proposed model's advantage SPECIFIC to the
distribution shift?  (not reported in the paper)

For each comparator b and metric m:
    Δ_int = m(base) − m(b) on the MIMIC-IV internal test   (no shift)
    Δ_ext = m(base) − m(b) on the eICU-CRD external test    (shift)
    DiD   = Δ_ext − Δ_int
A DiD different from 0 is the evidence for a shift-specific effect; a Δ that is
the same in both sets is a general (in-domain) effect.

Uncertainty: the two test sets contain different patients, so each set gets its
own patient-level cluster bootstrap (v2.1 F6: --cluster_map_internal /
--cluster_map_external = folds/groups/cluster_<split>.parquet; --cluster_unit
stay only on explicit request) with INDEPENDENT resample streams; replicate b
of DiD = Δ_ext[b] − Δ_int[b]. Seed sets are handled exactly as in
export_timepoint_predictions.py: per resample, per-seed metric, then the mean.

Metrics: auroc, auprc (higher better), brier, ece (lower better) and
ipa = 1 − Brier / (ȳ(1−ȳ)) (index of prediction accuracy, higher better).
Raw Brier/ECE scale with prevalence, and MIMIC-IV and eICU differ in prevalence,
so ΔBrier's DiD is partly a prevalence artefact; ΔIPA removes that scale
(Δipa = −ΔBrier / (ȳ(1−ȳ)) within a resample).

Bonferroni: applied per metric across the --others given in ONE call
(the pipeline calls this once for the 4 main comparators and once per
recalibrated comparator, matching the paired-compare families).

Usage:
  python shift_interaction.py --preds_root artifacts_v2/preds --base grgrud_markov \
      --others grud grud_fc grgrud cwlstm --seeds 1 2 3 4 5 \
      --n_boot 2000 --boot_seed 42 --n_jobs 10 \
      --cluster_map_internal artifacts_v2/folds/groups/cluster_internal.parquet \
      --cluster_map_external artifacts_v2/folds/groups/cluster_external.parquet \
      --out artifacts_v2/compare/shift_interaction.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

import cluster_map as cm
from export_timepoint_predictions import (
    _boot_pvalue,
    _bonferroni,
    _load_pred_set,
    _merge_pair_sets,
    _paired_metrics,
    _quantile_edges,
    _stay_index_groups,
)

METRICS = ("auroc", "auprc", "brier", "ece", "ipa")
SPLITS = ("internal", "external")
EXT_STREAM_OFFSET = 1_000_000   # external resample seeds = boot_seed + offset + i


def _seed_list(root, split, key, seeds):
    paths = [os.path.join(root, split, f"preds_{key}_s{s}.parquet") for s in seeds]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"missing prediction parquets: {missing[:3]}")
    return ",".join(paths)


def _deltas(y, Pa, Pb, ea, eb):
    mm = _paired_metrics(y, Pa, Pb, edges_a=ea, edges_b=eb, with_calib=False)
    if mm is None:
        return None
    ybar = float(np.mean(y))
    b0 = ybar * (1.0 - ybar)
    return {
        "auroc": mm["auroc_a"] - mm["auroc_b"],
        "auprc": mm["auprc_a"] - mm["auprc_b"],
        "brier": mm["brier_a"] - mm["brier_b"],
        "ece": mm["ece_a"] - mm["ece_b"],
        "ipa": (mm["brier_b"] - mm["brier_a"]) / b0 if b0 > 0 else float("nan"),
        "_prev": ybar,
    }


def _boot_chunk(seeds, y, Pa, Pb, stay_indices, n_stays, ea, eb):
    out = {m: [] for m in METRICS}
    for s in seeds:
        rng = np.random.RandomState(int(s))
        idx = np.concatenate(stay_indices[rng.randint(0, n_stays, size=n_stays)])
        d = _deltas(y[idx], Pa[idx], Pb[idx], ea, eb)
        if d is None:
            for m in METRICS:
                out[m].append(np.nan)
            continue
        for m in METRICS:
            out[m].append(d[m])
    return out


def _split_deltas(root, split, base, other, seeds, n_boot, boot_seed, n_jobs, ece_bins,
                  cmap=None, unit="stay", cmap_path=None):
    from joblib import Parallel, delayed
    da = _load_pred_set(_seed_list(root, split, base, seeds), base)
    db = _load_pred_set(_seed_list(root, split, other, seeds), other)
    m, pa, pb = _merge_pair_sets(da, db, base, other)
    y = (m["y_a"].to_numpy() >= 0.5).astype(int)
    Pa, Pb = m[pa].to_numpy(np.float64), m[pb].to_numpy(np.float64)
    ea = [_quantile_edges(Pa[:, j], ece_bins) for j in range(Pa.shape[1])]
    eb = [_quantile_edges(Pb[:, j], ece_bins) for j in range(Pb.shape[1])]
    stay = m["stay_id"].to_numpy(np.int64)
    clus = cm.cluster_ids(stay, cmap, where=f"shift {split} {other}")   # resampling unit
    order = np.argsort(clus, kind="stable")
    uniq, starts = np.unique(clus[order], return_index=True)
    stay_indices = _stay_index_groups(order, starts)                    # per-cluster rows
    point = _deltas(y, Pa, Pb, ea, eb)
    rs = np.arange(n_boot) + int(boot_seed) + (EXT_STREAM_OFFSET if split == "external" else 0)
    chunks = np.array_split(rs, max(1, n_jobs))
    res = Parallel(n_jobs=n_jobs)(delayed(_boot_chunk)(c, y, Pa, Pb, stay_indices, len(uniq), ea, eb)
                                  for c in chunks if len(c))
    boot = {k: np.concatenate([np.asarray(r[k], float) for r in res]) for k in METRICS}
    info = {"stays": int(len(np.unique(stay))), "timepoints": int(len(y)),
            "prevalence": float(point["_prev"]), **cm.cluster_info(unit, cmap_path, clus, stay)}
    return point, boot, info


def _ci(x):
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return [float("nan"), float("nan")]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds_root", required=True, help="dir containing internal/ and external/")
    ap.add_argument("--base", default="grgrud_markov")
    ap.add_argument("--others", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--boot_seed", type=int, default=42)
    ap.add_argument("--n_jobs", type=int, default=4)
    ap.add_argument("--ece_bins", type=int, default=20)
    ap.add_argument("--out", required=True)
    cm.add_cluster_args(ap, per_split=True)
    a = ap.parse_args()
    cmaps = {}
    for split in SPLITS:
        path = getattr(a, f"cluster_map_{split}")
        cmaps[split] = (path, cm.resolve(a.cluster_unit, path)[1])

    rows = []
    for other in a.others:
        row = {"base": a.base, "other": other}
        boots = {}
        for split in SPLITS:
            point, boot, info = _split_deltas(a.preds_root, split, a.base, other, a.seeds,
                                              a.n_boot, a.boot_seed, a.n_jobs, a.ece_bins,
                                              cmap=cmaps[split][1], unit=a.cluster_unit,
                                              cmap_path=cmaps[split][0])
            boots[split] = boot
            row[split] = {"info": info,
                          **{m: {"delta": float(point[m]), "ci": _ci(boot[m]),
                                 "p": _boot_pvalue(boot[m][np.isfinite(boot[m])])}
                             for m in METRICS}}
        row["did"] = {}
        for m in METRICS:
            n = min(len(boots["internal"][m]), len(boots["external"][m]))
            d = boots["external"][m][:n] - boots["internal"][m][:n]
            d = d[np.isfinite(d)]
            row["did"][m] = {"did": row["external"][m]["delta"] - row["internal"][m]["delta"],
                             "ci": _ci(d), "p": _boot_pvalue(d), "n_boot_used": int(len(d))}
        rows.append(row)
    for m in METRICS:   # Bonferroni per metric across the comparators of this call
        adj = _bonferroni([r["did"][m]["p"] for r in rows])
        for r, pa in zip(rows, adj):
            r["did"][m]["p_bonf"] = pa
    out = {"base": a.base, "others": a.others, "seeds": a.seeds, "n_boot": a.n_boot,
           "boot_seed": a.boot_seed, "ext_stream_offset": EXT_STREAM_OFFSET,
           "method": cm.method_name(a.cluster_unit) + ", independent per test set",
           "cluster_unit": a.cluster_unit,
           "cluster_maps": {sp: cmaps[sp][0] for sp in SPLITS},
           "delta_convention": "base - other (auroc/auprc/ipa: >0 favours base; brier/ece: <0 favours base)",
           "did_convention": "Delta_external - Delta_internal",
           "family": f"Bonferroni per metric across {len(a.others)} comparator(s)",
           "rows": rows}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    for r in rows:
        print(f"\n== {a.base} vs {r['other']}")
        for m in METRICS:
            di, de, dd = r["internal"][m], r["external"][m], r["did"][m]
            print(f"  {m:6s} Δint {di['delta']:+.4f} [{di['ci'][0]:+.4f},{di['ci'][1]:+.4f}] | "
                  f"Δext {de['delta']:+.4f} [{de['ci'][0]:+.4f},{de['ci'][1]:+.4f}] | "
                  f"DiD {dd['did']:+.4f} [{dd['ci'][0]:+.4f},{dd['ci'][1]:+.4f}] "
                  f"p={dd['p']:.4f} p_bonf={dd['p_bonf']:.4f}")
    print(f"[saved] {a.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""verify_fast_metrics.py — REAL external data, one model (grud, 5 seeds): a few resamples with the old
_metrics_boot_chunk and with fast_boot.metrics_boot_chunk (same seeds); prints time + max |old-new|.
Read-only.   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python verify_fast_metrics.py --n 3
"""
import argparse, time
import numpy as np
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root on sys.path (run from tests/)
import export_timepoint_predictions as E
import cluster_map as cm
import fast_boot as FB

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=3); ap.add_argument("--root", default="artifacts_v2")
ap.add_argument("--key", default="grud"); a = ap.parse_args()
P = f"{a.root}/preds/external"
paths = ",".join(f"{P}/preds_{a.key}_s{s}.parquet" for s in (1, 2, 3, 4, 5))
unit, cmap = cm.resolve("patient", f"{a.root}/folds/groups/cluster_external.parquet")
df = E._load_pred_set(paths, a.key); df = df[df["y_valid"].to_numpy() == 1]
p_cols = E._pred_cols(df)
y = (df["y"].to_numpy() >= 0.5).astype(float); M = df[p_cols].to_numpy().astype(float)
stay_ids = df["stay_id"].to_numpy(); clus = cm.cluster_ids(stay_ids, cmap, where="verify")
uniq = np.unique(clus)
groups = np.empty(len(uniq), dtype=object)
for i, sid in enumerate(uniq): groups[i] = np.where(clus == sid)[0]
seeds = np.random.SeedSequence(42).generate_state(5000)[: a.n]
t = time.time(); prep = FB.prepare_single(y, M, groups); tp = time.time() - t
t = time.time(); new = FB.metrics_boot_chunk(seeds, prep); tn = (time.time() - t) / a.n
t = time.time(); old = E._metrics_boot_chunk(seeds, y, M, groups, len(uniq)); to = (time.time() - t) / a.n
print(f"old {to:.1f}s/resample   new {tn:.1f}s/resample   x{to/tn:.1f}   (prepare once {tp:.0f}s)")
for name, o, nw in zip(("pr", "roc", "brier", "citl"), old, new):
    print(f"  {name:6s} n_old={len(o)} n_new={len(nw)} max|old-new| = {np.max(np.abs(np.array(o) - np.array(nw))):.2e}")
print("expected: all ~1e-15 (pr/roc/brier exact-integer arithmetic; citl same Newton root)")

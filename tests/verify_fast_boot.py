#!/usr/bin/env python3
"""verify_fast_boot.py — on the REAL external data, run 2 resamples with the old
_paired_boot_chunk and with fast_boot.paired_boot_chunk (same seeds) and print
time + max |old - new| per output. Read-only (touches no artifacts).

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python verify_fast_boot.py --n 2
"""
import argparse, time
import numpy as np
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root on sys.path (run from tests/)
import export_timepoint_predictions as E
import cluster_map as cm
import fast_boot as FB

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=2)
ap.add_argument("--root", default="artifacts_v2")
a = ap.parse_args()
P = f"{a.root}/preds/external"
L = lambda k: ",".join(f"{P}/preds_{k}_s{s}.parquet" for s in (1, 2, 3, 4, 5))

unit, cmap = cm.resolve("patient", f"{a.root}/folds/groups/cluster_external.parquet")
da = E._load_pred_set(L("grgrud_markov"), "base"); db = E._load_pred_set(L("grud"), "grud")
m, pa, pb = E._merge_pair_sets(da, db, "base", "grud")
y = (m["y_a"].to_numpy() >= 0.5).astype(int)
Pa = m[pa].to_numpy(np.float64); Pb = m[pb].to_numpy(np.float64)
clus = cm.cluster_ids(m["stay_id"].to_numpy(np.int64), cmap, where="verify")
order = np.argsort(clus, kind="stable"); uniq, starts = np.unique(clus[order], return_index=True)
groups = E._stay_index_groups(order, starts)
ea = [E._quantile_edges(Pa[:, j], 20) for j in range(Pa.shape[1])]
eb = [E._quantile_edges(Pb[:, j], 20) for j in range(Pb.shape[1])]
seeds = np.random.SeedSequence(42).generate_state(5000)[: a.n]

t = time.time(); prep = FB.prepare(y, Pa, Pb, groups, ea, eb, True); tp = time.time() - t
t = time.time(); new = FB.paired_boot_chunk(seeds, prep); tn = (time.time() - t) / a.n
t = time.time(); old = E._paired_boot_chunk(seeds, y, Pa, Pb, groups, len(uniq),
                                            edges_a=ea, edges_b=eb, with_calib=True)
to = (time.time() - t) / a.n
print(f"old {to:.1f}s/resample   new {tn:.1f}s/resample   x{to/tn:.1f}   (prepare once {tp:.0f}s)")
for k in old:
    d = np.max(np.abs(np.array(old[k]) - np.array(new[k])))
    print(f"  {k:6s} max|old-new| = {d:.2e}")
print("expected: d_roc/d_pr/d_bri/d_ece/ea/eb/ca/cb ~1e-15; sa/sb/ia/ib ~1e-4..1e-3 "
      "(old sklearn lbfgs stops at tol=1e-4; new = exact MLE)")

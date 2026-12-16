#!/usr/bin/env python
"""pr_at_recall.py — 4.4절 본문의 '재현율 0.1에서의 정밀도' 수치용 (읽기 전용).

plot_pr_curve.py와 같은 방식(시드별 PR 곡선을 재현율 격자에서 읽고 시드 평균)으로
재현율 0.1, 0.2, ..., 0.9에서의 정밀도와, 재현율 0.8 이상 구간의 GR-GRU-D - GRU-D 정밀도 차이 최대값을 저장한다.
저장소 루트(grgrud_v22)에서:
    python pr_at_recall.py --preds_dir artifacts_v2/preds --out artifacts_v2/pr_at_recall.json
"""
import argparse, json, os
import numpy as np
import plot_common as pc
from plot_pr_curve import seed_mean_curve

ap = argparse.ArgumentParser()
ap.add_argument("--preds_dir", default="artifacts_v2/preds")
ap.add_argument("--arms", nargs="+", default=["grud", "grud_fc", "grgrud_markov", "cwlstm"])
ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
ap.add_argument("--out", default="artifacts_v2/pr_at_recall.json")
a = ap.parse_args()

pts = np.round(np.arange(1, 10) / 10, 1)
fine = np.linspace(0, 1, 401)
out = {}
for sp in ("internal", "external"):
    out[sp] = {}
    curves = {}
    for m in a.arms:
        paths = [os.path.join(a.preds_dir, sp, f"preds_{m}_s{s}.parquet") for s in a.seeds]
        df, p_cols = pc.load_pred_set(paths, ["p", "y"])
        c_pts, ap_mean, prev = seed_mean_curve(df, p_cols, pts)
        c_fine, _, _ = seed_mean_curve(df, p_cols, fine)
        curves[m] = c_fine
        out[sp][m] = {f"{r:.1f}": float(v) for r, v in zip(pts, c_pts)}
        out[sp][m]["auprc_seed_mean"] = ap_mean
        out[sp]["positive_rate"] = prev
        print(sp, m, " ".join(f"{r:.1f}:{v:.3f}" for r, v in zip(pts, c_pts)), f"AUPRC={ap_mean:.4f}", flush=True)
    if "grgrud_markov" in curves and "grud" in curves:
        d = curves["grgrud_markov"] - curves["grud"]
        hi = fine >= 0.8
        out[sp]["gr_minus_grud_max_abs_recall_ge_0.8"] = float(np.nanmax(np.abs(d[hi])))
        out[sp]["gr_minus_grud_at_recall_0.1"] = float(d[np.argmin(np.abs(fine - 0.1))])
json.dump(out, open(a.out, "w"), indent=1)
print("[saved]", a.out)

#!/usr/bin/env python3
"""sim_eval.py — preds_<arm>_s<seed>_shift<s>.parquet 들을 읽어 지표 CSV로 정리.
지표: AUROC, AUPRC, Brier, ECE(분위수 20구간, 본문과 동일 정의), mean_p(neg), pos_rate.
부트스트랩 없음(시드 반복이 불확실성 원천). 사용:
  python sim_eval.py --preds_dir artifacts_sim/dynamic/preds --out artifacts_sim/dynamic/results.csv
"""
import argparse, glob, os, re
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

PAT = re.compile(r"preds_(?P<arm>[a-z_]+)_s(?P<seed>\d+)_shift(?P<shift>[0-9.]+)\.parquet$")


def ece_quantile(y, p, n_bins=20):
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = 0.0, 1.0
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    nb = len(edges) - 1
    cnt = np.bincount(idx, minlength=nb).astype(float)
    ps = np.bincount(idx, weights=p, minlength=nb)
    ys = np.bincount(idx, weights=y.astype(float), minlength=nb)
    m = cnt > 0
    return float(np.sum(cnt[m] / cnt[m].sum() * np.abs(ps[m] / cnt[m] - ys[m] / cnt[m])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds_dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for path in sorted(glob.glob(os.path.join(a.preds_dir, "preds_*_shift*.parquet"))):
        m = PAT.search(os.path.basename(path))
        if not m:
            continue
        df = pd.read_parquet(path, columns=["p", "y", "y_valid"])
        df = df[df["y_valid"] == 1]
        y, p = df["y"].to_numpy().astype(int), df["p"].to_numpy().astype(float)
        if y.min() == y.max():
            continue
        rows.append({
            "arm": m["arm"], "seed": int(m["seed"]), "shift": float(m["shift"]),
            "n_obs": len(y), "pos_rate": y.mean(),
            "auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p),
            "brier": float(np.mean((p - y) ** 2)), "ece": ece_quantile(y, p),
            "mean_p_neg": float(p[y == 0].mean()),
        })
        print(f"  {m['arm']:8s} seed={m['seed']} shift={m['shift']}: "
              f"AUROC {rows[-1]['auroc']:.4f} AUPRC {rows[-1]['auprc']:.4f} "
              f"Brier {rows[-1]['brier']:.4f} ECE {rows[-1]['ece']:.4f}")
    out = pd.DataFrame(rows).sort_values(["arm", "shift", "seed"])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"[saved] {a.out} ({len(out)} rows)")
    agg = out.groupby(["arm", "shift"])[["auroc", "auprc", "brier", "ece"]].agg(["mean", "std"])
    print(agg.round(4).to_string())


if __name__ == "__main__":
    main()

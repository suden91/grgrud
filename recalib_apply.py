#!/usr/bin/env python3
"""recalib_apply.py — 사후 재보정(온도 스케일링 / Platt) 기준선 생성 (CPU 전용).

각 시드에 대해 개발 도메인 홀드아웃 예측(<holdout_dir>/preds_<key>_s<s>.parquet)에서
재보정 모수를 적합하고, 이를 각 검정 세트(v2: external=eICU, internal=MIMIC 내부검정)의
예측(<test_dir>/preds_<key>_s<s>.parquet)에 그대로 적용해 같은 폴더에
preds_<key>_<method>_s<s>.parquet 을 쓴다. 이후 지표·대응 검정은
export_timepoint_predictions.py 의 --metrics_pred / --compare_base·--compare_to 로 그대로.

  ts    : 온도 스케일링  p' = sigmoid(logit(p) / T)            (Guo et al. 2017; 1모수)
  platt : 로지스틱 재보정 p' = sigmoid(a * logit(p) + b)        (2모수; 절편까지 보정)

적합 기준: 홀드아웃 유효 시점(y_valid==1)의 평균 NLL 최소화 (재보정 문헌 표준).
'질문'은 "개발 도메인에서 맞춘 재보정이 이동 후 검정 도메인에서도 보정을 지키는가"이므로
검정 도메인 라벨은 적합에 절대 쓰지 않는다.

사용 (저장소 루트):
  python recalib_apply.py --holdout_dir artifacts_v2/preds/holdout \
      --test_dirs external=artifacts_v2/preds/external internal=artifacts_v2/preds/internal \
      --keys grud grgrud_markov --seeds 1 2 3 4 5 --methods platt \
      --out artifacts_v2/metrics/recalib_params.json
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize

EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def nll(y, z):
    p = np.clip(sigmoid(z), EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def ece_quantile(y, p, n_bins=20):
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = 0.0, 1.0
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    nb = len(edges) - 1
    cnt = np.bincount(idx, minlength=nb).astype(float)
    ps = np.bincount(idx, weights=p, minlength=nb)
    ys = np.bincount(idx, weights=y, minlength=nb)
    m = cnt > 0
    return float(np.sum(cnt[m] / cnt.sum() * np.abs(ps[m] / cnt[m] - ys[m] / cnt[m])))


def fit_ts(y, z):
    # T>0 ; 1차원 볼록 문제 — log T 로 무제약 최적화
    res = minimize(lambda t: nll(y, z / np.exp(t[0])), x0=[0.0], method="L-BFGS-B")
    return {"T": float(np.exp(res.x[0]))}


def fit_platt(y, z):
    res = minimize(lambda ab: nll(y, ab[0] * z + ab[1]), x0=[1.0, 0.0], method="L-BFGS-B")
    return {"a": float(res.x[0]), "b": float(res.x[1])}


def apply_params(z, method, prm):
    if method == "ts":
        return sigmoid(z / prm["T"])
    return sigmoid(prm["a"] * z + prm["b"])


def summarize(y, p):
    return {"nll": nll(y, logit(p)), "ece": ece_quantile(y, p), "brier": float(np.mean((p - y) ** 2)),
            "mean_p": float(p.mean()), "pos_rate": float(y.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout_dir", required=True,
                    help="dir with preds_<key>_s<s>.parquet of the early-stop holdout (dev domain)")
    ap.add_argument("--test_dirs", nargs="+", required=True, metavar="NAME=DIR",
                    help="test-set prediction dirs to recalibrate, e.g. "
                         "external=artifacts_v2/preds/external internal=artifacts_v2/preds/internal")
    ap.add_argument("--keys", nargs="+", required=True, help="e.g. grud grgrud")
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--methods", nargs="+", default=["ts", "platt"], choices=["ts", "platt"])
    ap.add_argument("--out", required=True, help="적합 모수·홀드아웃/검정 전후 요약 JSON")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    tests = dict(t.split("=", 1) for t in a.test_dirs)

    log = {"method_note": "fitted on the seed run's own early-stop holdout (dev domain, y_valid==1) "
                          "by NLL minimisation; applied unchanged to every test set "
                          f"({', '.join(tests)}); test labels are never used for fitting",
           "fits": []}
    for key in a.keys:
        for s in a.seeds:
            ho = pd.read_parquet(os.path.join(a.holdout_dir, f"preds_{key}_s{s}.parquet"),
                                 columns=["p", "y", "y_valid"])
            ho = ho[ho.y_valid == 1]
            y_ho, z_ho = ho.y.to_numpy(float), logit(ho.p.to_numpy(float))
            base_ho = summarize(y_ho, sigmoid(z_ho))
            for method in a.methods:
                prm = fit_ts(y_ho, z_ho) if method == "ts" else fit_platt(y_ho, z_ho)
                rec = {"key": key, "seed": s, "method": method, "params": prm,
                       "holdout_before": base_ho,
                       "holdout_after": summarize(y_ho, apply_params(z_ho, method, prm))}
                for tname, tdir in tests.items():
                    te_path = os.path.join(tdir, f"preds_{key}_s{s}.parquet")
                    if not os.path.exists(te_path):
                        print(f"  [skip] {te_path} missing"); continue
                    te = pd.read_parquet(te_path)
                    mte = te.y_valid.to_numpy() == 1
                    y_te = te.loc[mte, "y"].to_numpy(float)
                    p_all = apply_params(logit(te.p.to_numpy(float)), method, prm)
                    out_path = os.path.join(tdir, f"preds_{key}_{method}_s{s}.parquet")
                    if os.path.exists(out_path) and not a.overwrite:
                        print(f"  [skip] {out_path} exists")
                    else:
                        te2 = te.copy(); te2["p"] = p_all.astype(np.float32)
                        te2.to_parquet(out_path, index=False)
                    rec[f"{tname}_before"] = summarize(y_te, te.loc[mte, "p"].to_numpy(float))
                    rec[f"{tname}_after"] = summarize(y_te, p_all[mte])
                    print(f"  {key:14s} s{s} {method:5s} {tname:8s} {prm} | holdout ECE "
                          f"{base_ho['ece']:.4f}->{rec['holdout_after']['ece']:.4f} | {tname} ECE "
                          f"{rec[tname + '_before']['ece']:.4f}->{rec[tname + '_after']['ece']:.4f}")
                log["fits"].append(rec)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(log, open(a.out, "w"), indent=2)
    print(f"[saved] {a.out}")


if __name__ == "__main__":
    main()

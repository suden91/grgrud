#!/usr/bin/env python3
"""brier_decomp.py — Brier 점수의 Murphy(1973) 분해 (CPU 전용).

  BS = REL − RES + UNC (+ 구간화 잔차)
    REL = Σ_k (n_k/N)(p̄_k − ȳ_k)²   신뢰도(낮을수록 좋음; 보정 성분)
    RES = Σ_k (n_k/N)(ȳ_k − ȳ)²     해상도(높을수록 좋음)
    UNC = ȳ(1−ȳ)                    불확실성(모형 무관)
  구간: 각 arm의 전체 유효 표본에서 고정한 분위수 20구간(export_timepoint_predictions.py의 ECE 규약과 동일).
  구간 내 p가 상수가 아니므로 BS − (REL−RES+UNC) = 구간화 잔차를 함께 보고한다(Stephenson et al. 2008).

시드셋 처리: 시드별로 분해를 계산하고 시드 평균을 보고(표 3·4와 동일 규약). 시드 간 표본 SD(ddof=1) 함께 출력.
부트스트랩(선택): 환자 단위 군집 부트스트랩(v2.1 F6; --cluster_map, MIMIC subject_id / eICU uniquepid).
  군집×구간 집계를 미리 만들어 두고 군집 가중치만 재추출하므로 2,000회에 수 분.
  --cluster_unit stay 를 명시하면 재원 단위로 재추출한다. --pair 로 지정한 쌍은 동일 재추출 가중치로 대응 Δ와 CI를 계산한다.

사용 (저장소 루트):
  P=artifacts/preds
  python brier_decomp.py \
    --pred grgrud_markov=$(ls $P/preds_grgrud_markov_s{1..5}.parquet|paste -sd,) \
    --pred grud=$(ls $P/preds_grud_s{1..5}.parquet|paste -sd,) \
    --pred grud_platt=$(ls $P/preds_grud_platt_s{1..5}.parquet|paste -sd,) \
    --pred grgrud_markov_platt=$(ls $P/preds_grgrud_markov_platt_s{1..5}.parquet|paste -sd,) \
    --pred grud_fc=... --pred grgrud=... --pred cwlstm=... \
    --pair grgrud_markov:grud --pair grgrud_markov:grud_platt --pair grgrud_markov_platt:grud_platt \
    --n_boot 0 --out artifacts/metrics/brier_decomp.json --fig artifacts/figs/fig_brier_decomp.pdf
  (점추정만 볼 때 --n_boot 0; CI는 --n_boot 2000 --n_jobs 10)
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import cluster_map as cm
import plot_common as _pc
LABEL = dict(_pc.DISPLAY)   # v2 keys (model_registry.py)


def quantile_edges(p, n_bins):
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = 0.0, 1.0
    return edges


def bin_index(p, edges):
    return np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)


def decomp_from_sums(cnt, sp, sy, spp, syy_tot=None):
    """구간별 (count, Σp, Σy)와 전체 Σp² 로부터 분해. 반환 dict."""
    N = cnt.sum()
    m = cnt > 0
    pbar = sp[m] / cnt[m]; ybar = sy[m] / cnt[m]; w = cnt[m] / N
    ybar_all = sy.sum() / N
    rel = float(np.sum(w * (pbar - ybar) ** 2))
    res = float(np.sum(w * (ybar - ybar_all) ** 2))
    unc = float(ybar_all * (1 - ybar_all))
    # 정확한 BS = mean(p²) − 2 mean(p·y) + mean(y);  mean(p·y)는 구간별 Σpy 가 필요 → spp 는 Σp², spy 는 별도 전달
    return rel, res, unc, ybar_all


def per_seed_arrays(df, k, n_bins):
    """시드별: 구간 인덱스, 그리고 정확 Brier용 p, y. 재원별 집계 행렬도 만든다."""
    y = df["y"].to_numpy(np.float64)
    out = []
    for i in range(k):
        p = df[f"p_s{i}"].to_numpy(np.float64)
        edges = quantile_edges(p, n_bins)
        b = bin_index(p, edges)
        out.append((p, b, len(edges) - 1))
    return y, out


def stay_bin_matrix(stay_codes, n_stays, b, nb, p, y):
    """재원×구간 집계: cnt, Σp, Σy, 그리고 재원별 Σ(p−y)² (정확 BS용). 반환 (S, 3*nb+1) 행렬."""
    idx = stay_codes * nb + b
    cnt = np.bincount(idx, minlength=n_stays * nb).reshape(n_stays, nb)
    sp = np.bincount(idx, weights=p, minlength=n_stays * nb).reshape(n_stays, nb)
    sy = np.bincount(idx, weights=y, minlength=n_stays * nb).reshape(n_stays, nb)
    sq = np.bincount(stay_codes, weights=(p - y) ** 2, minlength=n_stays)
    return np.hstack([cnt, sp, sy, sq[:, None]]).astype(np.float64)


def decomp_from_matrix(M, nb, w=None):
    """가중치 w(재원별)로 집계해 분해 계산. w=None 이면 원표본."""
    agg = M.sum(0) if w is None else w @ M
    cnt, sp, sy, sq = agg[:nb], agg[nb:2 * nb], agg[2 * nb:3 * nb], agg[3 * nb]
    rel, res, unc, ybar = decomp_from_sums(cnt, sp, sy, None)
    bs = float(sq / cnt.sum())
    return {"brier": bs, "rel": rel, "res": res, "unc": unc, "resid": bs - (rel - res + unc), "pos_rate": ybar}


def load_seed_set(spec):
    paths = [s for s in spec.split(",") if s]
    df = None
    for i, pth in enumerate(paths):
        d = pd.read_parquet(pth, columns=["stay_id", "grid", "p", "y", "y_valid"])
        d = d[d.y_valid == 1].drop(columns="y_valid").rename(columns={"p": f"p_s{i}"})
        df = d if df is None else df.merge(d.drop(columns="y"), on=["stay_id", "grid"], how="inner", validate="1:1")
    return df.sort_values(["stay_id", "grid"]).reset_index(drop=True), len(paths)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", action="append", required=True, metavar="KEY=PATH[,PATH...]")
    ap.add_argument("--pair", action="append", default=[], metavar="A:B", help="대응 Δ = A − B (동일 재추출)")
    ap.add_argument("--n_bins", type=int, default=20)
    ap.add_argument("--n_boot", type=int, default=0)
    ap.add_argument("--boot_seed", type=int, default=42)
    ap.add_argument("--n_jobs", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig", default=None)
    cm.add_cluster_args(ap)
    a = ap.parse_args()
    unit, cmap = cm.resolve(a.cluster_unit, a.cluster_map)

    # ── 적재 & 재원 코드 공통화 ──
    sets = {}
    for spec in a.pred:
        key, paths = spec.split("=", 1)
        sets[key] = load_seed_set(paths)
        print(f"  [{key}] {sets[key][1]} seeds, {len(sets[key][0]):,} valid timepoints")
    ref_key = next(iter(sets))
    ref = sets[ref_key][0][["stay_id", "grid"]]
    for key, (df, k) in sets.items():
        if len(df) != len(ref) or not (df[["stay_id", "grid"]].to_numpy() == ref.to_numpy()).all():
            raise SystemExit(f"[{key}] (stay_id, grid) rows differ from [{ref_key}]; refusing paired analysis")
    # resampling unit = cluster (patients by default); stay_codes index the clusters
    clus = cm.cluster_ids(ref["stay_id"].to_numpy(), cmap, where="brier_decomp")
    stays, stay_codes = np.unique(clus, return_inverse=True)
    S = len(stays)

    # ── 재원×구간 행렬 (arm, seed) ──
    mats, nbs = {}, {}
    for key, (df, k) in sets.items():
        y, arrs = per_seed_arrays(df, k, a.n_bins)
        mats[key], nbs[key] = [], []
        for p, b, nb in arrs:
            mats[key].append(stay_bin_matrix(stay_codes, S, b, nb, p, y)); nbs[key].append(nb)

    # ── 점추정: 시드별 → 평균, SD ──
    result = {"n_bins": a.n_bins, "n_stays": int(ref["stay_id"].nunique()), "n_obs": int(len(ref)),
              "method": cm.method_name(unit), "cluster_unit": unit, "cluster_map": a.cluster_map,
              "n_clusters": int(S), "arms": {}, "pairs": {},
              "note": "Murphy decomposition on per-arm quantile bins fixed on the full valid sample; "
                      "seed-mean of per-seed values; SD = sample SD across seeds (ddof=1); "
                      "resid = Brier - (REL - RES + UNC), the within-bin binning term"}
    point = {}
    for key in sets:
        per = [decomp_from_matrix(M, nb) for M, nb in zip(mats[key], nbs[key])]
        dfp = pd.DataFrame(per)
        point[key] = dfp.mean().to_dict()
        result["arms"][key] = {"mean": point[key], "sd": dfp.std(ddof=1).to_dict(), "by_seed": per}
        print(f"  {key:12s} Brier {point[key]['brier']:.5f} = REL {point[key]['rel']:.5f} − RES {point[key]['res']:.5f} "
              f"+ UNC {point[key]['unc']:.5f}  (resid {point[key]['resid']:+.5f})")
    for pr in a.pair:
        A, B = pr.split(":")
        d = {m: point[A][m] - point[B][m] for m in ("brier", "rel", "res")}
        result["pairs"][pr] = {"delta": d}
        print(f"  Δ {A} − {B}: Brier {d['brier']:+.5f}  REL {d['rel']:+.5f}  RES {d['res']:+.5f}")

    # ── 부트스트랩 ──
    if a.n_boot > 0:
        rng = np.random.default_rng(a.boot_seed)
        seeds = rng.integers(0, 2**31 - 1, size=a.n_boot)

        def one(bseed):
            w = np.random.default_rng(int(bseed)).multinomial(S, np.full(S, 1.0 / S)).astype(np.float64)
            out = {}
            for key in sets:
                per = [decomp_from_matrix(M, nb, w) for M, nb in zip(mats[key], nbs[key])]
                out[key] = {m: float(np.mean([x[m] for x in per])) for m in ("brier", "rel", "res")}
            return out

        boots = Parallel(n_jobs=a.n_jobs)(delayed(one)(s) for s in seeds)
        for key in sets:
            for m in ("brier", "rel", "res"):
                v = np.array([b[key][m] for b in boots])
                result["arms"][key].setdefault("ci", {})[m] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        for pr in a.pair:
            A, B = pr.split(":")
            for m in ("brier", "rel", "res"):
                v = np.array([b[A][m] - b[B][m] for b in boots])
                lo, hi = np.percentile(v, [2.5, 97.5])
                p = 2 * min((v <= 0).mean(), (v >= 0).mean())
                result["pairs"][pr].setdefault("ci", {})[m] = [float(lo), float(hi)]
                result["pairs"][pr].setdefault("p", {})[m] = float(min(1.0, max(p, 1.0 / a.n_boot)))
            print(f"  Δ {pr}: RES {result['pairs'][pr]['delta']['res']:+.5f} "
                  f"({result['pairs'][pr]['ci']['res'][0]:+.5f}, {result['pairs'][pr]['ci']['res'][1]:+.5f}) p={result['pairs'][pr]['p']['res']:.4f} | "
                  f"REL {result['pairs'][pr]['delta']['rel']:+.5f} ({result['pairs'][pr]['ci']['rel'][0]:+.5f}, {result['pairs'][pr]['ci']['rel'][1]:+.5f}) p={result['pairs'][pr]['p']['rel']:.4f}")
        result["n_boot"] = a.n_boot; result["boot_seed"] = a.boot_seed

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(result, open(a.out, "w"), indent=2)
    print(f"[saved] {a.out}")

    # ── 그림: arm별 REL(아래로), RES(위로) 막대 ──
    if a.fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        keys = list(sets)
        x = np.arange(len(keys))
        rel = np.array([point[k]["rel"] for k in keys]) * 1e3
        res = np.array([point[k]["res"] for k in keys]) * 1e3
        err_rel = err_res = None
        if a.n_boot > 0:
            err_rel = np.array([[point[k]["rel"] * 1e3 - result["arms"][k]["ci"]["rel"][0] * 1e3,
                                 result["arms"][k]["ci"]["rel"][1] * 1e3 - point[k]["rel"] * 1e3] for k in keys]).T
            err_res = np.array([[point[k]["res"] * 1e3 - result["arms"][k]["ci"]["res"][0] * 1e3,
                                 result["arms"][k]["ci"]["res"][1] * 1e3 - point[k]["res"] * 1e3] for k in keys]).T
            # A percentile CI need not contain the point estimate (small n_boot,
            # skewed components); matplotlib rejects negative error lengths.
            err_rel, err_res = np.clip(err_rel, 0, None), np.clip(err_res, 0, None)
        fig, ax = plt.subplots(figsize=(0.95 * len(keys) + 1.5, 3.0))
        ax.bar(x - 0.18, res, 0.34, color="#d62728", alpha=.85, yerr=err_res, capsize=2, label="resolution (higher is better)")
        ax.bar(x + 0.18, rel, 0.34, color="#1f77b4", alpha=.85, yerr=err_rel, capsize=2, label="reliability (lower is better)")
        ax.set_xticks(x); ax.set_xticklabels([LABEL.get(k, k) for k in keys], rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("Brier component ×10³"); ax.grid(axis="y", alpha=.3)
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout(); os.makedirs(os.path.dirname(a.fig) or ".", exist_ok=True); fig.savefig(a.fig)
        print(f"[saved] {a.fig}")


if __name__ == "__main__":
    main()

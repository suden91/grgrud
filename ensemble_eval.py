#!/usr/bin/env python3
"""Deep-ensemble evaluation from per-seed prediction parquets (CPU only).

Ovadia et al.(2019)가 분포 이동 하에서 가장 강건하다고 보고한 딥 앙상블과의
비교를 위한 탐색 분석. 각 모형의 시드별 예측확률을 (stay_id, grid)에서 평균한
것을 M=5 딥 앙상블로 정의하고, 본문과 동일한 프로토콜(재원 단위 클러스터
부트스트랩, 백분위수 95% CI, 분위수 ECE)로 지표를 계산한다.

각 arm은 <key>.<mode>로 지정:
  <key>.ens  : 시드 예측확률 평균(딥 앙상블) 후 지표 1회 계산
  <key>.mean : 시드별 지표 계산 후 평균 (본문 표3과 동일한 양)

주의: 이 비교는 본문 Bonferroni family 밖의 탐색 분석이다. p값은 참고용
무보정 양측 백분위수 p로만 보고한다.

v2.1 (F6): 파이프라인에서 쓰지 않으므로 기본 재추출 단위는 재원(--cluster_unit stay)으로
그대로 둔다. 본문과 맞추려면 --cluster_unit patient --cluster_map
folds/groups/cluster_<split>.parquet 를 준다(행을 군집 순으로 재배열해 같은 경로로 재추출).

사용 예 (저장소 루트에서):
  python ensemble_eval.py \
    --pred grgrud_markov=artifacts_v2/preds/external/preds_grgrud_markov_s1.parquet,...,preds_grgrud_markov_s5.parquet \
    --pred grud=artifacts_v2/preds/external/preds_grud_s1.parquet,...,preds_grud_s5.parquet \
    --pairs grgrud_markov.mean:grud.ens grgrud_markov.ens:grud.ens grud.ens:grud.mean grgrud_markov.ens:grgrud_markov.mean \
    --n_boot 10000 --boot_seed 42 --n_jobs 10 \
    --out artifacts/metrics/ensemble_eval.json

시드 목록은 셸 브레이스 확장으로 간단히:
  grgrud_markov=$(ls artifacts_v2/preds/external/preds_grgrud_markov_s{1..5}.parquet | paste -sd,)
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import cluster_map as cm
from sklearn.metrics import average_precision_score, roc_auc_score


# ---- loading -----------------------------------------------------------------
def load_seed_set(key: str, spec: str):
    """쉼표 목록의 시드 parquet들을 (stay_id, grid) 기준으로 정렬·정합해
    y, y_valid, P(n_obs x k) 를 반환. y/y_valid는 시드 간 완전 일치해야 한다."""
    paths = [p for p in spec.split(",") if p]
    base = None
    probs = []
    for i, path in enumerate(paths):
        df = pd.read_parquet(path, columns=["stay_id", "grid", "p", "y", "y_valid"])
        df = df.sort_values(["stay_id", "grid"], kind="mergesort").reset_index(drop=True)
        if base is None:
            base = df[["stay_id", "grid", "y", "y_valid"]]
        else:
            if len(df) != len(base):
                raise ValueError(f"{key}: row count mismatch at {path}")
            same = (
                (df["stay_id"].to_numpy() == base["stay_id"].to_numpy()).all()
                and (df["grid"].to_numpy() == base["grid"].to_numpy()).all()
                and (df["y"].to_numpy() == base["y"].to_numpy()).all()
                and (df["y_valid"].to_numpy() == base["y_valid"].to_numpy()).all()
            )
            if not same:
                raise ValueError(f"{key}: (stay_id, grid, y, y_valid) mismatch at {path}")
        probs.append(df["p"].to_numpy(dtype=np.float32))
        m = re.search(r"_s(\d+)\.(?:parquet|pq)$", os.path.basename(path))
        print(f"[load] {key} seed={m.group(1) if m else '?'}: {path} rows={len(df):,}",
              flush=True)
    mask = base["y_valid"].to_numpy() == 1
    y = base["y"].to_numpy(dtype=np.int8)[mask]
    sid = base["stay_id"].to_numpy()[mask]
    P = np.stack([p[mask] for p in probs], axis=1)  # (n_obs, k)
    print(f"[set] {key}: valid_obs={mask.sum():,} seeds={P.shape[1]} "
          f"stays={len(np.unique(sid)):,}", flush=True)
    return sid, y, P


# ---- metrics (기존 파이프라인과 동일 정의) --------------------------------------
def quantile_edges(p: np.ndarray, n_bins: int) -> np.ndarray:
    qs = np.linspace(0.0, 1.0, int(n_bins) + 1)
    edges = np.unique(np.quantile(p, qs))
    edges[0], edges[-1] = 0.0, 1.0
    return edges


def ece_fixed(y: np.ndarray, p: np.ndarray, edges: np.ndarray) -> float:
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    nb = len(edges) - 1
    cnt = np.bincount(idx, minlength=nb).astype(float)
    psum = np.bincount(idx, weights=p, minlength=nb).astype(float)
    ysum = np.bincount(idx, weights=y.astype(float), minlength=nb).astype(float)
    m = cnt > 0
    w = cnt[m] / cnt[m].sum()
    return float(np.sum(w * np.abs(psum[m] / cnt[m] - ysum[m] / cnt[m])))


def four_metrics(y, p, edges):
    return np.array([
        roc_auc_score(y, p),
        average_precision_score(y, p),
        float(np.mean((p - y) ** 2)),
        ece_fixed(y, p, edges),
    ])


METRICS = ["auroc", "auprc", "brier", "ece"]


def arm_metrics(y, P, mode, edges_list, edges_ens):
    """mode='ens': 시드 평균확률로 1회. mode='mean': 시드별 지표 후 평균."""
    if mode == "ens":
        return four_metrics(y, P.mean(axis=1), edges_ens)
    vals = [four_metrics(y, P[:, j], edges_list[j]) for j in range(P.shape[1])]
    return np.mean(vals, axis=0)


# ---- bootstrap ----------------------------------------------------------------
def build_stay_index(sid: np.ndarray):
    """재원별 행 구간. sid는 정렬돼 있음(로드 시 정렬)."""
    uniq, starts = np.unique(sid, return_index=True)
    ends = np.append(starts[1:], len(sid))
    return uniq, starts, ends


def one_replicate(rng_seed, n_stay, starts, ends, y, arms):
    rng = np.random.default_rng(rng_seed)
    pick = rng.integers(0, n_stay, size=n_stay)
    lens = ends[pick] - starts[pick]
    idx = np.repeat(starts[pick], lens) + (
        np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
    )
    yb = y[idx]
    if yb.max() == 0 or yb.min() == 1:  # degenerate resample (실질적으로 발생 안 함)
        return {name: np.full(4, np.nan) for name in arms}
    out = {}
    for name, (P, mode, edges_list, edges_ens) in arms.items():
        out[name] = arm_metrics(yb, P[idx], mode, edges_list, edges_ens)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", action="append", required=True,
                    help="key=comma-separated per-seed parquets")
    ap.add_argument("--pairs", nargs="*", default=[],
                    help="대응 비교 'base:other' 목록, arm은 key.ens|key.mean")
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--boot_seed", type=int, default=42)
    ap.add_argument("--n_jobs", type=int, default=10)
    ap.add_argument("--ece_bins", type=int, default=20)
    ap.add_argument("--out", required=True)
    cm.add_cluster_args(ap, default_unit="stay")   # not used by run_pipeline.sh
    args = ap.parse_args()
    unit, cmap = cm.resolve(args.cluster_unit, args.cluster_map)

    # 1) load & 정합성 검사 (모든 key의 stay/grid/y가 서로 일치해야 대응 비교 가능)
    sets, ref = {}, None
    for spec in args.pred:
        key, paths = spec.split("=", 1)
        sid, y, P = load_seed_set(key, paths)
        if ref is None:
            ref = (sid, y)
        else:
            if not ((sid == ref[0]).all() and (y == ref[1]).all()):
                raise ValueError(f"{key}: stay/label alignment differs across models")
        sets[key] = P
    sid, y = ref
    if cmap is not None:
        # resample patients: reorder rows so each cluster is contiguous, then
        # build_stay_index on the cluster ids (same replicate code path)
        clus = cm.cluster_ids(sid, cmap, where="ensemble_eval")
        order = np.argsort(clus, kind="stable")
        sid, y = clus[order], y[order]
        sets = {k: P[order] for k, P in sets.items()}
    uniq, starts, ends = build_stay_index(sid)
    n_stay = len(uniq)
    print(f"[boot] {cm.method_name(unit)}: clusters={n_stay:,} obs={len(y):,} pos_rate={y.mean():.4f} "
          f"n_boot={args.n_boot} seed={args.boot_seed}", flush=True)

    # 2) arms: 요청된 pair에 등장하는 arm + 모든 key의 ens/mean 점추정
    def parse_arm(s):
        key, mode = s.rsplit(".", 1)
        assert mode in ("ens", "mean") and key in sets, f"bad arm: {s}"
        return key, mode

    arm_names = {f"{k}.{m}" for k in sets for m in ("ens", "mean")}
    for pr in args.pairs:
        a, b = pr.split(":")
        parse_arm(a), parse_arm(b)
        arm_names.update([a, b])

    arms = {}
    for name in sorted(arm_names):
        key, mode = parse_arm(name)
        P = sets[key]
        edges_list = [quantile_edges(P[:, j], args.ece_bins) for j in range(P.shape[1])]
        edges_ens = quantile_edges(P.mean(axis=1), args.ece_bins)
        arms[name] = (P, mode, edges_list, edges_ens)

    # 3) 점추정
    point = {name: arm_metrics(y, P, mode, el, ee).tolist()
             for name, (P, mode, el, ee) in arms.items()}

    # 4) bootstrap (재원 재표집을 arm 간 공유 -> 대응 비교 성립)
    ss = np.random.SeedSequence(args.boot_seed)
    child = ss.spawn(args.n_boot)
    reps = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(one_replicate)(child[b], n_stay, starts, ends, y, arms)
        for b in range(args.n_boot)
    )
    boot = {name: np.stack([r[name] for r in reps]) for name in arms}  # (B, 4)

    def ci(a):
        return np.nanpercentile(a, [2.5, 97.5], axis=0)

    result = {"n_boot": args.n_boot, "boot_seed": args.boot_seed,
              "ece_bins": args.ece_bins, "n_stays": int(len(np.unique(ref[0]))),
              "method": cm.method_name(unit), "cluster_unit": unit,
              "cluster_map": args.cluster_map, "n_clusters": int(n_stay),
              "n_obs": int(len(y)), "pos_rate": float(y.mean()),
              "note": ("exploratory; NOT in the primary Bonferroni family; "
                       "p is unadjusted two-sided percentile"),
              "arms": {}, "pairs": {}}

    print("\n===== ENSEMBLE / SEED-MEAN METRICS (percentile 95% CI) =====")
    for name in sorted(arms):
        lo, hi = ci(boot[name])
        result["arms"][name] = {
            m: {"point": point[name][i], "ci_lo": float(lo[i]), "ci_hi": float(hi[i])}
            for i, m in enumerate(METRICS)}
        row = "  ".join(f"{m} {point[name][i]:.4f} ({lo[i]:.4f},{hi[i]:.4f})"
                        for i, m in enumerate(METRICS))
        print(f"  {name:16s} {row}")

    if args.pairs:
        print("\n===== PAIRED DIFFERENCES (base - other; unadjusted p) =====")
    for pr in args.pairs:
        a, b = pr.split(":")
        d = boot[a] - boot[b]
        dpt = np.array(point[a]) - np.array(point[b])
        lo, hi = ci(d)
        entry = {}
        line = []
        for i, m in enumerate(METRICS):
            di = d[:, i]
            di = di[~np.isnan(di)]
            p_le = (np.sum(di <= 0) + 1) / (len(di) + 1)
            p_ge = (np.sum(di >= 0) + 1) / (len(di) + 1)
            pval = min(1.0, 2 * min(p_le, p_ge))
            entry[m] = {"delta": float(dpt[i]), "ci_lo": float(lo[i]),
                        "ci_hi": float(hi[i]), "p": float(pval)}
            line.append(f"{m} {dpt[i]:+.4f} ({lo[i]:+.4f},{hi[i]:+.4f}) p={pval:.4g}")
        result["pairs"][pr] = entry
        print(f"  {a} vs {b}\n    " + "\n    ".join(line))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print(f"\n[saved] {args.out}")


if __name__ == "__main__":
    sys.exit(main())

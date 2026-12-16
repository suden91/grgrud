#!/usr/bin/env python
"""
sim_test.py — 모의실험 검정 (Table tab:sim 의 p 값과 본문의 변형·생성기 간 비교, κ=0 ECE 검정)

입력: run_sim.sh 가 만든 <SIM>/dynamic/results.csv, <SIM>/static/results.csv
      (열: arm, seed, shift, n_obs, pos_rate, auroc, auprc, brier, ece, mean_p_neg)
      seed 열은 반복 번호 r 이다. 반복 재생성 설계에서는 반복마다 자료 시드와 학습 시드가
      함께 바뀌므로, 한 반복 안의 arm 간 차이가 대응 단위가 된다.
방법: 반복별로 이동 강도 5수준을 평균한 뒤 arm 간 차이를 반복 대응 t 검정(자유도 R-1).
      생성기 간 비교는 반복별 Δ의 이표본 t 검정(등분산). 특정 κ 에서의 비교는 대응 t.
사용: python sim_test.py --dynamic artifacts_sim/dynamic/results.csv \
                         --static  artifacts_sim/static/results.csv  [--out sim_tests.json]
"""
import argparse, json
import numpy as np
import pandas as pd
from scipy import stats

ARM_LABEL = {"grud": "GRU-D", "grud_fc": "GRU-D + forecast head",
             "grgrud_markov": "GR-GRU-D"}   # keys follow model_registry.py
METRICS = ["auprc", "auroc", "brier", "ece"]


def pooled(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """rep × arm 표: 이동 강도 5수준 평균."""
    return df.pivot_table(index="seed", columns="arm", values=metric, aggfunc="mean")


def paired_delta(df, metric, a, b):
    p = pooled(df, metric).dropna(subset=[a, b])
    d = (p[a] - p[b]).to_numpy()
    t, pv = stats.ttest_1samp(d, 0.0)
    return {"delta": float(d.mean()), "sd": float(d.std(ddof=1)), "t": float(t), "p": float(pv),
            "n_rep": int(len(d)), "df": int(len(d) - 1), "by_rep": [float(x) for x in d]}


def at_shift(df, metric, a, b, shift):
    p = df[np.isclose(df["shift"], shift)].pivot_table(index="seed", columns="arm", values=metric).dropna(subset=[a, b])
    t, pv = stats.ttest_rel(p[a], p[b])
    return {"delta": float((p[a] - p[b]).mean()), "t": float(t), "p": float(pv), "n_rep": int(len(p))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dynamic", required=True)
    ap.add_argument("--static", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    gens = {"dynamic": pd.read_csv(a.dynamic), "static": pd.read_csv(a.static)}
    for g, df in gens.items():
        missing = set(ARM_LABEL) - set(df["arm"].unique())
        assert not missing, f"{g}: arm 누락 {missing}"
        n_rep = df["seed"].nunique()
        n_cell = df.groupby(["arm", "shift"]).size()
        assert (n_cell == n_rep).all(), f"{g}: arm×shift 셀마다 반복 수가 같아야 함 (반복 {n_rep})"
        print(f"[{g}] replicates R={n_rep} (paired t, df={n_rep-1})")
    res = {"n_rep": {g: int(df["seed"].nunique()) for g, df in gens.items()}}

    # 1) Table tab:sim — 생성기별 GR-GRU-D − GRU-D
    print("\n== Table tab:sim: GR-GRU-D − GRU-D (5-shift mean, paired t over replicates)")
    for g, df in gens.items():
        res[f"{g}:grgrud_markov-grud"] = {m: paired_delta(df, m, "grgrud_markov", "grud") for m in METRICS}
        row = "  ".join(f"Δ{m.upper()} {r['delta']:+.4f} (p={r['p']:.3f})" for m, r in res[f"{g}:grgrud-grud"].items())
        print(f"  {g:8s} {row}")

    # 2) 생성기 간 ΔAUPRC 차이 (반복별 Δ의 이표본 t)
    x = res["dynamic:grgrud-grud"]["auprc"]["by_rep"]
    y = res["static:grgrud-grud"]["auprc"]["by_rep"]
    t, pv = stats.ttest_ind(x, y, equal_var=True)
    res["between_generators:dAUPRC"] = {"diff": float(np.mean(x) - np.mean(y)), "t": float(t), "p": float(pv),
                                        "df": int(len(x) + len(y) - 2)}
    print(f"\n== ΔAUPRC(dynamic) − ΔAUPRC(static) = {np.mean(x)-np.mean(y):+.4f}  t={t:.2f} p={pv:.3f}")

    # 3) 잠재 동역학 생성기에서 변형 간 비교 (본문: 변형 순서 확인)
    print("\n== dynamic generator: ΔAUPRC between arms (paired t over replicates)")
    dyn = gens["dynamic"]
    # ladder: aux signal only -> + latent Markov chain
    for a1, b1 in [("grud_fc", "grud"), ("grgrud_markov", "grud_fc"), ("grgrud_markov", "grud")]:
        r = paired_delta(dyn, "auprc", a1, b1)
        res[f"dynamic:{a1}-{b1}:auprc"] = r
        print(f"  {ARM_LABEL[a1]:18s} − {ARM_LABEL[b1]:18s} {r['delta']:+.4f}  t={r['t']:.2f} p={r['p']:.3f}")

    # 4) κ=0 에서 ECE 차이 (GR-GRU-D vs GRU-D)
    print("\n== ECE at κ=0, GR-GRU-D vs GRU-D (paired t)")
    for g, df in gens.items():
        r = at_shift(df, "ece", "grgrud_markov", "grud", 0.0)
        res[f"{g}:ece@k0"] = r
        print(f"  {g:8s} ΔECE {r['delta']:+.4f}  p={r['p']:.3f}")

    # 5) ECE ~ κ 기울기 (반복 평균 곡선에 대한 OLS)
    print("\n== ECE ~ κ slope (replicate-mean)")
    for g, df in gens.items():
        for arm in ["grud", "grud_fc", "grgrud_markov"]:
            m = df[df["arm"] == arm].groupby("shift")["ece"].mean()
            slope = np.polyfit(m.index.to_numpy(), m.to_numpy(), 1)[0]
            res[f"{g}:ece_slope:{arm}"] = float(slope)
            print(f"  {g:8s} {ARM_LABEL[arm]:22s} {slope:.4f}")

    if a.out:
        json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
        print(f"\n[saved] {a.out}")


if __name__ == "__main__":
    main()

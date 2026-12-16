#!/usr/bin/env python3
"""sim_plot.py — 이동 강도(x) 대비 지표(y) 곡선. 행=지표, 열=생성기(dynamic/static).
사용: python sim_plot.py --results artifacts_sim/dynamic/results.csv artifacts_sim/static/results.csv \
                          --labels dynamic static --out artifacts_sim/fig_sim_shift.pdf
"""
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

STYLE = {  # plot_common.py와 동일한 색·선 관례 (v2 키)
    "grgrud_markov": dict(label="GR-GRU-D", color="#C44E52", lw=2.2, ls="-"),
    "grud_fc":       dict(label="GRU-D + forecast head", color="#64B5CD", lw=1.4, ls=":"),
    "grud":          dict(label="GRU-D", color="#4C72B0", lw=1.6, ls="--"),
}
METRICS = [("ece", "ECE"), ("brier", "Brier"), ("auprc", "AUPRC"), ("auroc", "AUROC")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert len(a.results) == len(a.labels)
    nG = len(a.results)
    fig, axes = plt.subplots(len(METRICS), nG, figsize=(3.4 * nG, 2.3 * len(METRICS)),
                             sharex=True, squeeze=False)
    for j, (path, lab) in enumerate(zip(a.results, a.labels)):
        df = pd.read_csv(path)
        agg = df.groupby(["arm", "shift"]).agg(["mean", "std"])
        for i, (m, name) in enumerate(METRICS):
            ax = axes[i, j]
            for arm, st in STYLE.items():
                if arm not in df["arm"].unique():
                    continue
                g = agg.loc[arm]
                x, mu, sd = g.index.values, g[(m, "mean")].values, g[(m, "std")].fillna(0).values
                ax.plot(x, mu, color=st["color"], lw=st["lw"], ls=st["ls"], label=st["label"])
                ax.fill_between(x, mu - sd, mu + sd, color=st["color"], alpha=0.15, lw=0)
            ax.set_ylabel(name if j == 0 else "")
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(f"generator: {lab}")
            if i == len(METRICS) - 1:
                ax.set_xlabel("shift intensity")
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(a.out)
    print(f"[saved] {a.out}")


if __name__ == "__main__":
    main()

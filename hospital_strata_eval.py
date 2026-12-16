#!/usr/bin/env python3
"""hospital_strata_eval.py — eICU 병원 단위 층화 평가 (CPU 전용).

외부검증이 한 쌍(MIMIC-IV → eICU-CRD)뿐이라는 약점을 보완하기 위해, eICU의 병원별
(hospitalid) 하위집단에서 각 arm의 지표를 계산한다. 병원마다 환자 구성·기록 관행이
다르므로 이는 "이질적 이동 여러 개"에 해당하며, 보정 이득이 병원 전반에서 일관되는지를 본다.

입력
  --pred KEY=PATH1,PATH2,...   시드별 external 예측 parquet (stay_id, grid, p, y, y_valid)
  --eicu_parquet               make_data_eicu.py 산출(model_data_eicu.parquet): stay_id ↔ hospitalid
  --hospital_csv (선택)        eICU 원자료 hospital.csv: hospitalid, region, numbedscategory, teachingstatus

포함 기준 (v2.1 F7): 입실 n_stays >= --min_stays (300) 그리고 사망 입실 n_death_stays >=
  --min_death_stays (10). 사망 입실 = y_valid==1 시점 중 y==1 이 하나라도 있는 입실(층화의 y_stay와
  같은 정의). --min_pos(양성 시점 수)는 하위 호환용으로만 남기고 기본값 0(미적용).

출력
  <out_prefix>_by_hospital.csv   병원 × arm 시드평균 지표 (n_stays, n_death_stays, n_pos 포함)
  <out_prefix>_summary.json      대응 요약: 병원 수, 제안<기준 병원 비율, 재원 가중 ΔECE, Wilcoxon p
  <out_prefix>.pdf               병원별 산점(기준 vs 제안), --fig_metrics 로 지표 선택 (기본 auprc auroc)

사용 예 (저장소 루트):
  H=$(ls artifacts_v2/preds/external/preds_grgrud_markov_s{1..5}.parquet | paste -sd,)
  G=$(ls artifacts_v2/preds/external/preds_grud_s{1..5}.parquet  | paste -sd,)
  python hospital_strata_eval.py --pred grgrud_markov=$H --pred grud=$G \
      --eicu_parquet model_data_eicu.parquet --base grud --proposed grgrud_markov \
      --min_stays 300 --min_death_stays 10 --out_prefix artifacts_v2/figs/external/hospital_strata
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score

import plot_common as _pc
LABEL = dict(_pc.DISPLAY)   # v2 keys (model_registry.py)
COLOR = dict(_pc.COLORS)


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


def metrics(y, p, n_bins):
    out = {"brier": float(np.mean((p - y) ** 2)), "ece": ece_quantile(y, p, n_bins),
           "mean_p_neg": float(p[y == 0].mean()) if (y == 0).any() else np.nan}
    if y.min() != y.max():
        out["auroc"] = float(roc_auc_score(y, p)); out["auprc"] = float(average_precision_score(y, p))
    else:
        out["auroc"] = out["auprc"] = np.nan
    return out


def hospital_counts(d: pd.DataFrame) -> pd.DataFrame:
    """Per hospital: n_stays, n_death_stays (stays with any y==1 at a valid
    timepoint — d holds valid timepoints only), n_pos (positive timepoints)."""
    st = d.groupby(["hospitalid", "stay_id"])["y"].max().ge(0.5).rename("death").reset_index()
    out = st.groupby("hospitalid").agg(n_stays=("stay_id", "nunique"), n_death_stays=("death", "sum"))
    out["n_pos"] = d.groupby("hospitalid")["y"].sum().round().astype(int)
    return out.astype(int)


def hospital_included(counts: pd.DataFrame, min_stays: int, min_death_stays: int,
                      min_pos: int = 0) -> pd.Series:
    """Inclusion rule: n_stays >= min_stays AND n_death_stays >= min_death_stays
    (AND n_pos >= min_pos, legacy; 0 = off)."""
    return ((counts["n_stays"] >= min_stays) & (counts["n_death_stays"] >= min_death_stays)
            & (counts["n_pos"] >= min_pos))


def load_seed_set(spec):
    paths = [s for s in spec.split(",") if s]
    df = None
    for i, pth in enumerate(paths):
        d = pd.read_parquet(pth, columns=["stay_id", "grid", "p", "y", "y_valid"])
        d = d[d.y_valid == 1].drop(columns="y_valid").rename(columns={"p": f"p_s{i}"})
        df = d if df is None else df.merge(d.drop(columns="y"), on=["stay_id", "grid"], how="inner", validate="1:1")
    return df, len(paths)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", action="append", required=True, metavar="KEY=PATH[,PATH...]")
    ap.add_argument("--eicu_parquet", required=True)
    ap.add_argument("--hospital_csv", default=None)
    ap.add_argument("--base", default="grud"); ap.add_argument("--proposed", default="grgrud_markov")
    ap.add_argument("--min_stays", type=int, default=300, help="병원당 최소 입실 수")
    ap.add_argument("--min_death_stays", type=int, default=10,
                    help="병원당 최소 사망 입실 수 (y_valid==1 시점 중 y==1 이 있는 입실)")
    ap.add_argument("--min_pos", type=int, default=0,
                    help="(하위 호환) 병원당 최소 양성 시점 수; 기본 0 = 적용 안 함")
    ap.add_argument("--ece_bins", type=int, default=20)
    ap.add_argument("--out_prefix", required=True)
    ap.add_argument("--fig_metrics", nargs="+", default=["auprc", "auroc"],
                    help="그림 패널 지표 (기본: auprc auroc; 보정 그림은 ece brier)")
    a = ap.parse_args()

    hosp = pd.read_parquet(a.eicu_parquet, columns=["stay_id", "hospitalid"]).drop_duplicates("stay_id")
    sets = {}
    for spec in a.pred:
        key, paths = spec.split("=", 1)
        sets[key] = load_seed_set(paths)
        print(f"  [{key}] {sets[key][1]} seeds, {len(sets[key][0]):,} valid timepoints")

    rows = []
    for key, (df, k) in sets.items():
        d = df.merge(hosp, on="stay_id", how="left")
        assert d.hospitalid.notna().all(), f"[{key}] hospitalid missing for some stays"
        counts = hospital_counts(d)
        incl = hospital_included(counts, a.min_stays, a.min_death_stays, a.min_pos)
        for hid, g in d.groupby("hospitalid"):
            if not incl.loc[hid]:
                continue
            y = g.y.to_numpy(float)
            c = counts.loc[hid]
            per_seed = [metrics(y, g[f"p_s{i}"].to_numpy(float), a.ece_bins) for i in range(k)]
            rec = {"hospitalid": int(hid), "arm": key, "n_stays": int(c.n_stays),
                   "n_death_stays": int(c.n_death_stays), "n_obs": len(g),
                   "n_pos": int(c.n_pos), "pos_rate": float(y.mean())}
            for m in ("auroc", "auprc", "brier", "ece", "mean_p_neg"):
                rec[m] = float(np.nanmean([ps[m] for ps in per_seed]))
            rows.append(rec)
    tab = pd.DataFrame(rows)
    n_all = int(len(counts))
    print(f"  hospitals: {n_all} with predictions, {int(incl.sum())} included "
          f"(n_stays >= {a.min_stays}, n_death_stays >= {a.min_death_stays}"
          + (f", n_pos >= {a.min_pos}" if a.min_pos else "") + ")")
    if tab.empty:
        raise SystemExit("no hospital meets the inclusion criteria — nothing to evaluate")
    if a.hospital_csv:
        hc = pd.read_csv(a.hospital_csv)
        keep = [c for c in ("hospitalid", "region", "numbedscategory", "teachingstatus") if c in hc.columns]
        tab = tab.merge(hc[keep], on="hospitalid", how="left")
    os.makedirs(os.path.dirname(a.out_prefix) or ".", exist_ok=True)
    tab.to_csv(f"{a.out_prefix}_by_hospital.csv", index=False)

    # ── 대응 요약 (병원 = 대응 단위) ──
    wide = tab.pivot(index="hospitalid", columns="arm", values="ece")
    nst = tab[tab.arm == a.base].set_index("hospitalid")["n_stays"]
    summary = {"n_hospitals": int(len(wide)), "n_hospitals_with_predictions": n_all,
               "inclusion": {"min_stays": a.min_stays, "min_death_stays": a.min_death_stays,
                             "min_pos_timepoints": a.min_pos,
                             "death_stay_definition": "stay with y==1 at any y_valid==1 timepoint"},
               "stays_covered": int(nst.sum()),
               "death_stays_covered": int(tab[tab.arm == a.base]["n_death_stays"].sum()),
               "pairs": {}}
    for other in [c for c in wide.columns if c != a.proposed]:
        w = wide[[a.proposed, other]].dropna()
        delta = w[other] - w[a.proposed]  # >0 이면 제안이 낮음(우위)
        wt = nst.loc[w.index]
        stat = wilcoxon(delta) if len(delta) >= 10 else None
        summary["pairs"][f"{a.proposed}_vs_{other}"] = {
            "n": int(len(delta)),
            "frac_proposed_lower_ece": float((delta > 0).mean()),
            "median_delta_ece": float(delta.median()),
            "stay_weighted_delta_ece": float(np.average(delta, weights=wt)),
            "wilcoxon_p": float(stat.pvalue) if stat else None,
        }
        print(f"  {a.proposed} vs {other}: {len(delta)} hospitals, proposed lower in "
              f"{100*(delta>0).mean():.0f}%, weighted ΔECE={np.average(delta, weights=wt):+.4f}, "
              f"Wilcoxon p={stat.pvalue if stat else float('nan'):.3g}")
    for m in ("brier", "auroc"):
        wm = tab.pivot(index="hospitalid", columns="arm", values=m)
        if a.base in wm and a.proposed in wm:
            d = (wm[a.base] - wm[a.proposed]).dropna()
            summary[f"frac_proposed_better_{m}"] = float((d > 0).mean() if m == "brier" else (d < 0).mean())
    json.dump(summary, open(f"{a.out_prefix}_summary.json", "w"), indent=2)

    # ── 그림: 병원별 산점 (기준 vs 제안), 지표별 패널 ──
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mets = a.fig_metrics
    fig, axes = plt.subplots(1, len(mets), figsize=(3.5 * len(mets), 3.3), squeeze=False)
    for ax, m in zip(axes[0], mets):
        wm = tab.pivot(index="hospitalid", columns="arm", values=m)[[a.base, a.proposed]].dropna()
        sz = 8 + 60 * nst.loc[wm.index] / nst.max()
        ax.scatter(wm[a.base], wm[a.proposed], s=sz, alpha=.55, color=COLOR.get(a.proposed, "k"), lw=0)
        lo, hi = float(wm.min().min()), float(wm.max().max()); pad = (hi - lo) * .05
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], ls="--", color="grey", lw=.8)
        ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad); ax.set_aspect("equal")
        better = (wm[a.proposed] > wm[a.base]) if m in ("auroc", "auprc") else (wm[a.proposed] < wm[a.base])
        name = m.upper() if m in ("auroc", "auprc", "ece") else m.capitalize()
        ax.set_xlabel(f"{name}, {LABEL.get(a.base, a.base)}"); ax.set_ylabel(f"{name}, {LABEL.get(a.proposed, a.proposed)}")
        ax.set_title(f"{name}: {LABEL.get(a.proposed, a.proposed)} better in {100 * better.mean():.0f}% of {len(wm)} hospitals", fontsize=8)
        ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{a.out_prefix}.pdf")
    print(f"[saved] {a.out_prefix}_by_hospital.csv / _summary.json / .pdf")


if __name__ == "__main__":
    main()

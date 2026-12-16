#!/usr/bin/env python3
"""table1_cohort.py — Table 1 (tab:data) numbers from the fold parquets.

Usage (server):
    source ~/venvs/grgrud/bin/activate
    python table1_cohort.py --root artifacts_v2 --out artifacts_v2/metrics/table1_cohort.json

Prints one row per split and writes the same numbers as json.
Splits: analysis cohort (= development + internal test), development (fold_0 train+val),
internal test, external test. Patients come from folds/groups/*.parquet.
"""
import argparse, json, os
import pandas as pd

COLS = ["stay_id", "grid", "y_death_nextgrid", "mask_death_valid_aligned", "time_mask"]


def stats(df, pid):
    v = (df["mask_death_valid_aligned"] > 0.5) & (df["time_mask"] > 0.5) & df["y_death_nextgrid"].notna()
    vy = df["y_death_nextgrid"][v]
    stay_pos = vy.groupby(df["stay_id"][v]).max()
    return {
        "patients": int(pid.nunique()),
        "stays": int(df["stay_id"].nunique()),
        "grid_points": int(len(df)),
        "valid_points": int(v.sum()),
        "stay_positive_rate_pct": round(100 * float(stay_pos.mean()), 2),
        "timepoint_positive_rate_pct": round(100 * float(vy.mean()), 2),
        "stays_without_valid_point": int(df["stay_id"].nunique() - stay_pos.shape[0]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="artifacts_v2")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    F = os.path.join(a.root, "folds")
    rd = lambda p: pd.read_parquet(os.path.join(F, p), columns=COLS)
    tr, va = rd("cv/fold_0/train.parquet"), rd("cv/fold_0/val.parquet")
    it, ex = rd("internal/test.parquet"), rd("external/test.parquet")
    ss = pd.read_parquet(os.path.join(F, "groups/stay_subject.parquet"))
    ce = pd.read_parquet(os.path.join(F, "groups/cluster_external.parquet"))
    print("[cols] stay_subject:", list(ss.columns), "| cluster_external:", list(ce.columns))
    s2p = ss.set_index(ss.columns[0])[ss.columns[1]]
    c2p = ce.set_index(ce.columns[0])[ce.columns[1]]
    dev = pd.concat([tr, va], ignore_index=True)
    ana = pd.concat([dev, it], ignore_index=True)
    out = {
        "analysis_cohort": stats(ana, ana["stay_id"].map(s2p)),
        "development": stats(dev, dev["stay_id"].map(s2p)),
        "internal_test": stats(it, it["stay_id"].map(s2p)),
        "external_test": stats(ex, ex["stay_id"].map(c2p)),
    }
    for k, v in out.items():
        miss = int(out[k]["patients"] == 0)
        print(f"{k:16s} " + " | ".join(f"{kk}={vv}" for kk, vv in v.items()))
    for k in out:
        if pd.isna(out[k]["patients"]) or out[k]["patients"] == 0:
            print(f"[WARN] {k}: patient map failed (check group parquet columns above)")
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)
        print("[saved]", a.out)


if __name__ == "__main__":
    main()

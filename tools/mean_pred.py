#!/usr/bin/env python
"""tools/mean_pred.py — seed-mean predicted probability vs observed event rate per arm and split.

Reads artifacts_v2/preds/{internal,external}/preds_<arm>_s{1..5}.parquet (export stage output),
averages the predicted probability over valid timepoints for each seed, then over seeds.
Used for the overall-bias (over-/under-prediction) statements in the manuscript (Sec. 4.5).

Usage (from the repo root, after `export`/`recalib`):
    python tools/mean_pred.py --preds_dir artifacts_v2/preds --out results/mean_pred.json
Arms: by default the reported arms (model_registry.DEFAULT_ARMS) plus the Platt-recalibrated
GRU-D and GR-GRU-D; override with --arms.
"""
import argparse, glob, json, os, re, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import model_registry as reg
REPORTED = list(reg.DEFAULT_ARMS) + ["grud_platt", f"{reg.PROPOSED}_platt"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds_dir", default="artifacts_v2/preds")
    ap.add_argument("--splits", nargs="+", default=["internal", "external"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--out", default="mean_pred.json")
    ap.add_argument("--arms", nargs="+", default=REPORTED, help="arm keys to include (default: reported arms)")
    a = ap.parse_args()

    out = {}
    for sp in a.splits:
        out[sp] = {}
        for f in sorted(glob.glob(os.path.join(a.preds_dir, sp, f"preds_*_s{a.seeds[0]}.parquet"))):
            arm = re.search(r"preds_(.+)_s%d\.parquet" % a.seeds[0], os.path.basename(f)).group(1)
            if arm not in a.arms:
                continue
            ms, obs = [], None
            for s in a.seeds:
                d = pd.read_parquet(f.replace(f"_s{a.seeds[0]}.", f"_s{s}."))
                v = d["y_valid"].astype(bool) if "y_valid" in d else d["valid"].astype(bool)
                ms.append(float(d.loc[v, "p"].mean()))
                obs = float(d.loc[v, "y"].mean())
            out[sp][arm] = {"mean_pred": float(np.mean(ms)), "mean_pred_by_seed": ms, "observed": obs}
            print(f"{sp} {arm:22s} mean_pred={np.mean(ms):.4f} observed={obs:.4f}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print("[saved]", a.out)

if __name__ == "__main__":
    main()

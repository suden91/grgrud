#!/usr/bin/env python3
"""merge_boot_jsons.py — assemble the two json files that run_cpu_split_external.sh splits up.

  per_model_metrics.json      <- per_model_metrics__part_<key>.json  (union of "models")
  paired_vs_<PROPOSED>.json   <- paired_<PROPOSED>_vs_grud.json (S2 job) +
                                 paired_<PROPOSED>_vs_<m>__single.json (m = other comparators),
                                 Bonferroni x(#comparators) added per metric, family = main_x3.

Valid because export_timepoint_predictions.py draws the bootstrap resamples of every model /
every pair from SeedSequence(boot_seed) independently of the other models or pairs in the call
and independently of --n_jobs, so the rows are bit-identical to a single multi-model call.
The script checks n_boot / boot_seed / cluster_map agree across parts and refuses to overwrite
an existing target unless --force.

  python merge_boot_jsons.py --root artifacts_v2 --split external [--arms grud grud_fc cwlstm] [--force]
"""
import argparse, glob, json, os, sys
import numpy as np


def bonferroni(p):
    p = np.asarray(p, float); m = p.size; ok = np.isfinite(p)
    out = np.full_like(p, np.nan); out[ok] = np.minimum(1.0, m * p[ok]); return out.tolist()


def load(p):
    with open(p) as f:
        return json.load(f)


def same(parts, key):
    vals = {json.dumps(d.get(key), sort_keys=True) for d in parts}
    if len(vals) != 1:
        sys.exit(f"[merge] '{key}' differs across parts: {vals}")


def merge_metrics(met_dir, force, order=None):
    target = os.path.join(met_dir, "per_model_metrics.json")
    parts = sorted(glob.glob(os.path.join(met_dir, "per_model_metrics__part_*.json")))
    if not parts:
        print("[merge] no metrics parts found; skip"); return
    if os.path.exists(target) and not force:
        sys.exit(f"[merge] {target} exists — use --force to overwrite")
    ds = [load(p) for p in parts]
    for k in ("n_boot", "boot_seed", "cluster_map", "cluster_unit", "seed_aggregation"):
        same(ds, k)
    out = dict(ds[0]); models = {}
    for p, d in zip(parts, ds):
        for k, v in d["models"].items():
            if k in models:
                sys.exit(f"[merge] duplicate model key {k} in {p}")
            models[k] = v
    order = [k for k in (order or []) if k in models] + [k for k in models if k not in (order or [])]
    out["models"] = {k: models[k] for k in order}
    out["merged_from"] = [os.path.basename(p) for p in parts]
    with open(target, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[merge] wrote {target}: models={list(out['models'])}")


def merge_paired(cmp_dir, proposed, others, force):
    target = os.path.join(cmp_dir, f"paired_vs_{proposed}.json")
    if os.path.exists(target) and not force:
        sys.exit(f"[merge] {target} exists — use --force to overwrite")
    srcs = []
    for m in others:
        cand = [os.path.join(cmp_dir, f"paired_{proposed}_vs_{m}__single.json"),
                os.path.join(cmp_dir, f"paired_{proposed}_vs_{m}.json")]
        p = next((c for c in cand if os.path.exists(c)), None)
        if p is None:
            sys.exit(f"[merge] missing pair json for {m}: tried {cand}")
        srcs.append((m, p))
    ds = [load(p) for _, p in srcs]
    for k in ("n_boot", "boot_seed", "cluster_map", "cluster_unit", "ece_bins", "seed_aggregation",
              "n_clusters", "n_stays", "calibration_reported", "metrics"):
        same(ds, k)
    same([{"b": d["seed_sets"].get("base") or d["seed_sets"].get(proposed)} for d in ds], "b")
    rows = []
    for (m, p), d in zip(srcs, ds):
        rs = [r for r in d["comparisons"] if r["other"] in (f"preds_{m}", m)]
        if len(rs) != 1:
            sys.exit(f"[merge] {p}: expected one comparison row for {m}, got {[r['other'] for r in d['comparisons']]}")
        r = dict(rs[0]); r.pop("_source", None); r["_source"] = os.path.basename(p); rows.append(r)
    for key in ("d_auroc_p", "d_auprc_p", "d_brier_p", "d_ece_p"):
        for r, a in zip(rows, bonferroni([r[key] for r in rows])):
            r[key + "_bonf"] = a
    out = dict(ds[0])
    out.update({
        "method": ds[0]["method"].split(";")[0] + "; Bonferroni multiple-comparison correction",
        "family": f"main_x{len(rows)}", "multiplicity": "bonferroni", "correction": "bonferroni",
        "family_scope": "per-metric across the --compare_to comparisons",
        "family_size_per_metric": len(rows),
        "bonferroni_family": [r["other"] for r in rows],
        "merged_from": [os.path.basename(p) for _, p in srcs],
        "comparisons": rows,
    })
    ss = {}
    for d in ds:
        for k, v in d.get("seed_sets", {}).items():
            if k in ss and ss[k] != v:
                sys.exit(f"[merge] seed_sets[{k}] differs across parts")
            ss[k] = v
    out["seed_sets"] = ss
    with open(target, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[merge] wrote {target}: family={[r['other'] for r in rows]}")
    for r in rows:
        print(f"   vs {r['other']}: dAUPRC={r['d_auprc']:+.4f} ({r['d_auprc_ci_lo']:+.4f},{r['d_auprc_ci_hi']:+.4f}) "
              f"p={r['d_auprc_p']:.4f} p_bonf={r['d_auprc_p_bonf']:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="artifacts_v2"); ap.add_argument("--split", default="external")
    ap.add_argument("--proposed", default="grgrud_markov")
    ap.add_argument("--arms", nargs="*", default=["grud", "grud_fc", "cwlstm"],
                    help="comparators in the main family, in table order")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", choices=("metrics", "paired"), default=None)
    a = ap.parse_args()
    if a.only in (None, "metrics"):
        merge_metrics(os.path.join(a.root, "metrics", a.split), a.force,
                      order=["grud", "grud_fc", a.proposed, "cwlstm", "grud_platt", f"{a.proposed}_platt"])
    if a.only in (None, "paired"):
        merge_paired(os.path.join(a.root, "compare", a.split), a.proposed, a.arms, a.force)


if __name__ == "__main__":
    main()

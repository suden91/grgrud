#!/usr/bin/env python3
"""
collect_paper_numbers.py (v2) — gather every number behind the v2 tables into
<root>/paper_numbers/ and write <root>/paper_numbers/paper_numbers.md.

Reads ONLY the v2 layout written by run_pipeline.sh (default root artifacts_v2/):
  folds/meta.json                                   split sizes, strata balance
  cv_<arm>/summary_seed_<s>.json                    HPO params, input-decay stats
  metrics/{internal,external}/per_model_metrics.json
  compare/{internal,external}/paired_vs_<PROPOSED>.json (+ paired_<PROPOSED>[_<m>]_vs_grud_<m>.json,
                                                    paired_grud_fc_vs_grud.json = H3(c))
  compare/shift_interaction.json (+ _vs_grud_<m>.json)
  metrics/recalib_params.json
Missing files are listed, never silently skipped.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil

import model_registry as reg

SPLITS = ("internal", "external")
RECALIB_METHODS = ("platt", "ts")
# Sign convention (shift_interaction.py / export_timepoint_predictions.py):
# Delta = GR-GRU-D - other. AUROC/AUPRC/IPA: >0 favours GR-GRU-D; Brier/ECE: <0.
# DiD = Delta_external - Delta_internal, so a gain that GROWS under shift is
# DiD > 0 for AUROC/AUPRC/IPA but DiD < 0 for Brier/ECE.
SIGN_NOTE = ("sign: AUROC/AUPRC/IPA >0 favours GR-GRU-D; Brier/ECE <0 favours GR-GRU-D")
H3C_SIGN_NOTE = ("Δ = grud_fc − grud; AUROC/AUPRC >0 and Brier/ECE <0 favour grud_fc; "
                 "raw p (no correction)")
DID_NOTE = ("gain grows under shift <=> DiD >0 for AUPRC/IPA/AUROC, DiD <0 for Brier/ECE")


def load(p):
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def f4(x):
    try:
        return f"{float(x):.4f}"
    except (TypeError, ValueError):
        return "—"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="artifacts_v2")
    a = ap.parse_args()
    R = a.root
    out_dir = os.path.join(R, "paper_numbers"); os.makedirs(out_dir, exist_ok=True)
    L, missing = [f"# paper_numbers (v2) — root={R}\n"], []

    def need(rel):
        p = os.path.join(R, rel)
        if os.path.exists(p):
            dst = os.path.join(out_dir, rel.replace("/", "__"))
            shutil.copy(p, dst)
            return load(p)
        missing.append(rel)
        return None

    meta = need("folds/meta.json")
    if meta:
        cv = meta.get("cv", {})
        L.append("## Splits (patient-level, stratified y_stay × LOS-median)")
        L.append(f"  internal test: {json.dumps(cv.get('internal_test'))}")
        for k, v in (cv.get("strata_balance") or {}).items():
            parts = [f"{n}: stays={v[n]['stays']} pos={v[n]['pos_stay_rate']:.4f} LOSmed={v[n]['los_median_hours']:.1f}"
                     for n in v if n != "max_abs_share_diff"]
            L.append(f"  {k}: max|Δshare|={v['max_abs_share_diff']:.4f} | " + " | ".join(parts))
        L.append("")

    L.append("## Arms: HPO best params (frozen across seeds), learned GRU-D input decay, "
             "final-resplit strata (all seeds)")
    for k in reg.DEFAULT_ARMS:
        paths = sorted(glob.glob(os.path.join(R, f"cv_{k}", "summary_seed_*.json")))
        if not paths:
            missing.append(f"cv_{k}/summary_seed_*.json")
            continue
        sms = [need(os.path.relpath(p, R)) for p in paths]
        sms = [x for x in sms if x]
        if not sms:
            continue
        sm = sms[0]
        bp = (sm.get("cv_hpo") or {}).get("best_params")
        decs = [x.get("input_decay") for x in sms]
        if all(d is None for d in decs):
            dec_s = "n/a (no GRU-D cell)"
        else:
            decs = [d for d in decs if d is not None]
            dec_s = (f"W_gamma_x zeros max over seeds={max(d['W_gamma_x']['n_exact_zero'] for d in decs)} "
                     f"| W_gamma_x median (seed {sm.get('seed')})={decs[0]['W_gamma_x']['median']:.4f} "
                     f"gamma@24h median={decs[0]['gamma_x_median_at_delta_24h']:.3f}")
        rb = [((x.get("final_training") or {}).get("strata_balance") or {}).get("max_abs_share_diff")
              for x in sms]
        rb = [v for v in rb if v is not None]
        rb_s = f"resplit max|Δshare| max over seeds={max(rb):.4f}" if rb else "resplit strata n/a"
        L.append(f"  {k:14s} seeds={len(sms)} params={json.dumps(bp)} | {dec_s} | {rb_s} | "
                 f"bounds_hit={sm.get('hpo_boundary_hits')}")
    L.append("")

    for sp in SPLITS:
        mm = need(f"metrics/{sp}/per_model_metrics.json")
        L.append(f"## Table — per-model metrics, {sp} test (seed mean; 95% CI)")
        if mm:
            for k, r in mm.get("models", {}).items():
                L.append(f"  {reg.label(k):24s} AUROC {f4(r.get('roc_auc'))} ({f4(r.get('roc_auc_ci_lo'))}, {f4(r.get('roc_auc_ci_hi'))})"
                         f" | AUPRC {f4(r.get('pr_auc'))} ({f4(r.get('pr_auc_ci_lo'))}, {f4(r.get('pr_auc_ci_hi'))})"
                         f" | Brier {f4(r.get('brier'))} | CITL {f4(r.get('citl'))} ({f4(r.get('citl_ci_lo'))}, {f4(r.get('citl_ci_hi'))})"
                         f" | prev {f4(r.get('event_rate'))}")
        L.append("")
        main_hdr = f"Paired Δ = GR-GRU-D − other, {sp}"
        files = [(f"compare/{sp}/paired_vs_{reg.PROPOSED}.json", f"{main_hdr} — main family (Bonferroni ×4)  [{SIGN_NOTE}]")]
        for m in RECALIB_METHODS:
            files += [(f"compare/{sp}/paired_{reg.PROPOSED}_vs_grud_{m}.json", f"{main_hdr} — vs GRU-D+{m} (family 1)  [{SIGN_NOTE}]"),
                      (f"compare/{sp}/paired_{reg.PROPOSED}_{m}_vs_grud_{m}.json", f"{main_hdr} — both {m} (family 1)  [{SIGN_NOTE}]")]
        files.append((f"compare/{sp}/paired_grud_fc_vs_grud.json",
                      f"H3(c) 탐색적, 다중성 보정 없음 — Paired Δ = grud_fc − grud, {sp}  [{H3C_SIGN_NOTE}]"))
        calib = {}   # model -> per-model calibration row (first compare file that has it)
        for rel, title in files:
            c = need(rel)
            if not c:
                continue
            for r in c.get("comparisons", []):
                for side in ("base", "other"):
                    name = r[side].replace("preds_", "")
                    if name not in calib and f"citl_{side}" in r:
                        calib[name] = {m: (r.get(f"{m}_{side}"), r.get(f"{m}_{side}_ci_lo"),
                                           r.get(f"{m}_{side}_ci_hi"))
                                       for m in ("slope", "citl", "intercept", "ece")}
            L.append(f"## {title}")
            for r in c.get("comparisons", []):
                cells = []
                raw = c.get("multiplicity") == "none"
                for m in ("auroc", "auprc", "brier", "ece"):
                    pb = r.get(f"d_{m}_p") if raw else r.get(f"d_{m}_p_bonf", r.get(f"d_{m}_p"))
                    cells.append(f"{m} {float(r[f'd_{m}']):+.4f} ({float(r[f'd_{m}_ci_lo']):+.4f},{float(r[f'd_{m}_ci_hi']):+.4f}) "
                                 f"{'p' if raw else 'p_adj'}={f4(pb)}")
                L.append(f"  vs {r['other'].replace('preds_', ''):22s} " + " | ".join(cells))
            L.append("")
        if calib:
            L.append(f"## Calibration, {sp} test (point; 95% CI) — slope target 1, CITL target 0 "
                     f"(>0 under-prediction, <0 over-prediction); joint intercept = fit with slope, not CITL")
            for name, v in calib.items():
                cell = lambda m: f"{f4(v[m][0])} ({f4(v[m][1])}, {f4(v[m][2])})"
                L.append(f"  {name:22s} slope {cell('slope')} | CITL {cell('citl')} | "
                         f"ECE {cell('ece')} | joint intercept {cell('intercept')}")
            L.append("")

    for rel in ["compare/shift_interaction.json"] + sorted(
            os.path.relpath(p, R) for p in glob.glob(os.path.join(R, "compare/shift_interaction_vs_*.json"))):
        s = need(rel)
        if not s:
            continue
        L.append(f"## Shift interaction — DiD = Δexternal − Δinternal ({os.path.basename(rel)}; {s['family']})")
        L.append(f"  [{DID_NOTE}]")
        for r in s["rows"]:
            cells = [f"{m} DiD {r['did'][m]['did']:+.4f} ({r['did'][m]['ci'][0]:+.4f},{r['did'][m]['ci'][1]:+.4f}) "
                     f"p_bonf={f4(r['did'][m]['p_bonf'])}" for m in ("auprc", "brier", "ipa", "ece", "auroc")]
            L.append(f"  vs {r['other']:14s} " + " | ".join(cells))
            L.append(f"     prevalence internal={r['internal']['info']['prevalence']:.4f} "
                     f"external={r['external']['info']['prevalence']:.4f}")
        L.append("")

    rc = need("metrics/recalib_params.json")
    if rc:
        L.append("## Recalibration (fitted on each seed's early-stop holdout)")
        for f in rc["fits"]:
            parts = [f"{t} ECE {f[t + '_before']['ece']:.4f}->{f[t + '_after']['ece']:.4f}"
                     for t in SPLITS if t + "_before" in f]
            L.append(f"  {f['key']:8s} s{f['seed']} {f['method']:5s} {json.dumps(f['params'])} | " + " | ".join(parts))
        L.append("")

    L.append("## Missing inputs")
    L.extend(f"  [missing] {m}" for m in missing) if missing else L.append("  (none)")
    md = os.path.join(out_dir, "paper_numbers.md")
    with open(md, "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"[saved] {md}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""apply_fast_boot.py — switch export_timepoint_predictions.py to the fast_boot bootstrap kernels.

Edits exactly two Parallel(...) blocks (compare() and per_model_metrics()) and adds a
"bootstrap_impl" provenance key to both output payloads. Refuses to run unless the original
text is found exactly once; writes export_timepoint_predictions_lbfgs_backup.py first.
    python apply_fast_boot.py            # in the repo root
"""
import hashlib, shutil, sys
p = "export_timepoint_predictions.py"
s = open(p, encoding="utf-8").read()
print("before:", hashlib.sha256(s.encode()).hexdigest()[:16])

old_pair = '''        results = Parallel(n_jobs=n_jobs_eff, prefer="processes")(
            delayed(_paired_boot_chunk)(c, y, Pa, Pb, stay_indices, n_clusters,
                                        edges_a=edges_a, edges_b=edges_b,
                                        with_calib=with_calib)
            for c in chunks
        )
'''
new_pair = '''        # v2.2 fast path (fast_boot.py): weighted cluster bootstrap on the original rows —
        # same RandomState(seed) draws, same statistics (AUROC/AUPRC/Brier/ECE/CITL agree to
        # ~1e-15 with _paired_boot_chunk; slope/intercept = exact Newton MLE instead of lbfgs).
        import fast_boot as FB
        prep = FB.prepare(y, Pa, Pb, stay_indices, edges_a, edges_b, with_calib)
        results = Parallel(n_jobs=n_jobs_eff, prefer="processes")(
            delayed(FB.paired_boot_chunk)(c, prep) for c in chunks
        )
'''
old_met = '''        results = Parallel(n_jobs=n_jobs_eff, prefer="processes")(
            delayed(_metrics_boot_chunk)(c, y, P, stay_indices, n_clusters)
            for c in chunks
        )
'''
new_met = '''        # v2.2 fast path (fast_boot.py): same draws / statistics as _metrics_boot_chunk (~1e-15)
        import fast_boot as FB
        prep = FB.prepare_single(y, P, stay_indices)
        results = Parallel(n_jobs=n_jobs_eff, prefer="processes")(
            delayed(FB.metrics_boot_chunk)(c, prep) for c in chunks
        )
'''
old_meta_pair = '''            "seed_aggregation": "per-resample per-seed metric, then mean",
            "seed_sets": seed_sets,
'''
new_meta_pair = '''            "seed_aggregation": "per-resample per-seed metric, then mean",
            "bootstrap_impl": "fast_boot weighted cluster bootstrap (same draws; slope/intercept by Newton MLE)",
            "seed_sets": seed_sets,
'''
old_meta_met = '''        "seed_aggregation": "per-resample per-seed metric, then mean",
        "citl_definition"'''
new_meta_met = '''        "seed_aggregation": "per-resample per-seed metric, then mean",
        "bootstrap_impl": "fast_boot weighted cluster bootstrap (same draws)",
        "citl_definition"'''
for o in (old_pair, old_met, old_meta_pair, old_meta_met):
    n = s.count(o)
    if n != 1:
        sys.exit(f"[abort] expected exactly one match, found {n} for:\n{o[:80]}...")
if "fast_boot" in s:
    sys.exit("[abort] file already patched")
shutil.copy(p, "export_timepoint_predictions_lbfgs_backup.py")
for o, nw in ((old_pair, new_pair), (old_met, new_met), (old_meta_pair, new_meta_pair), (old_meta_met, new_meta_met)):
    s = s.replace(o, nw, 1)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("after: ", hashlib.sha256(s.encode()).hexdigest()[:16], "| backup: export_timepoint_predictions_lbfgs_backup.py")
import py_compile; py_compile.compile(p, doraise=True); print("compile ok")

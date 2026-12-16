#!/usr/bin/env bash
# tools/package_release.sh — assemble the public archive (Zenodo) from a finished artifacts_v2/.
#
# v2.2 edition. Copies ONLY the files listed in README section 7: result json/pdf, final weights of
# the four arms, HPO studies and logs, split meta and build logs, plus the v2.2 provenance files
# (split/merge parts, lbfgs-vs-fast_boot validation json, Table 1/2 numbers). Never copies
# patient-level derived data (folds/*.parquet, preds/*.parquet, modelling parquets) or HPO trial
# checkpoints.
#
# Usage (from the repo root, with ALL code changes committed):
#   bash tools/package_release.sh [ROOT=artifacts_v2] [OUT=release_v2.2] [VERSION=v2.2]
#   WEIGHTS=0 bash tools/package_release.sh ...   -> omit the 20 final_best.pt files (code + results only;
#      use until the PhysioNet DUA position on sharing weights trained on MIMIC-IV is confirmed)
#   -> OUT/artifacts_v2/...  + OUT/grgrud_<VERSION>_code.tar.gz + OUT/CODE_COMMIT + OUT/SHA256SUMS + OUT.tar.gz
set -euo pipefail
ROOT="${1:-${ROOT:-artifacts_v2}}"
OUT="${2:-${OUT:-release_v2.2}}"
VERSION="${3:-${VERSION:-v2.2}}"
WEIGHTS="${WEIGHTS:-1}"          # 0 = do not ship final_best.pt
ARMS_PAPER="grud grud_fc grgrud_markov cwlstm"
SEEDS="1 2 3 4 5"
SPLITS="internal external"

[ -d "$ROOT" ] || { echo "no $ROOT" >&2; exit 1; }
REPO="$(cd "$(dirname "$0")/.." && pwd)"

# 0. the code snapshot is `git archive HEAD`: refuse if code is modified or untracked
dirty="$(git -C "$REPO" status --porcelain -- '*.py' '*.sh' 'tools' 'tests' 'README.md' 'CHANGES_v2.2.md' 'requirements*.txt' 2>/dev/null | grep -v '/\.ipynb_checkpoints/' || true)"
if [ -n "$dirty" ]; then
  echo "[abort] commit these first (git archive HEAD would not include them):" >&2; echo "$dirty" >&2; exit 1
fi
for f in fast_boot.py merge_boot_jsons.py run_cpu_split_external.sh run_cpu_parallel.sh table1_cohort.py table_vars.py; do
  git -C "$REPO" ls-files --error-unmatch "$f" >/dev/null 2>&1 || { echo "[abort] $f is not tracked by git — git add it" >&2; exit 1; }
done
grep -q "fast_boot" "$REPO/export_timepoint_predictions.py" || { echo "[abort] export_timepoint_predictions.py is not the fast_boot version that produced the results" >&2; exit 1; }

# 1. derived file kept for backward compatibility of the README layout / old table scripts:
#    per_model_metrics_platt.json = the *_platt entries of per_model_metrics.json (same numbers)
for sp in $SPLITS; do
  python - "$ROOT/metrics/$sp/per_model_metrics.json" "$ROOT/metrics/$sp/per_model_metrics_platt.json" <<'PY'
import json, sys
src, dst = sys.argv[1:3]
d = json.load(open(src)); m = {k: v for k, v in d["models"].items() if k.endswith("_platt")}
assert m, f"{src}: no *_platt models"
out = dict(d); out["models"] = m; out["derived_from"] = "per_model_metrics.json (same job, same resamples; subset of models)"
json.dump(out, open(dst, "w"), indent=2); print(f"  derived {dst}: {sorted(m)}")
PY
done

rm -rf "$OUT"; mkdir -p "$OUT/artifacts_v2"
need=0
cp_req() { local f="$1"; if [ -f "$ROOT/$f" ]; then mkdir -p "$OUT/artifacts_v2/$(dirname "$f")"; cp -p "$ROOT/$f" "$OUT/artifacts_v2/$f";
  else echo "  [MISSING] $f" >&2; need=1; fi; }
cp_opt() { local f="$1"; [ -f "$ROOT/$f" ] && { mkdir -p "$OUT/artifacts_v2/$(dirname "$f")"; cp -p "$ROOT/$f" "$OUT/artifacts_v2/$f"; } || true; }
cp_glob() { local g; for g in $ROOT/$1; do [ -f "$g" ] && cp_opt "${g#$ROOT/}" || true; done; return 0; }

for sp in $SPLITS; do
  cp_req "metrics/$sp/per_model_metrics.json"
  cp_req "metrics/$sp/per_model_metrics_platt.json"
  cp_opt "metrics/$sp/metrics.log"
  cp_glob "metrics/$sp/per_model_metrics__part_*.json"; cp_glob "metrics/$sp/metrics_part_*.log"      # v2.2 split parts (external)
  cp_req "compare/$sp/paired_vs_grgrud_markov.json"
  cp_req "compare/$sp/paired_grud_fc_vs_grud.json"
  cp_req "compare/$sp/paired_grgrud_markov_vs_grud.json"           # S2 (family of 1) — also a merge input in v2.2
  cp_req "compare/$sp/paired_grgrud_markov_vs_grud_platt.json"
  cp_req "compare/$sp/paired_grgrud_markov_platt_vs_grud_platt.json"
  cp_glob "compare/$sp/paired_*__single.json"; cp_glob "compare/$sp/compare_single_*.log"              # v2.2 split parts (external)
  cp_glob "compare/$sp/paired_*__lbfgs.json"; cp_glob "compare/$sp/compare_*__lbfgs.log"                # original-kernel runs kept as validation of fast_boot
  cp_opt "compare/$sp/compare.log"; cp_opt "compare/$sp/compare_h3c.log"; cp_opt "compare/$sp/compare_s2.log"
  cp_opt "compare/$sp/compare_h4_platt.log"; cp_opt "compare/$sp/compare_h4_both_platt.log"
done
cp_req "metrics/recalib_params.json"
if [ -f "$ROOT/metrics/recalib_params.json" ]; then
  python - "$ROOT/metrics/recalib_params.json" <<'PY' || need=1
import json, sys
fits = json.load(open(sys.argv[1]))["fits"]
have = {(f["key"], f["method"], int(f["seed"])) for f in fits}
want = {(k, "platt", s) for k in ("grud", "grgrud_markov") for s in range(1, 6)}
miss = sorted(want - have)
if miss:
    print(f"  [MISSING] recalib_params.json lacks Platt fits: {miss}", file=sys.stderr); sys.exit(1)
PY
fi
cp_req "metrics/mean_pred.json"
if [ -f "$ROOT/metrics/pr_at_recall.json" ]; then cp_req "metrics/pr_at_recall.json"; else cp_req "pr_at_recall.json"; fi   # Sec. 4.4 (pr_at_recall.py)
cp_req "metrics/table1_cohort.json"                    # Table 1
cp_opt "metrics/table_vars.json"; cp_opt "metrics/table_vars.tex"   # Table 2 (thesis)
cp_req "figs/fig_pr.pdf"; cp_req "figs/fig_pr.json"
cp_req "folds/meta.json"
cp_opt "build_mimic4.log"; cp_opt "build_eicu.log"; cp_opt "build_folds.log"   # pipeline.log is a raw run log and is not shipped
for a in $ARMS_PAPER; do
  cp_req "hpo_${a}.db"
  cp_req "cv_${a}/optuna_best_params.json"; cp_opt "cv_${a}/hpo.log"
  for s in $SEEDS; do
    [ "$WEIGHTS" = "0" ] || cp_req "cv_${a}/final_model/seed_${s}/final_best.pt"
    cp_opt "cv_${a}/summary_seed_${s}.json"; cp_opt "cv_${a}/eval_seed_${s}.log"
  done
done
[ "$need" -eq 0 ] || { echo "required files missing — archive not built" >&2; exit 1; }

# never ship these even if a pattern above matched them
find "$OUT" -name '.ipynb_checkpoints' -type d -prune -exec rm -rf {} + 2>/dev/null || true
find "$OUT" \( -name '*.parquet' -o -name 'cv_best.pt' \) -print -delete

# code snapshot for the archive (the git tag is the primary reference)
OUT_ABS="$(cd "$OUT" && pwd)"
git -C "$REPO" archive --format=tar.gz --prefix="grgrud_${VERSION}_code/" -o "$OUT_ABS/grgrud_${VERSION}_code.tar.gz" HEAD
git -C "$REPO" rev-parse HEAD > "$OUT_ABS/CODE_COMMIT"
[ "$WEIGHTS" = "0" ] && echo "final_best.pt weights not included in this archive (WEIGHTS=0); see README" > "$OUT_ABS/WEIGHTS_NOT_INCLUDED.txt"
( cd "$REPO" && pip freeze > "$OUT_ABS/requirements_lock_$(date +%Y%m%d).txt" 2>/dev/null ) || true

( cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS )
tar -C "$(dirname "$OUT")" -czf "$OUT.tar.gz" "$(basename "$OUT")"
echo "archive: $OUT.tar.gz ($(du -sh "$OUT.tar.gz" | cut -f1)); files: $(grep -c '' "$OUT/SHA256SUMS")"

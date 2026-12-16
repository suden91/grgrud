#!/usr/bin/env bash
# run_cpu_parallel.sh — metrics + compare stages of run_pipeline.sh as 12 independent jobs
# run concurrently (same commands, same output paths, so plots/collect/make_tables work unchanged).
#   usage:  P=4 JOBS=10 ./run_cpu_parallel.sh            # P jobs at a time, JOBS cores each (P*JOBS <= nproc)
#           DRY=1 ./run_cpu_parallel.sh                  # print the 12 commands only
#           SPLITS=internal P=4 JOBS=5 ./run_cpu_parallel.sh  # one split only
# Jobs are ordered longest-first (external family compare, external metrics, ...) so the
# critical path starts immediately. A job whose output json already exists is skipped.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # one BLAS thread per worker: no spin-wait oversubscription (joblib keeps these in the workers)
ROOT="${ROOT:-artifacts_v2}"; FOLDS_DIR="${FOLDS_DIR:-$ROOT/folds}"
ARMS="${ARMS:-$(python model_registry.py default_arms)}"
PROPOSED="${PROPOSED:-grgrud_markov}"; SEEDS="${SEEDS:-1 2 3 4 5}"
RECALIB_KEYS="${RECALIB_KEYS:-grud grgrud_markov}"; RECALIB_METHODS="${RECALIB_METHODS:-platt}"
N_BOOT="${N_BOOT:-5000}"; BOOT_SEED="${BOOT_SEED:-42}"; JOBS="${JOBS:-10}"; P="${P:-4}"
PREDS_DIR="$ROOT/preds"; MET_DIR="$ROOT/metrics"; CMP_DIR="$ROOT/compare"
seed_list() { local d="$1" k="$2" s f out=""; for s in $SEEDS; do f="$d/preds_${k}_s${s}.parquet"; [ -f "$f" ] && out="${out:+$out,}$f"; done; echo "$out"; }
others() { local a; for a in $ARMS; do [ "$a" != "$PROPOSED" ] && echo -n "$a "; done; }
cmap_of() { echo "$FOLDS_DIR/groups/cluster_$1.parquet"; }
COMMON="--n_boot $N_BOOT --boot_seed $BOOT_SEED --n_jobs $JOBS"

# full-family guard (same as run_pipeline.sh require_full_family, both splits)
for sp in internal external; do for a in $ARMS; do for s in $SEEDS; do
  [ -f "$PREDS_DIR/$sp/preds_${a}_s${s}.parquet" ] || { echo "[ERROR] missing $PREDS_DIR/$sp/preds_${a}_s${s}.parquet" >&2; exit 1; }
done; done; done
mkdir -p "$MET_DIR/internal" "$MET_DIR/external" "$CMP_DIR/internal" "$CMP_DIR/external" logs_v22

CMDS=()
add() { local out="$1"; shift; if [ -f "$out" ]; then echo "[skip] $out exists"; else CMDS+=("$*"); fi; }
SPLITS="${SPLITS:-external internal}"   # e.g. SPLITS=internal to launch only the internal jobs
for sp in $SPLITS; do        # external first: it is the critical path
  base="$(seed_list "$PREDS_DIR/$sp" "$PROPOSED")"; cm="$(cmap_of "$sp")"
  to=""; for a in $(others); do to="$to $(seed_list "$PREDS_DIR/$sp" "$a")"; done
  # 1. main family (Bonferroni x3)
  add "$CMP_DIR/$sp/paired_vs_${PROPOSED}.json" \
    "python export_timepoint_predictions.py --compare_base $base --compare_to $to $COMMON --cluster_map $cm --compare_family main_x3 --compare_out $CMP_DIR/$sp/paired_vs_${PROPOSED}.json > $CMP_DIR/$sp/compare.log 2>&1"
  # 2. per-model metrics (arms + recalibrated)
  args=""; for a in $ARMS $(for k in $RECALIB_KEYS; do for m in $RECALIB_METHODS; do echo "${k}_${m}"; done; done); do
    lst="$(seed_list "$PREDS_DIR/$sp" "$a")"; [ -n "$lst" ] && args="$args $a=$lst"; done
  add "$MET_DIR/$sp/per_model_metrics.json" \
    "python export_timepoint_predictions.py --metrics_pred $args $COMMON --metrics_out $MET_DIR/$sp/per_model_metrics.json --cluster_map $cm > $MET_DIR/$sp/metrics.log 2>&1"
  # 3. H3(c) grud_fc vs grud (no correction)
  add "$CMP_DIR/$sp/paired_grud_fc_vs_grud.json" \
    "python export_timepoint_predictions.py --compare_base $(seed_list "$PREDS_DIR/$sp" grud_fc) --compare_to $(seed_list "$PREDS_DIR/$sp" grud) $COMMON --cluster_map $cm --compare_family H3c_exploratory --multiplicity none --compare_out $CMP_DIR/$sp/paired_grud_fc_vs_grud.json > $CMP_DIR/$sp/compare_h3c.log 2>&1"
  # 4. S2 proposed vs grud (no correction)
  add "$CMP_DIR/$sp/paired_${PROPOSED}_vs_grud.json" \
    "python export_timepoint_predictions.py --compare_base $base --compare_to $(seed_list "$PREDS_DIR/$sp" grud) $COMMON --cluster_map $cm --compare_family S2_secondary --multiplicity none --compare_out $CMP_DIR/$sp/paired_${PROPOSED}_vs_grud.json > $CMP_DIR/$sp/compare_s2.log 2>&1"
  # 5./6. recalibration families (size 1)
  for m in $RECALIB_METHODS; do
    lst="$(seed_list "$PREDS_DIR/$sp" "grud_${m}")"; [ -n "$lst" ] || { echo "[WARN] $sp: no grud_${m} preds — run './run_pipeline.sh recalib' first" >&2; continue; }
    add "$CMP_DIR/$sp/paired_${PROPOSED}_vs_grud_${m}.json" \
      "python export_timepoint_predictions.py --compare_base $base --compare_to $lst $COMMON --cluster_map $cm --compare_family H4_recalib_${m} --compare_out $CMP_DIR/$sp/paired_${PROPOSED}_vs_grud_${m}.json > $CMP_DIR/$sp/compare_h4_${m}.log 2>&1"
    both="$(seed_list "$PREDS_DIR/$sp" "${PROPOSED}_${m}")"; [ -n "$both" ] || continue
    add "$CMP_DIR/$sp/paired_${PROPOSED}_${m}_vs_grud_${m}.json" \
      "python export_timepoint_predictions.py --compare_base $both --compare_to $lst $COMMON --cluster_map $cm --compare_family H4_both_recalib_${m} --compare_out $CMP_DIR/$sp/paired_${PROPOSED}_${m}_vs_grud_${m}.json > $CMP_DIR/$sp/compare_h4_both_${m}.log 2>&1"
  done
done

echo "${#CMDS[@]} jobs, $P at a time x $JOBS cores (nproc=$(nproc))"
if [ "${DRY:-0}" = "1" ]; then printf '%s\n\n' "${CMDS[@]}"; exit 0; fi
printf '%s\n' "${CMDS[@]}" | xargs -P "$P" -I{} bash -c 'echo "[$(date +%F\ %T)] START: ${1:0:90}..."; bash -c "$1"; echo "[$(date +%F\ %T)] END ($?): ${1:0:90}..."' _ {} \
  2>&1 | tee -a logs_v22/cpu_parallel.log
echo "[$(date +%F\ %T)] all done — next: ./run_pipeline.sh plots collect && python tools/make_tables.py --root $ROOT"

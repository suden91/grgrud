#!/usr/bin/env bash
# run_cpu_split_external.sh — the two SLOW external jobs of run_cpu_parallel.sh
# (per-model metrics for 6 models; main_x3 paired family) split into independent pieces:
#   * one per-model metrics job per model      -> metrics/external/per_model_metrics__part_<key>.json
#   * one paired job per remaining comparator  -> compare/external/paired_<PROPOSED>_vs_<m>__single.json
#     (the <PROPOSED> vs grud pair is NOT rerun: the S2 job already produces the identical row,
#      because every pair draws its bootstrap resamples from SeedSequence(boot_seed) independently.)
# Afterwards:  python merge_boot_jsons.py --root artifacts_v2 --split external
# builds per_model_metrics.json and paired_vs_<PROPOSED>.json (Bonferroni x3) in the usual places.
#   usage: MJOBS=3 PJOBS=7 ./run_cpu_split_external.sh      # 6*MJOBS + 2*PJOBS <= nproc
#          DRY=1 ./run_cpu_split_external.sh
#          ONLY=pairs PJOBS=6 ./run_cpu_split_external.sh    # or ONLY=metrics MJOBS=5 (default: both)
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # one BLAS thread per worker: no oversubscription, bit-identical slope/intercept
ROOT="${ROOT:-artifacts_v2}"; FOLDS_DIR="${FOLDS_DIR:-$ROOT/folds}"; SP=external
ARMS="${ARMS:-$(python model_registry.py default_arms)}"
PROPOSED="${PROPOSED:-grgrud_markov}"; SEEDS="${SEEDS:-1 2 3 4 5}"
RECALIB_KEYS="${RECALIB_KEYS:-grud grgrud_markov}"; RECALIB_METHODS="${RECALIB_METHODS:-platt}"
N_BOOT="${N_BOOT:-5000}"; BOOT_SEED="${BOOT_SEED:-42}"; MJOBS="${MJOBS:-3}"; PJOBS="${PJOBS:-7}"; ONLY="${ONLY:-both}"
PREDS_DIR="$ROOT/preds"; MET_DIR="$ROOT/metrics"; CMP_DIR="$ROOT/compare"
seed_list() { local d="$1" k="$2" s f out=""; for s in $SEEDS; do f="$d/preds_${k}_s${s}.parquet"; [ -f "$f" ] && out="${out:+$out,}$f"; done; echo "$out"; }
cm="$FOLDS_DIR/groups/cluster_$SP.parquet"; base="$(seed_list "$PREDS_DIR/$SP" "$PROPOSED")"
mkdir -p "$MET_DIR/$SP" "$CMP_DIR/$SP" logs_v22
CMDS=()
add() { local out="$1"; shift; if [ -f "$out" ]; then echo "[skip] $out exists"; else CMDS+=("$*"); fi; }
# paired singles first (longest)
[ "$ONLY" = metrics ] || for a in $ARMS; do
  [ "$a" = "$PROPOSED" ] || [ "$a" = "grud" ] && continue
  add "$CMP_DIR/$SP/paired_${PROPOSED}_vs_${a}__single.json" \
    "python export_timepoint_predictions.py --compare_base $base --compare_to $(seed_list "$PREDS_DIR/$SP" "$a") --n_boot $N_BOOT --boot_seed $BOOT_SEED --n_jobs $PJOBS --cluster_map $cm --compare_family main_x3_single --multiplicity none --compare_out $CMP_DIR/$SP/paired_${PROPOSED}_vs_${a}__single.json > $CMP_DIR/$SP/compare_single_${a}.log 2>&1"
done
[ "$ONLY" = pairs ] || for a in $ARMS $(for k in $RECALIB_KEYS; do for m in $RECALIB_METHODS; do echo "${k}_${m}"; done; done); do
  lst="$(seed_list "$PREDS_DIR/$SP" "$a")"; [ -n "$lst" ] || continue
  add "$MET_DIR/$SP/per_model_metrics__part_${a}.json" \
    "python export_timepoint_predictions.py --metrics_pred $a=$lst --n_boot $N_BOOT --boot_seed $BOOT_SEED --n_jobs $MJOBS --metrics_out $MET_DIR/$SP/per_model_metrics__part_${a}.json --cluster_map $cm > $MET_DIR/$SP/metrics_part_${a}.log 2>&1"
done
echo "${#CMDS[@]} jobs, all at once: pairs x $PJOBS cores, metrics x $MJOBS cores (nproc=$(nproc))"
if [ "${DRY:-0}" = "1" ]; then printf '%s\n\n' "${CMDS[@]}"; exit 0; fi
printf '%s\n' "${CMDS[@]}" | xargs -P "${#CMDS[@]}" -I{} bash -c 'echo "[$(date +%F\ %T)] START: ${1:0:110}..."; bash -c "$1"; echo "[$(date +%F\ %T)] END ($?): ${1:0:110}..."' _ {} \
  2>&1 | tee -a logs_v22/cpu_split_external_${ONLY}.log
echo "[$(date +%F\ %T)] all done — next: python merge_boot_jsons.py --root $ROOT --split $SP"

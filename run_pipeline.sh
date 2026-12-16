#!/usr/bin/env bash
# =====================================================================
#  GR-GRU-D — staged pipeline runner  (see README.md)
#
#  Arms (model_registry.py):
#    grud           GRU-D baseline
#    grud_fc        GRU-D + deterministic next-step forecast head (GRU-D-FC)
#    grgrud_markov  GR-GRU-D, Markov transition (PROPOSED)
#    cwlstm         CW-LSTM baseline
#  Bonferroni family per metric = $PROPOSED (default grgrud_markov) vs the
#  other three (x3), as reported in the paper (Sec. 4.2).
#  Post-hoc recalibrated GRU-D (grud_platt) = separate family of 1.
#
#  Splits (prepare_external_fold.py, all patient-grouped AND stratified on
#  y_stay x LOS-median):  MIMIC-IV internal test (carved first, never used for
#  selection) | MIMIC-IV dev -> HPO train/val | final train/early-stop resplit.
#  eICU-CRD = external test.
#
#  Everything goes under $ROOT (default artifacts_v2/).
# =====================================================================
set -euo pipefail

MIMIC_DIR="${MIMIC_DIR:-mimiciv/3.1}"
EICU_DIR="${EICU_DIR:-eicu-crd/2.0}"
GPU="${GPU:-0}"
HPO_PRUNE="${HPO_PRUNE:-1}"
ROOT="${ROOT:-artifacts_v2}"
FOLDS_DIR="${FOLDS_DIR:-$ROOT/folds}"
ARMS="${ARMS:-$(python model_registry.py default_arms)}"
PROPOSED="${PROPOSED:-grgrud_markov}"
N_TRIALS="${N_TRIALS:-40}"                        # paper Sec. 4.2
SEEDS="${SEEDS:-1 2 3 4 5}"
SPLIT_SEED="${SPLIT_SEED:-123}"                    # HPO split; internal test uses +1000
INTERNAL_TEST_FRAC="${INTERNAL_TEST_FRAC:-0.15}"   # realised ~1/7 (StratifiedGroupKFold)
STRATA_TOL="${STRATA_TOL:-0.02}"                   # max |stratum-share diff| between split sides
RECALIB_KEYS="${RECALIB_KEYS:-grud grgrud_markov}"   # GRU-D and the proposed model
RECALIB_METHODS="${RECALIB_METHODS:-platt}"       # paper: Platt only (ts = unreported extra)
N_BOOT="${N_BOOT:-5000}"                           # metrics / paired compare (paper: B=5,000)
SHIFT_N_BOOT="${SHIFT_N_BOOT:-2000}"               # DiD (two independent bootstraps)
FIG_N_BOOT="${FIG_N_BOOT:-2000}"
BOOT_SEED="${BOOT_SEED:-42}"
JOBS="${JOBS:-10}"
MIMIC_PARQUET="${MIMIC_PARQUET:-model_data_mimic4.parquet}"
EICU_PARQUET="${EICU_PARQUET:-model_data_eicu.parquet}"
DEVICE="${DEVICE:-cuda:0}"        # cpu for the CPU end-to-end test (tests/e2e_cpu.sh)
EXTRA_TRAIN="${EXTRA_TRAIN:-}"    # e.g. "--epochs 3" for the CPU end-to-end test only
HOSPITAL_CSV="${HOSPITAL_CSV:-}"
ITEMID_MAP="${ITEMID_MAP:-itemid_map_mimic4.json}"   # v2.1 F2/F3: CONFIRMED MIMIC itemid map
EICU_PATIENT_TABLE="${EICU_PATIENT_TABLE:-}"         # v2.1 F6: default $EICU_DIR/patient.csv.gz (or .csv)
HOSP_MIN_STAYS="${HOSP_MIN_STAYS:-300}"              # v2.1 F7: per-hospital inclusion
HOSP_MIN_DEATH_STAYS="${HOSP_MIN_DEATH_STAYS:-10}"
ALLOW_PARTIAL="${ALLOW_PARTIAL:-0}"  # 1 = let metrics/compare/shift run on an incomplete arm/seed set

PREDS_DIR="$ROOT/preds"; MET_DIR="$ROOT/metrics"; CMP_DIR="$ROOT/compare"; FIGS_DIR="$ROOT/figs"
SPLITS="internal external"
mkdir -p "$ROOT"

PRUNE_ARGS=""
if [ "$HPO_PRUNE" = "1" ]; then
  PRUNE_ARGS="--hpo_prune --hpo_prune_startup_trials 10 --hpo_prune_warmup_epochs 5 --hpo_prune_interval_epochs 1"
fi
HPO_SELECT="${HPO_SELECT:-auprc}"
COMMON_TRAIN="--patience 5 --batch_size 128 --hpo_select $HPO_SELECT $PRUNE_ARGS $EXTRA_TRAIN"

log()        { echo -e "\n===== [$(date '+%F %T')] $* =====" | tee -a "$ROOT/pipeline.log"; }
script_of()  { python model_registry.py script "$1"; }
out_of()     { echo "$ROOT/cv_$1"; }
db_of()      { echo "$ROOT/hpo_$1.db"; }
storage_of() { echo "sqlite:///$(db_of "$1")?timeout=60"; }
seed_list()  {  # $1 dir $2 key -> comma list of EXISTING per-seed parquets
  local d="$1" k="$2" s f out=""
  for s in $SEEDS; do f="$d/preds_${k}_s${s}.parquet"; [ -f "$f" ] && out="${out:+$out,}$f"; done
  echo "$out"
}
others() { local a; for a in $ARMS; do [ "$a" != "$PROPOSED" ] && echo -n "$a "; done; }
# v2.1 F6: patient-level bootstrap clusters per test split (written by stage_folds)
cmap_of() { echo "$FOLDS_DIR/groups/cluster_$1.parquet"; }
# The confirmatory family (Bonferroni x3) is fixed by model_registry.DEFAULT_ARMS
# and every seed in $SEEDS. A missing arm or seed would silently shrink it, so
# the comparison stages refuse to run unless ALLOW_PARTIAL=1.
require_full_family() {  # $1 split
  local sp="$1" a s missing=""
  for a in $(python model_registry.py default_arms); do for s in $SEEDS; do
    [ -f "$PREDS_DIR/$sp/preds_${a}_s${s}.parquet" ] || missing="$missing ${a}_s${s}"
  done; done
  for a in $ARMS; do case " $(python model_registry.py default_arms) " in *" $a "*) ;; *) missing="$missing (ARMS has non-default arm $a)";; esac; done
  [ "$(echo $ARMS | wc -w)" -eq "$(python model_registry.py default_arms | wc -w)" ] || missing="$missing (ARMS=\"$ARMS\" != default arms)"
  [ -z "$missing" ] && return 0
  if [ "$ALLOW_PARTIAL" = "1" ]; then echo "  [WARN] $sp: incomplete family:$missing (ALLOW_PARTIAL=1)"; return 0; fi
  echo "  [ERROR] $sp: incomplete confirmatory family:$missing — set ALLOW_PARTIAL=1 to override" >&2
  exit 1
}

# ---------------------------------------------------------------- stages
stage_data() {
  log "data — build modelling parquets"
  if [ ! -f "$MIMIC_PARQUET" ]; then
    if [ ! -f "$ITEMID_MAP" ]; then
      echo "  [ERROR] confirmed itemid map '$ITEMID_MAP' not found. First run" >&2
      echo "          python make_data_mimic4.py --mimic_iv_dir $MIMIC_DIR --dump_itemid_map itemid_map_mimic4.candidate.json [--dump_counts]" >&2
      echo "          review the table, save the confirmed file as $ITEMID_MAP (git commit), then re-run." >&2
      exit 1
    fi
    python make_data_mimic4.py --mimic_iv_dir "$MIMIC_DIR" --itemid_map "$ITEMID_MAP" \
      --out_path "$MIMIC_PARQUET" 2>&1 | tee "$ROOT/build_mimic4.log"
  fi
  [ -f "$EICU_PARQUET" ] || python make_data_eicu.py --eicu_dir "$EICU_DIR" \
      --out_path "$EICU_PARQUET" 2>&1 | tee "$ROOT/build_eicu.log"
}
stage_folds() {
  log "folds — patient-level, stratified: internal test + HPO split + eICU external"
  if [ -f "$FOLDS_DIR/meta.json" ]; then echo "  $FOLDS_DIR exists -> skip"; return 0; fi
  local pt="$EICU_PATIENT_TABLE"
  if [ -z "$pt" ]; then
    for pt in "$EICU_DIR/patient.csv.gz" "$EICU_DIR/patient.csv" ""; do [ -f "$pt" ] && break; done
  fi
  if [ -z "$pt" ] || [ ! -f "$pt" ]; then
    echo "  [ERROR] eICU patient table not found ($EICU_DIR/patient.csv[.gz]); set EICU_DIR or" \
         "EICU_PATIENT_TABLE — needed for the patient-level (uniquepid) bootstrap clusters" >&2
    exit 1
  fi
  python prepare_external_fold.py --mimic_path "$MIMIC_PARQUET" \
    --eicu_path "$EICU_PARQUET" --out_dir "$FOLDS_DIR" --seed "$SPLIT_SEED" \
    --internal_test_mode random --internal_test_frac "$INTERNAL_TEST_FRAC" --strata_tol "$STRATA_TOL" \
    --eicu_patient_table "$pt" 2>&1 | tee "$ROOT/build_folds.log"
}
stage_smoke() {
  log "smoke — CPU invariants (no data)"
  local a
  for a in $(python -c "import model_registry as r; print(' '.join(r.ARMS))"); do
    CUDA_VISIBLE_DEVICES="" python "$(script_of "$a")" --smoke
  done
  CUDA_VISIBLE_DEVICES="" python tests/test_v2_invariants.py
}
stage_hpo() {
  local a out
  for a in $ARMS; do
    out="$(out_of "$a")"; mkdir -p "$out"
    log "hpo $a ($N_TRIALS trials)"
    if [ -f "$out/optuna_best_params.json" ]; then echo "  [skip] $out/optuna_best_params.json exists"; continue; fi
    CUDA_VISIBLE_DEVICES=$GPU python "$(script_of "$a")" --folds_dir "$FOLDS_DIR" --out_dir "$out" \
      --n_trials "$N_TRIALS" --optuna_seed 43 --study_storage "$(storage_of "$a")" --study_name "$a" \
      $COMMON_TRAIN --hpo_only --device $DEVICE 2>&1 | tee "$out/hpo.log"
  done
}
stage_seeds() {
  local a s out
  for a in $ARMS; do
    out="$(out_of "$a")"
    for s in $SEEDS; do
      if [ -f "$out/summary_seed_${s}.json" ]; then echo "  [skip] $a seed=$s"; continue; fi
      log "final training $a seed=$s (frozen best params)"
      CUDA_VISIBLE_DEVICES=$GPU python "$(script_of "$a")" --folds_dir "$FOLDS_DIR" --out_dir "$out" \
        --study_storage "$(storage_of "$a")" --study_name "$a" \
        $COMMON_TRAIN --eval_best --seed "$s" --final_seed_subdir --device $DEVICE \
        2>&1 | tee "$out/eval_seed_${s}.log"
    done
  done
}
# v2.1 F4: final_best.pt is (re)written whenever validation improves, i.e. also
# WHILE a final training is still running. A checkpoint is ready only once the
# run has written summary_seed_<s>.json and the checkpoint is not newer than it.
ckpt_ready() {  # $1 arm $2 seed
  local ck summ
  ck="$(out_of "$1")/final_model/seed_${2}/final_best.pt"
  summ="$(out_of "$1")/summary_seed_${2}.json"
  [ -f "$ck" ] && [ -f "$summ" ] && [ ! "$ck" -nt "$summ" ]
}
stage_export() {
  local a s sp ck dst
  for sp in $SPLITS; do mkdir -p "$PREDS_DIR/$sp"; done
  for a in $ARMS; do for s in $SEEDS; do
    ck="$(out_of "$a")/final_model/seed_${s}/final_best.pt"
    [ -f "$ck" ] || { echo "  [export skip] $a seed=$s — no checkpoint"; continue; }
    ckpt_ready "$a" "$s" || { echo "  [export skip] $a seed=$s — training not finished (no/older summary)"; continue; }
    for sp in $SPLITS; do
      dst="$PREDS_DIR/$sp/preds_${a}_s${s}.parquet"
      [ -f "$dst" ] && [ ! "$ck" -nt "$dst" ] && continue   # re-export if the checkpoint is newer
      log "export $a seed=$s split=$sp"
      CUDA_VISIBLE_DEVICES=$GPU python export_timepoint_predictions.py --model "$a" --split "$sp" \
        --folds_dir "$FOLDS_DIR" --ckpt "$ck" --out "$dst" --device $DEVICE \
        2>&1 | tee "$PREDS_DIR/$sp/export_${a}_s${s}.log"
    done
  done; done
}
stage_metrics() {
  local sp a lst args
  for sp in $SPLITS; do
    args=()
    for a in $ARMS $(for k in $RECALIB_KEYS; do for m in $RECALIB_METHODS; do echo "${k}_${m}"; done; done); do
      lst="$(seed_list "$PREDS_DIR/$sp" "$a")"; [ -n "$lst" ] && args+=("$a=$lst")
    done
    [ "${#args[@]}" -gt 0 ] || { echo "  [metrics skip] $sp — no preds"; continue; }
    mkdir -p "$MET_DIR/$sp"; log "metrics $sp"
    python export_timepoint_predictions.py --metrics_pred "${args[@]}" --n_boot "$N_BOOT" \
      --boot_seed "$BOOT_SEED" --n_jobs "$JOBS" --metrics_out "$MET_DIR/$sp/per_model_metrics.json" \
      --cluster_map "$(cmap_of "$sp")" \
      2>&1 | tee "$MET_DIR/$sp/metrics.log"
  done
}
stage_compare() {
  local sp base a lst to m
  for sp in $SPLITS; do
    require_full_family "$sp"
    base="$(seed_list "$PREDS_DIR/$sp" "$PROPOSED")"
    [ -n "$base" ] || { echo "  [compare skip] $sp — no $PROPOSED preds"; continue; }
    mkdir -p "$CMP_DIR/$sp"
    to=()
    for a in $(others); do lst="$(seed_list "$PREDS_DIR/$sp" "$a")"; [ -n "$lst" ] && to+=("$lst"); done
    log "compare $sp — $PROPOSED vs {$(others)} (Bonferroni x${#to[@]})"
    python export_timepoint_predictions.py --compare_base "$base" --compare_to "${to[@]}" \
      --n_boot "$N_BOOT" --boot_seed "$BOOT_SEED" --n_jobs "$JOBS" --cluster_map "$(cmap_of "$sp")" --compare_family main_x3 \
      --compare_out "$CMP_DIR/$sp/paired_vs_${PROPOSED}.json" 2>&1 | tee "$CMP_DIR/$sp/compare.log"
    # H3(c): grud_fc vs grud — pre-specified, exploratory, family of 1, NO multiplicity
    # correction (paper Sec. 4.2). Both full seed sets are required (require_full_family).
    log "compare $sp — grud_fc vs grud (H3(c) exploratory, no correction)"
    if [ -f "$CMP_DIR/$sp/paired_grud_fc_vs_grud.json" ]; then
      echo "  [compare skip] $sp: H3(c) already done (paired_grud_fc_vs_grud.json)"
    elif [ -z "$(seed_list "$PREDS_DIR/$sp" grud_fc)" ] || [ -z "$(seed_list "$PREDS_DIR/$sp" grud)" ]; then
      echo "  [WARN] $sp: H3(c) skipped — grud_fc or grud predictions missing (ALLOW_PARTIAL=1)"
    else
    python export_timepoint_predictions.py --compare_base "$(seed_list "$PREDS_DIR/$sp" grud_fc)" \
      --compare_to "$(seed_list "$PREDS_DIR/$sp" grud)" \
      --n_boot "$N_BOOT" --boot_seed "$BOOT_SEED" --n_jobs "$JOBS" --cluster_map "$(cmap_of "$sp")" \
      --compare_family H3c_exploratory --multiplicity none \
      --compare_out "$CMP_DIR/$sp/paired_grud_fc_vs_grud.json" 2>&1 | tee "$CMP_DIR/$sp/compare_h3c.log"
    fi
    # S2: grgrud_markov vs grud — pre-specified secondary comparison, family of 1, NO multiplicity
    # correction (paper Sec. 4.2).
    log "compare $sp — grgrud_markov vs grud (S2 secondary, no correction)"
    if [ -f "$CMP_DIR/$sp/paired_grgrud_markov_vs_grud.json" ]; then
      echo "  [compare skip] $sp: S2 already done (paired_grgrud_markov_vs_grud.json)"
    elif [ -z "$(seed_list "$PREDS_DIR/$sp" grgrud_markov)" ] || [ -z "$(seed_list "$PREDS_DIR/$sp" grud)" ]; then
      echo "  [WARN] $sp: S2 skipped — grgrud_markov or grud predictions missing (ALLOW_PARTIAL=1)"
    else
    python export_timepoint_predictions.py --compare_base "$(seed_list "$PREDS_DIR/$sp" grgrud_markov)" \
      --compare_to "$(seed_list "$PREDS_DIR/$sp" grud)" \
      --n_boot "$N_BOOT" --boot_seed "$BOOT_SEED" --n_jobs "$JOBS" --cluster_map "$(cmap_of "$sp")" \
      --compare_family S2_secondary --multiplicity none \
      --compare_out "$CMP_DIR/$sp/paired_grgrud_markov_vs_grud.json" 2>&1 | tee "$CMP_DIR/$sp/compare_s2.log"
    fi
    for m in $RECALIB_METHODS; do   # separate families of size 1 (skipped when already done)
      lst="$(seed_list "$PREDS_DIR/$sp" "grud_${m}")"; [ -n "$lst" ] || continue
      if [ -f "$CMP_DIR/$sp/paired_${PROPOSED}_vs_grud_${m}.json" ]; then
        echo "  [compare skip] $sp: $PROPOSED vs grud_${m} already done"
      else
      log "compare $sp — $PROPOSED vs grud_${m} (family 1)"
      python export_timepoint_predictions.py --compare_base "$base" --compare_to "$lst" \
        --n_boot "$N_BOOT" --boot_seed "$BOOT_SEED" --n_jobs "$JOBS" --cluster_map "$(cmap_of "$sp")" --compare_family "H4_recalib_${m}" \
        --compare_out "$CMP_DIR/$sp/paired_${PROPOSED}_vs_grud_${m}.json"
      fi
      if [ -f "$CMP_DIR/$sp/paired_${PROPOSED}_${m}_vs_grud_${m}.json" ]; then
        echo "  [compare skip] $sp: ${PROPOSED}_${m} vs grud_${m} already done"
      elif [ -n "$(seed_list "$PREDS_DIR/$sp" "${PROPOSED}_${m}")" ]; then
        python export_timepoint_predictions.py --compare_base "$(seed_list "$PREDS_DIR/$sp" "${PROPOSED}_${m}")" \
          --compare_to "$lst" --n_boot "$N_BOOT" --boot_seed "$BOOT_SEED" --n_jobs "$JOBS" --cluster_map "$(cmap_of "$sp")" \
          --compare_family "H4_both_recalib_${m}" \
          --compare_out "$CMP_DIR/$sp/paired_${PROPOSED}_${m}_vs_grud_${m}.json"
      fi
    done
  done
}
stage_recalib() {
  local k s ck
  mkdir -p "$PREDS_DIR/holdout" "$MET_DIR"
  for k in $RECALIB_KEYS; do for s in $SEEDS; do
    ck="$(out_of "$k")/final_model/seed_${s}/final_best.pt"
    [ -f "$ck" ] || continue
    ckpt_ready "$k" "$s" || { echo "  [export skip] $k seed=$s — training not finished (no/older summary)"; continue; }
    [ -f "$PREDS_DIR/holdout/preds_${k}_s${s}.parquet" ] && \
      [ ! "$ck" -nt "$PREDS_DIR/holdout/preds_${k}_s${s}.parquet" ] && continue
    log "holdout export $k seed=$s"
    exp=$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['final_training']['early_stop_val_stays'])" \
          "$(out_of "$k")/summary_seed_${s}.json")
    CUDA_VISIBLE_DEVICES=$GPU python export_holdout_predictions.py --model "$k" --folds_dir "$FOLDS_DIR" \
      --ckpt "$ck" --out "$PREDS_DIR/holdout/preds_${k}_s${s}.parquet" --expect_stays "$exp" --device $DEVICE
  done; done
  log "recalibration fit (holdout) / apply (internal + external)"
  python recalib_apply.py --holdout_dir "$PREDS_DIR/holdout" \
    --test_dirs internal="$PREDS_DIR/internal" external="$PREDS_DIR/external" \
    --keys $RECALIB_KEYS --seeds $SEEDS --methods $RECALIB_METHODS --out "$MET_DIR/recalib_params.json" \
    --overwrite   # params are refit on every run; keep the applied parquets in sync with them
}
stage_shift() {
  mkdir -p "$CMP_DIR"
  require_full_family internal; require_full_family external
  log "shift interaction (DiD = Δexternal − Δinternal): $PROPOSED vs {$(others)}"
  python shift_interaction.py --preds_root "$PREDS_DIR" --base "$PROPOSED" --others $(others) \
    --seeds $SEEDS --n_boot "$SHIFT_N_BOOT" --boot_seed "$BOOT_SEED" --n_jobs "$JOBS" \
    --cluster_map_internal "$(cmap_of internal)" --cluster_map_external "$(cmap_of external)" \
    --out "$CMP_DIR/shift_interaction.json" 2>&1 | tee "$CMP_DIR/shift_interaction.log"
  local m
  for m in $RECALIB_METHODS; do
    [ -n "$(seed_list "$PREDS_DIR/external" "grud_${m}")" ] || continue
    python shift_interaction.py --preds_root "$PREDS_DIR" --base "$PROPOSED" --others "grud_${m}" \
      --seeds $SEEDS --n_boot "$SHIFT_N_BOOT" --boot_seed "$BOOT_SEED" --n_jobs "$JOBS" \
    --cluster_map_internal "$(cmap_of internal)" --cluster_map_external "$(cmap_of external)" \
      --out "$CMP_DIR/shift_interaction_vs_grud_${m}.json"
  done
}
stage_hospital() {
  local args=() a lst
  for a in $ARMS grud_platt; do lst="$(seed_list "$PREDS_DIR/external" "$a")"; [ -n "$lst" ] && args+=(--pred "$a=$lst"); done
  mkdir -p "$FIGS_DIR/external"; log "per-hospital stratification (external)"
  python hospital_strata_eval.py "${args[@]}" --eicu_parquet "$EICU_PARQUET" \
    ${HOSPITAL_CSV:+--hospital_csv "$HOSPITAL_CSV"} --base grud --proposed "$PROPOSED" \
    --min_stays "$HOSP_MIN_STAYS" --min_death_stays "$HOSP_MIN_DEATH_STAYS" \
    --out_prefix "$FIGS_DIR/external/hospital_strata"
}
stage_plots() {
  local sp a lst args
  for sp in $SPLITS; do
    args=()
    for a in $ARMS grud_platt; do lst="$(seed_list "$PREDS_DIR/$sp" "$a")"; [ -n "$lst" ] && args+=(--pred "$a=$lst"); done
    [ "${#args[@]}" -gt 0 ] || continue
    mkdir -p "$FIGS_DIR/$sp"; log "plots $sp"
    python plot_pred_distribution.py "${args[@]}" --out "$FIGS_DIR/$sp/fig_pred_dist.pdf"
    python plot_calibration.py "${args[@]}" --n_bins 20 --n_boot "$FIG_N_BOOT" --out "$FIGS_DIR/$sp/fig_calibration.pdf" \
      --cluster_map "$(cmap_of "$sp")"
    python brier_decomp.py "${args[@]}" --pair "$PROPOSED:grud" --pair "$PROPOSED:grud_fc" \
      --n_boot "$FIG_N_BOOT" --boot_seed "$BOOT_SEED" --n_jobs "$JOBS" --cluster_map "$(cmap_of "$sp")" \
      --out "$MET_DIR/$sp/brier_decomp.json" --fig "$FIGS_DIR/$sp/fig_brier_decomp.pdf" || true
  done
}
stage_collect() { log "collect paper numbers"; python collect_paper_numbers.py --root "$ROOT"; }

ALL_STAGES=(data folds smoke hpo seeds export recalib metrics compare shift hospital plots collect)
usage() {
  cat <<USAGE
Usage: ./run_pipeline.sh <stage> [<stage> ...] | all
  stages: ${ALL_STAGES[*]}
  env   : ARMS="$ARMS"  SEEDS="$SEEDS"  N_TRIALS=$N_TRIALS  GPU=$GPU  ROOT=$ROOT
          RECALIB_KEYS="$RECALIB_KEYS"  N_BOOT=$N_BOOT  SHIFT_N_BOOT=$SHIFT_N_BOOT  JOBS=$JOBS
          ITEMID_MAP=$ITEMID_MAP  EICU_PATIENT_TABLE=${EICU_PATIENT_TABLE:-\$EICU_DIR/patient.csv[.gz]}
  e.g.  ./run_pipeline.sh data folds smoke
        ARMS=grud ./run_pipeline.sh hpo seeds        # one arm at a time
        ./run_pipeline.sh export recalib metrics compare shift hospital plots collect
  Every stage skips work whose outputs already exist (safe to re-run); export
  re-runs when a checkpoint is newer than its predictions, recalib always
  rewrites. compare/shift need the full default-arm x SEEDS family
  (ALLOW_PARTIAL=1 to override). Rebuilding folds needs a fresh ROOT.
USAGE
}
[ $# -eq 0 ] && { usage; exit 1; }
run_one() { local s="${1//-/_}"; if declare -F "stage_$s" >/dev/null; then "stage_$s"; else echo "unknown stage: $1"; usage; exit 1; fi; }
if [ "$1" = "all" ]; then for s in "${ALL_STAGES[@]}"; do run_one "$s"; done; else for s in "$@"; do run_one "$s"; done; fi
log "done"

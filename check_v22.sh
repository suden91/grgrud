#!/usr/bin/env bash
# check_v22.sh — verify every v2.2 decision is present in the code / data / pipeline (run in repo root)
pass=0; fail=0
chk() { # $1 label, $2 file, $3 regex, [$4 expected count, default >=1]
  local n; n=$(grep -c -E -- "$3" "$2" 2>/dev/null); n=${n:-0}; n=${n//[^0-9]/}; [ -z "$n" ] && n=0
  if { [ -z "${4:-}" ] && [ "$n" -ge 1 ]; } || { [ -n "${4:-}" ] && [ "$n" -eq "$4" ]; }; then echo "  OK   $1"; pass=$((pass+1)); else echo "  FAIL $1   ($2: $n match)"; fail=$((fail+1)); fi
}
echo "== make_data_mimic4.py"
chk "age at ICU admission (anchor_age + year diff)"   make_data_mimic4.py 'anchor_age"\] \+ \(icu\["intime"\]\.dt\.year - icu\["anchor_year"\]\)'
chk "age cap 90"                                       make_data_mimic4.py 'max_age_cap: float = 90'
chk "first_careunit != last_careunit exclusion"        make_data_mimic4.py 'first_careunit"\]\.astype\(str\) != icu\["last_careunit"\]'
chk "TSICU regex"                                      make_data_mimic4.py 'T\?SICU'
chk "drop deathtime < intime"                          make_data_mimic4.py 'drop stays with deathtime < intime'
chk "GCS requires all three components"                make_data_mimic4.py 'gcs_vals\.notna\(\)\.all\(axis=1\)'
chk "arterial BP priority wired"                       make_data_mimic4.py 'itemid_priority=ARTERIAL_BP_PRIORITY'
chk "post-hoc columns dropped at build"                make_data_mimic4.py '"discharge_location", "admission_type"'
echo "== make_data_eicu.py"
chk "death = unit OR hospital Expired"                 make_data_eicu.py 'icu_expired"\]\.values \| pat\["hosp_expired"\]\.values'
chk "GCS Total / Score label read"                     make_data_eicu.py 'Score \(Glasgow Coma Scale\)'
chk "GCS: all three else recorded total"               make_data_eicu.py 'gcs_vals\.sum\(axis=1\)\.where\(gcs_full, tot_rec\)'
chk "range filter before grid (hr/rr/spo2)"            make_data_eicu.py '_grid_last\(_apply_range\(vp_merged\[name\]'
chk "stable sort in _grid_last"                        make_data_eicu.py 'sort_values\(\["offset", "value"\], kind="stable"\)'
chk "age column"                                       make_data_eicu.py 'pat\["age"\] = pd\.to_numeric\(pat\["age"\]'
echo "== prepare_external_fold.py / model_base.py / cwlstm.py"
chk "post-hoc deny-list"                               prepare_external_fold.py 'POSTHOC = \{'
chk "static_num_cols = age"                            model_base.py 'static_num_cols: Tuple\[str, \.\.\.\] = \("age",\)'
chk "recon targets include u__ (17 channels, recon_exclude_u=False)" model_base.py 'recon_exclude_u: bool = False'
chk "hpo_select default auprc"                         model_base.py 'hpo_select: str = "auprc"'
chk "hpo_select CLI"                                   model_base.py 'add_argument\("--hpo_select"'
chk "sel_direction maximize for auprc"                 model_base.py 'sel_direction = "minimize" if sel_metric == "bce" else "maximize"'
chk "pruning disabled for maximize"                    model_base.py 'epoch-level pruning DISABLED'
chk "lr range 3e-4"                                    model_base.py '"lr":\s+dict\(low=3e-4, high=3e-3'
chk "fuse_hidden 128-1024"                             model_base.py '"fuse_hidden": dict\(low=128, high=1024'
chk "cwlstm forward fill"                              cwlstm.py 'o = compute_last_observed\(o, om\)'
chk "cwlstm imports compute_last_observed"             cwlstm.py '^    compute_last_observed,'
chk "grgrud dec_hidden 8-64"                           grgrud_core.py 'suggest_int\("dec_hidden", 8, 64, step=8\)'
chk "grud_fc dec_hidden 8-64"                          grud_fc.py 'suggest_int\("dec_hidden", 8, 64, step=8\)'
echo "== run_pipeline.sh / registry"
chk "patience 5"                                       run_pipeline.sh '^COMMON_TRAIN="--patience 5 '
chk "HPO_SELECT default auprc"                         run_pipeline.sh '^HPO_SELECT="\$\{HPO_SELECT:-auprc\}"'
chk "--hpo_select passed"                              run_pipeline.sh 'COMMON_TRAIN=.*--hpo_select \$HPO_SELECT'
chk "compare family x3"                                run_pipeline.sh 'compare_family main_x3'
[ "$(python model_registry.py default_arms 2>/dev/null)" = "grud grud_fc grgrud_markov cwlstm" ] && { echo "  OK   default arms = 4 reported"; pass=$((pass+1)); } || { echo "  FAIL default arms"; fail=$((fail+1)); }
echo "== data built with the new code?"
chk "mimic build: first!=last line"                    artifacts_v2/build_mimic4.log 'first_careunit != last_careunit'
chk "mimic build: deathtime<intime line"               artifacts_v2/build_mimic4.log 'deathtime < intime'
chk "mimic build: GCS partial line"                    artifacts_v2/build_mimic4.log 'GCS partial-component grids'
chk "eicu build: unit-Expired line"                    artifacts_v2/build_eicu.log 'unit-Expired without hospital-Expired'
chk "eicu build: GCS recorded total line"              artifacts_v2/build_eicu.log 'grids from the recorded total'
python - <<'PY' 2>/dev/null && { pass=$((pass+1)); } || { fail=$((fail+1)); }
import json,sys
c=json.load(open('artifacts_v2/folds/meta.json'))['cols']['feature_numeric']
bad=[x for x in c if x in ('anchor_age','los','dischtime','discharge_location','hosp_los_days')]
ok = c[0]=='age' and not bad and len(c)==50
print(("  OK   " if ok else "  FAIL ")+f"folds feature list: first={c[0]} n={len(c)} leaks={bad}")
sys.exit(0 if ok else 1)
PY
echo "== git"; git log --oneline | head -6
echo; echo "passed $pass, failed $fail"

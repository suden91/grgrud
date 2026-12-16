> **Internal record** (kept for provenance). Paths and branch names refer to the author's development server and are not part of this repository.

# Re-run from preprocessing (server)

```bash
cd ~/grgrud_v2
git checkout -b v2.2 release/paper            # keep release/paper (paper numbers, e5883c7) untouched
git apply --index ../v22_fixes.patch          # or copy the files from grgrud_code_v22_fixed.tar.gz
git commit -m "v2.2: cohort/feature fixes (age, transfers, death<intime, GCS, BP, eICU death, CW-LSTM ffill)"

# fresh outputs — never reuse the old parquets or artifacts_v2 (every stage skips existing files)
export ROOT=artifacts_v2_2
export MIMIC_PARQUET=model_data_mimic4_v22.parquet
export EICU_PARQUET=model_data_eicu_v22.parquet
export MIMIC_DIR=...  EICU_DIR=...            # as before

CUDA_VISIBLE_DEVICES="" python tests/test_v2_invariants.py   # CPU invariants still pass
./run_pipeline.sh data folds smoke
#   -> check build_mimic4.log / build_eicu.log: new cohort counts, "GCS partial ... set to missing",
#      "GCS: N grids from the recorded total", alpha_o in the first eval log

# A) full protocol (HPO again, ~1 day GPU)
./run_pipeline.sh hpo seeds export recalib
# B) frozen hyperparameters from v2.1 (~5-6 h GPU): copy each arm's optuna_best_params.json
#    for a in grud grud_fc grgrud_markov cwlstm; do mkdir -p $ROOT/cv_$a; cp artifacts_v2/cv_$a/optuna_best_params.json $ROOT/cv_$a/; done
#    then run the seeds stage with --params_json (see model_base.py --params_json) or let stage_hpo
#    skip because the file exists, and run:  ./run_pipeline.sh seeds export recalib

# CPU part (the long one; run the compare jobs in parallel if cores allow, e.g. JOBS=20)
./run_pipeline.sh metrics compare plots collect
python tools/make_tables.py --root $ROOT     # tables for the paper
```
Historical note: this was the working runbook for the v2.2 re-run. The v2.2 outputs of this re-run are the thesis numbers and are the archive called `artifacts_v2/` in the README; the v2.1 outputs are superseded and not released.

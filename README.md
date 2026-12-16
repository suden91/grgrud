# GR-GRU-D — generative regularization for time-resolved ICU mortality prediction

Reference implementation for the master's thesis (Chungnam National University, Graduate School, February 2027)

> 생성 손실을 결합한 순환신경망 기반 중환자실 시점별 사망 위험 예측
> (*Time-resolved ICU mortality risk prediction based on a recurrent network with a generative auxiliary loss*)

**Author:** Kyeong muk Lim (임경묵), Department of Statistics and Data Science, Chungnam National University
· **Supervisor:** Prof. Sang in Lee

**In short.**
*Problem* — at every hour of an ICU stay, predict the probability of in-hospital death within the next 24 h.
*Method* — add the negative ELBO of a sequential latent-variable generative model to the classification loss of a GRU-D encoder (generative regularization).
*Validation* — developed on MIMIC-IV, evaluated on a patient-disjoint internal test set and externally on eICU-CRD (a different hospital system).
*Result* — AUPRC improved over GRU-D on both test sets (internal 0.378 → 0.418, external 0.312 → 0.342), with better Brier score and ECE;
the calibration gain was smaller than that of post-hoc Platt recalibration.

**GR-GRU-D** = a GRU-D encoder trained jointly with a sequential latent-variable
generative model (Markov transition p(z_t | z_{t-1}), emission from z_t only) whose
negative ELBO is added to the per-timepoint classification loss as an auxiliary loss.
Development on **MIMIC-IV v3.1**; evaluation on a patient-disjoint **MIMIC-IV internal
test set** and on **eICU-CRD v2.0** (external validation). Task: at every hour of an ICU
stay, probability of in-hospital death within the next 24 h (Harutyunyan et al. 2019
decompensation benchmark).

Version: `v2.2` (code; the version that produced every number in the thesis). This repository contains code only. The result archive referred to below as
`artifacts_v2/` (result json, logs, Optuna studies) and the trained weights are not part of this repository;
the archive is not publicly deposited at present and is available on request.

"The paper" below means the thesis; table, figure and section numbers follow the thesis (e.g. Table 4-4, Fig. 4-3, Sec. IV.5).


## Summary of results (thesis Tables 4-4 and 4-5)

Seed means over five training seeds; time-point level, positive rate about 2%.

| Model | Internal AUPRC | Internal Brier (×10³) | External AUPRC | External Brier (×10³) |
|---|---|---|---|---|
| GRU-D | 0.378 | 16.17 | 0.312 | 17.95 |
| GRU-D-FC (deterministic forecast loss) | 0.396 | 15.66 | 0.325 | 17.31 |
| **GR-GRU-D (proposed)** | **0.418** | **15.28** | **0.342** | **16.94** |
| CW-LSTM | 0.391 | 15.78 | 0.339 | 17.14 |

* GR-GRU-D improved AUPRC, AUROC, Brier score and ECE over GRU-D on both test sets (patient-level cluster bootstrap, Bonferroni-adjusted).
* On the external test set the AUPRC difference from CW-LSTM was not significant, and CW-LSTM and GRU-D-FC had higher AUROC.
* The ECE gain was smaller than that of Platt-recalibrated GRU-D; combining GR-GRU-D with post-hoc recalibration is suggested.

Data: MIMIC-IV v3.1 and eICU-CRD v2.0 are credentialed PhysioNet databases and are not redistributed here (Sec. 5).

---

## 1. What the paper reports and where it comes from

| Paper | Model key / stage | Code | Released output |
|---|---|---|---|
| Table 4-1, Fig. 4-1 (cohort) | `data`, `folds` | `make_data_mimic4.py`, `make_data_eicu.py`, `itemid_map_mimic4.json`, `prepare_external_fold.py`, `table1_cohort.py` | `build_mimic4.log`, `build_eicu.log`, `build_folds.log`, `folds/meta.json`, `metrics/table1_cohort.json` |
| Table 4-2 (variable distributions) | — | `table_vars.py` | `metrics/table_vars.json`, `metrics/table_vars.tex` |
| Table 4-3 (hyperparameters) | `hpo` | `run_pipeline.sh`, `model_base.py` | `hpo_<arm>.db`, `cv_<arm>/optuna_best_params.json`, `cv_<arm>/hpo.log` |
| trained models | `seeds` | `grud.py`, `grud_fc.py`, `grgrud_markov.py`, `cwlstm.py` | `cv_<arm>/summary_seed_<s>.json`, `eval_seed_<s>.log` (weights: see Sec. 7) |
| Tables 4-4, 4-5 (per-model metrics, seed SD) | `metrics` | `export_timepoint_predictions.py --metrics_pred`, `fast_boot.py` | `metrics/{internal,external}/per_model_metrics.json` |
| Table 4-6 (paired differences) | `compare` | `export_timepoint_predictions.py --compare_base/--compare_to`, `fast_boot.py`, `cluster_map.py` | `compare/{internal,external}/paired_vs_grgrud_markov.json`, `paired_grud_fc_vs_grud.json`, `paired_grgrud_markov_vs_grud.json` |
| Table 4-7, Sec. IV.5 (Platt) | `recalib`, `compare` | `recalib_apply.py` | `metrics/recalib_params.json`, `metrics/*/per_model_metrics_platt.json` (derived), `compare/*/paired_grgrud_markov{,_platt}_vs_grud_platt.json` |
| Fig. 4-3, supporting numbers (precision at recall 0.1; not quoted in the thesis text) | — | `pr_at_recall.py` | `pr_at_recall.json` |
| Sec. IV.5 (mean predicted probability; described qualitatively in the thesis) | — | `tools/mean_pred.py` | `metrics/mean_pred.json` |
| Fig. 4-3 (precision–recall curves) | — | `plot_pr_curve.py`, `plot_common.py` | `figs/fig_pr.pdf`, `figs/fig_pr.json` |
| Tables 4-4 to 4-7 as LaTeX | — | `tools/make_tables_v22.py` | — |

Model keys (`model_registry.py`): `grud` GRU-D · `grud_fc` GRU-D-FC (deterministic
next-step forecast head) · `grgrud_markov` **GR-GRU-D (proposed)** · `cwlstm` CW-LSTM ·
`grud_platt`, `grgrud_markov_platt` Platt-recalibrated predictions.

> **Naming.** The paper's GR-GRU-D is the key **`grgrud_markov`** (file `grgrud_markov.py`);
> the suffix names its Markov transition prior p(z_t | z_{t-1}) (thesis Sec. III.1). File names,
> json keys and Optuna study names all use this key.

**Not reported in the paper** (kept in the repository for exploratory use): `grgrud_static`,
temperature-scaling recalibration (`*_ts`), `shift_interaction.py` (DiD between test sets),
`hospital_strata_eval.py` (per-hospital analysis), `brier_decomp.py`, `plot_calibration.py`,
`plot_pred_distribution.py`, `ensemble_eval.py`, the simulation scripts (`sim_*`, `run_sim.sh`)
and `collect_paper_numbers.py` (internal summary). Their outputs are not part of the archive.

### Tools in this repository

| File | Purpose |
|---|---|
| `tools/make_tables_v22.py` | regenerates the v2.2 result tables (labels `tab:main_int`, `tab:main_ext`, `tab:paired`, `tab:recalib`) from the archived json; `tools/make_tables.py` is the v2.1-compatible predecessor and is kept for reference |
| `fast_boot.py` | bootstrap kernel used for every v2.2 CI and p value (Sec. 4 below) |
| `apply_fast_boot.py` | the edit that switched `export_timepoint_predictions.py` to `fast_boot` — already applied; kept as the record of the change (re-running it aborts) |
| `tests/verify_fast_boot.py`, `tests/verify_fast_metrics.py` | compare the `fast_boot` kernel with the original kernel on the real predictions; they need the per-timepoint prediction parquets and the patient cluster map, so they can only be run after the predictions have been regenerated under PhysioNet credentials (L2) |
| `tests/diff_boot_json.py` | compares two result json files field by field; runs on the archive alone, e.g. `python tests/diff_boot_json.py artifacts_v2/compare/external/paired_grud_fc_vs_grud__lbfgs.json artifacts_v2/compare/external/paired_grud_fc_vs_grud.json` |
| `run_cpu_parallel.sh`, `run_cpu_split_external.sh`, `merge_boot_jsons.py` | how the CPU stages were actually run (Sec. 3) |
| `table1_cohort.py`, `table_vars.py`, `pr_at_recall.py` | Table 4-1, Table 4-2 and the precision-at-recall numbers |
| `check_v22.sh` | greps the code for every v2.2 decision (all `OK` at the release commit) |

## 2. Reproducibility levels

| Level | Input | Output | Needs |
|---|---|---|---|
| **L1** tables from json | archived `metrics/`, `compare/` json | Tables 4-4 to 4-7 verbatim | Python only (`tools/make_tables_v22.py`) |
| **L2** metrics from weights | raw data → `data folds` → trained weights (Sec. 7) → `export recalib metrics compare` | all json, Fig. 4-3 | PhysioNet credentials, CPU (GPU optional for export), hours |
| **L3** full re-run | raw data | everything incl. HPO and weights | PhysioNet credentials, one GPU, ~2 days |

Per-timepoint predictions (`preds/*.parquet`), split tables (`folds/*.parquet`) and the
modelling parquets are derived from credentialed PhysioNet data and are **not redistributed**;
L2 regenerates them deterministically from the raw data (Sec. 5).

### What can differ from the reported numbers
* **Splits.** `prepare_external_fold.py` is deterministic given the raw data and the pinned
  scikit-learn (the split uses `StratifiedGroupKFold(shuffle=False)` on seed-permuted patient
  labels, so it does not depend on the sklearn 1.7/1.8 shuffle change; check with
  `bash tests/check_split_sklearn_versions.sh`). A different sklearn or a different
  MIMIC-IV / eICU-CRD version changes the split, hence the standardization statistics, the test
  sets and every number.
* **Training (L3 only).** cuDNN non-determinism and different GPUs change the trained weights;
  expect small deviations. L2 with the trained weights is bit-for-bit reproducible.
* **Multiplicity.** The confirmatory family is GR-GRU-D vs. the three reported comparators
  (Bonferroni ×3 per metric; `d_<metric>_p_bonf` in `paired_vs_grgrud_markov.json`, equal to
  `min(1, 3 · p_raw)`, which `tools/make_tables_v22.py` recomputes from `d_<metric>_p`). H3(c)
  (GRU-D-FC vs GRU-D), S2 (GR-GRU-D vs GRU-D alone) and the recalibration comparisons are
  single comparisons (unadjusted).

## 3. Running

```bash
# environment (Python 3.11.15; see Sec. 6)
pip install -r requirements.txt            # or requirements_lock.txt for the exact server state

# L1 — tables from the archived json (no data needed)
python tools/make_tables_v22.py --root artifacts_v2 --print
python tools/make_tables_v22.py --root artifacts_v2 --tex paper/grgrud_main.tex   # diff against the tex

# L2 / L3 — data (credentialed; raw CSVs under $MIMIC_DIR, $EICU_DIR)
MIMIC_DIR=mimiciv/3.1 ./run_pipeline.sh data              # uses the committed itemid_map_mimic4.json
EICU_DIR=eicu-crd/2.0 ./run_pipeline.sh folds smoke       # patient-level, stratified splits + eICU patient table
# L2: place cv_<arm>/final_model/seed_<s>/final_best.pt under artifacts_v2/ (Sec. 7), then
./run_pipeline.sh export recalib
# CPU stages as run for the paper (same outputs as `./run_pipeline.sh metrics compare`, run as
# independent jobs; BLAS threads are pinned to 1 inside the scripts):
SPLITS=internal P=3 JOBS=6 ./run_cpu_parallel.sh          # internal: metrics + 5 paired jobs
ONLY=pairs  PJOBS=5 ./run_cpu_split_external.sh            # external: one job per comparator
ONLY=metrics MJOBS=2 ./run_cpu_split_external.sh           # external: one job per model
python merge_boot_jsons.py --root artifacts_v2 --split external   # -> per_model_metrics.json, paired_vs_grgrud_markov.json
python tools/mean_pred.py --preds_dir artifacts_v2/preds --out artifacts_v2/metrics/mean_pred.json
python pr_at_recall.py --preds_dir artifacts_v2/preds --out artifacts_v2/pr_at_recall.json
python plot_pr_curve.py --internal grud=... --external grud=... --proposed grgrud_markov \
       --out artifacts_v2/figs/fig_pr.pdf                  # see the script header for the full call
python table1_cohort.py --root artifacts_v2 --out artifacts_v2/metrics/table1_cohort.json
python table_vars.py --root artifacts_v2 --out artifacts_v2/metrics/table_vars.json --tex artifacts_v2/metrics/table_vars.tex
# L3: instead of copying weights
./run_pipeline.sh hpo seeds                               # 40 Optuna trials + 5 seeds per arm
```

The script defaults reproduce the paper's settings: `ARMS` = `DEFAULT_ARMS`, `N_TRIALS=40`,
`SEEDS="1 2 3 4 5"`, `SPLIT_SEED=123`, `N_BOOT=5000`, `BOOT_SEED=42`,
`PROPOSED=grgrud_markov`, `RECALIB_KEYS="grud grgrud_markov"`, `RECALIB_METHODS=platt`,
`--patience 5`, `--hpo_select auprc`. For the external test set the main comparison family was run
as one job per comparator (its GRU-D row is the S2 job) and the per-model metrics as one job per
model, and the parts were merged afterwards (`merge_boot_jsons.py`, which also applies the
Bonferroni ×3 adjustment). This does not change any number: every job draws its bootstrap
resamples from `SeedSequence(42)` independently of the other pairs or models in the call.

**Bootstrap kernel.** The CIs and p values of v2.2 are computed by `fast_boot.py`, a weighted
implementation of the same patient-level cluster bootstrap: each resample is the integer
frequency weight of every patient, and all statistics are computed on the original rows with
those weights. It draws the same resamples as the original kernel (`RandomState(seed).randint`)
and, for AUROC, AUPRC, Brier, ECE and CITL, reproduces its numbers to ~1e-15 (the integer
counts are exact). Three external comparisons (H3(c), S2, GR-GRU-D vs GRU-D+Platt) were run to
completion with the original kernel as well; their json files are archived with the suffix
`__lbfgs` and `tests/diff_boot_json.py` shows the agreement. The only quantities that differ are
the calibration slope and intercept, which `fast_boot` fits by Newton's method (exact MLE)
whereas the original kernel used scikit-learn's lbfgs at its default tolerance (differences
~1e-4 to 1e-3); they are not reported in the paper.

`./run_pipeline.sh` without arguments prints every stage and knob. Stages `shift`, `hospital`,
`plots` and `collect` produce unreported outputs and can be skipped. CPU-only checks without
data: `python tests/test_v2_invariants.py`, `bash tests/e2e_cpu.sh /tmp/grgrud_e2e`.

## 4. Protocol (fixed, not searched)

Loss `α_y·BCE + α_o·rec + β·KL` with `α_o = 1/Σ_j p_j` over the 17 reconstructed channels
(training-set observation rates; Σ_j p_j = 7.431, α_o = 0.1346 for the paper's data),
`α_y = ½ln(2πe)/ln2 ≈ 2.05`, `β = 1`, no warm-up, per-timepoint BCE on valid timepoints only
(`t ≥ 4 h`), statics (age, sex) in the classifier only, emission from `z_t` only. `grud_fc` uses
the same `α_o`/`α_y` for its forecast NLL. HPO: 40 TPE trials per arm on a 4:1 patient-level
split of the development set; trials are early-stopped on validation BCE (patience 5) and the
trial with the best validation **AUPRC** is selected (no epoch-level pruning with this objective).
Final models: 5 seeds, early stopping on validation BCE (patience 5, max 80 epochs) on a
seed-independent 4:1 patient-level resplit of the development set (`final_holdout_seed=321`).
Evaluation: seed means; patient-level cluster bootstrap (B = 5,000, seed 42; clusters =
MIMIC-IV `subject_id` / eICU-CRD `uniquepid`) for CIs and paired differences; Platt scaling
fitted per seed on the early-stopping holdout.

## 5. Data access

MIMIC-IV v3.1 and eICU-CRD v2.0 are credentialed PhysioNet databases
(https://physionet.org/content/mimiciv/3.1/, https://physionet.org/content/eicu-crd/2.0/).
Raw and derived patient-level data are not part of this release. The cohort, variable
harmonisation (MIMIC `itemid`s in `itemid_map_mimic4.json`; eICU columns in `make_data_eicu.py`)
and the death-time rule are implemented in the data scripts; `model_data_mimic4_meta.json` and
`model_data_eicu_meta.json` record the schema and cohort rules of the modelling parquets.

## 6. Environment

Reference: Ubuntu, 2× NVIDIA A30 (one used), driver 535.183.01, Python 3.11.15,
PyTorch 2.8.0+cu128, scikit-learn 1.7.1, numpy 2.4.4, pandas 2.3.2, pyarrow 22.0.0,
joblib 1.5.3, scipy 1.17.1, optuna 4.5.0, matplotlib 3.11.0.
`requirements.txt` pins these; `requirements_lock.txt` is the full `pip freeze` of the server
at the release commit.

## 7. Layout of the archived outputs (`artifacts_v2/`)

```
metrics/{internal,external}/per_model_metrics.json        Tables 4-4, 4-5
metrics/external/per_model_metrics__part_<model>.json     the six external per-model jobs merged into the file above
metrics/{internal,external}/per_model_metrics_platt.json  Table 4-7 (Platt rows); derived = the *_platt entries of per_model_metrics.json
metrics/recalib_params.json                               Platt parameters per seed (grud and grgrud_markov, seeds 1-5; one run, 2026-10-24)
metrics/mean_pred.json                                    Sec. IV.5
metrics/table1_cohort.json                                Table 4-1
metrics/table_vars.json, metrics/table_vars.tex           Table 4-2
pr_at_recall.json                                         supporting numbers for Fig. 4-3 (precision at recall 0.1)
compare/{internal,external}/paired_vs_grgrud_markov.json  Table 4-6 (main family, Bonferroni x3), Table 4-7
compare/external/paired_grgrud_markov_vs_{grud_fc,cwlstm}__single.json   the two external single-pair jobs merged into the file above
compare/{internal,external}/paired_grgrud_markov_vs_grud.json            S2 (family of 1; also the GRU-D row of the external main family)
compare/{internal,external}/paired_grud_fc_vs_grud.json   Table 4-6 (H3(c))
compare/{internal,external}/paired_grgrud_markov_vs_grud_platt.json,
compare/{internal,external}/paired_grgrud_markov_platt_vs_grud_platt.json   Table 4-7
compare/external/paired_*__lbfgs.json                     the same three external comparisons computed with the original bootstrap kernel (validation of fast_boot)
figs/fig_pr.pdf, figs/fig_pr.json                         Fig. 4-3
cv_<arm>/{optuna_best_params.json, hpo.log, summary_seed_<s>.json, eval_seed_<s>.log}
hpo_<arm>.db                                              Optuna studies
folds/meta.json, build_mimic4.log, build_eicu.log, build_folds.log
CODE_COMMIT, grgrud_v2.2_code.tar.gz                      commit hash and snapshot of the code at release v2.2
SHA256SUMS                                                checksums of every archived file
```

`tools/package_release.sh` assembles exactly this set from a finished `artifacts_v2/`
(`WEIGHTS=0` omits the weights, see below).

**Trained weights.** The 20 final models (`cv_<arm>/final_model/seed_<s>/final_best.pt`,
4 arms × 5 seeds, ~100 MB) are **not included in this upload** (`WEIGHTS=0`;
`WEIGHTS_NOT_INCLUDED.txt` marks the archive). The PhysioNet Credentialed Health Data Use
Agreement (v1.5.0) does not address models trained on the data explicitly, so the weights are not
redistributed publicly. They are available on request to users with credentialed PhysioNet access;
L2 reproduction needs them, L1 does not.

## 8. History

* **v2.2** (2026-10; code released 2026-12, this release; the thesis numbers) — complete re-run after cohort and feature fixes (age at ICU
  admission, exclusion of ICU-to-ICU transfers, death before admission, GCS from all three
  components, arterial blood-pressure priority, eICU death definition, CW-LSTM forward fill).
  Protocol changes: HPO trial selection by validation AUPRC (was BCE), early-stopping patience 5
  (was 3), all 17 channels including elapsed time are reconstruction targets. Evaluation changes:
  bootstrap kernel `fast_boot.py` (same resamples, agrees with the original kernel to ~1e-15;
  calibration slope/intercept by Newton MLE), external CPU stages run as independent jobs and
  merged (`run_cpu_split_external.sh`, `merge_boot_jsons.py`). v2.1 numbers are not comparable
  with v2.2 and are not released.
* **v2.1** — complete re-run after two defects of an earlier development version (untrained
  GRU-D input-decay parameters; stay-level instead of patient-level MIMIC splits). Results of
  that earlier version are not comparable with v2.1 and were not released.

## 9. License and citation

The code is released under the MIT License (see `LICENSE`). The license covers the code only; MIMIC-IV and eICU-CRD
remain subject to the PhysioNet data use agreements.

Lim, K. (2027). *Time-Resolved ICU Mortality Risk Prediction Based on a Recurrent Network with a Generative Auxiliary Loss*
(생성 손실을 결합한 순환신경망 기반 중환자실 시점별 사망 위험 예측). Master's thesis, Department of Statistics and Data Science,
Graduate School, Chungnam National University, Daejeon, Korea.

## 10. Data citations and references

If you use the data, please also cite the datasets and PhysioNet as required by their terms of use:

* Johnson, A. E. W., Bulgarelli, L., Shen, L., et al. (2023). MIMIC-IV, a freely accessible electronic health record dataset. *Scientific Data*, 10, 1. https://doi.org/10.1038/s41597-022-01899-x
* Johnson, A., Bulgarelli, L., Pollard, T., et al. MIMIC-IV (version 3.1). *PhysioNet*. https://doi.org/10.13026/kpb9-mt58
* Pollard, T. J., Johnson, A. E. W., Raffa, J. D., Celi, L. A., Mark, R. G., & Badawi, O. (2018). The eICU Collaborative Research Database, a freely available multi-center database for critical care research. *Scientific Data*, 5, 180178. https://doi.org/10.1038/sdata.2018.178
* Pollard, T., Johnson, A., Raffa, J., Celi, L. A., Badawi, O., & Mark, R. eICU Collaborative Research Database (version 2.0). *PhysioNet*. https://doi.org/10.13026/C2WM1R
* Goldberger, A. L., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. *Circulation*, 101(23), e215–e220.

Methods this code builds on:

* Che, Z., Purushotham, S., Cho, K., Sontag, D., & Liu, Y. (2018). Recurrent neural networks for multivariate time series with missing values. *Scientific Reports*, 8, 6085. (GRU-D)
* Harutyunyan, H., Khachatrian, H., Kale, D. C., Ver Steeg, G., & Galstyan, A. (2019). Multitask learning and benchmarking with clinical time series data. *Scientific Data*, 6, 96. (cohort, decompensation task, CW-LSTM)
* Krishnan, R. G., Shalit, U., & Sontag, D. (2017). Structured inference networks for nonlinear state space models. *AAAI*. (sequential latent-variable model)

## 11. Acknowledgments

The experiments were run on computing resources of Chungnam National University.

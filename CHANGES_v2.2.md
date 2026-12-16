# v2.2 — cohort / feature fixes (applied on top of v2.1; v2.2 produced every number in the thesis)

All changes are in data construction and one baseline; losses, HPO ranges, seeds,
bootstrap and table code are untouched. Every fix is applied identically to the four
reported models, so it does not favour any arm.

## make_data_mimic4.py
1. **Age** = age at ICU admission: `anchor_age + (year(intime) - anchor_year)`, capped at 90
   (column `age`; `anchor_age`/`anchor_year` are no longer written). The eICU builder writes
   the same column (`age`, ">89" -> 90).
2. **ICU-to-ICU transfer**: a stay with `first_careunit != last_careunit` (MIMIC-IV's own
   encoding of a within-stay unit move) now excludes the whole hadm, in addition to the
   `transfers` careunit rule; the careunit regex also matches "Trauma SICU (TSICU)".
3. **Death time before ICU admission** (`deathtime < intime`): the stay is dropped
   (previously labelled as a survivor).
4. **GCS**: the total is defined only when all three components are observed in the grid
   hour; partial sums are set to missing.
5. **Blood pressure**: arterial-line items (220050/220051/220052) take priority over
   non-invasive/manual items within a grid hour (same rule as eICU), then latest time.
6. Post-hoc / outcome-adjacent and unused static columns are dropped at build time
   (`los`, `dischtime`, `discharge_location`, `hosp_los_days`, `first/last_careunit`, ...).

## make_data_eicu.py
1. **Death**: in-hospital death = `unitdischargestatus=='Expired'` OR
   `hospitaldischargestatus=='Expired'`; death time = ICU discharge offset for ICU deaths,
   else hospital discharge offset.
2. **GCS**: "GCS Total" / "Score (Glasgow Coma Scale)" rows are read; total = sum of the
   three components when all are observed, else the recorded total; partial sums -> missing.
3. Plausible-range filter is applied BEFORE the hourly aggregation for HR/RR/SpO2/BP
   (as in MIMIC-IV).
4. `_grid_last` is deterministic (stable sort; ties -> larger value).
5. `age` column; FiO2 dtype cast (pandas-3 safe).

## prepare_external_fold.py
- Explicit deny-list of post-hoc columns in `_classify_columns` (no longer relies only on the
  MIMIC x eICU column intersection).

## model_base.py / sim_generate.py
- `static_num_cols = ("age",)`.

## cwlstm.py
- Previous-value imputation (`compute_last_observed`) before the per-channel LSTMs, as in the
  Harutyunyan et al. (2019) benchmark; mask stays the second input channel. Flag `cw_ffill`
  (default on).

## Expected changes in the paper
- Figure 2 / Table 1 counts (fewer MIMIC stays; eICU deaths slightly more), eICU GCS
  observation rate (was 0.16), alpha_o (was 0.134), all result tables.
- 4.1: "연령은 입실 시점 나이(90세 상한)" / GCS 규칙 / 혈압 규칙; 3.3: CW-LSTM 결측 대체 서술.

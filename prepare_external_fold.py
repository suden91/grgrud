"""
prepare_external_fold.py  (v2)
— Build the MIMIC-IV development split, a held-out MIMIC-IV INTERNAL test set,
  and the harmonised eICU-CRD EXTERNAL test set.

v2 changes:
  1. All MIMIC-IV splits are drawn at the PATIENT (subject_id) level. v1 split at
     the stay level, so one patient's stays could fall on both sides of a split.
  2. A MIMIC-IV internal test set is carved out FIRST, before any HPO/early-stop
     split, and is never used for model selection:
        --internal_test_mode random    (default) patient-grouped, stratified
        --internal_test_mode none      no internal test (used by the simulation)
  3. EVERY split (internal test, HPO train/val, final train/early-stop resplit in
     model_base) is stratified on the same stay-level composite stratum
     (y_stay = any positive label  x  LOS above/below the median of the set being
     split) and grouped by patient. Per-split stratum shares are written to
     meta.json["cv"]["strata_balance"] and checked (|diff| <= STRATA_TOL).
  4. groups/stay_subject.parquet (stay_id -> subject_id for every MIMIC stay) is
     written so model_base.stratified_holdout_split can keep the final
     train / early-stop resplit patient-disjoint as well.

  Filters (unchanged from v1):
    - Minimum LOS filter (4h) — stay-level safety net.
    - Valid-label filter.
  Stratification basis (unchanged): composite (y_stay x LOS-median bin) at the
  stay level; with grouping, sklearn StratifiedGroupKFold balances it across
  patient groups.
  v2.1: StratifiedGroupKFold(shuffle=True) is broken in sklearn 1.7.x (it
  permutes the per-group stratum counts but not the group index, so the greedy
  assignment sees the wrong group's strata -> effectively a random patient
  split; fixed in 1.8). We therefore relabel subject_id with a seeded random
  permutation and call shuffle=False, whose code path is identical across
  versions — the split no longer depends on the sklearn version (SPLIT_METHOD).

Layout written to --out_dir:
  meta.json
  cv/fold_0/train.parquet, cv/fold_0/val.parquet   (dev; HPO holdout)
  internal/test.parquet                            (MIMIC-IV internal test)
  external/test.parquet                            (eICU-CRD external test)
  groups/stay_subject.parquet                      (MIMIC stay_id -> subject_id)
  groups/cluster_internal.parquet                  (v2.1: internal-test stay_id -> cluster_id = subject_id)
  groups/cluster_external.parquet                  (v2.1: eICU stay_id -> cluster_id = code of uniquepid,
                                                    from --eicu_patient_table patient.csv[.gz])

Usage:
  python prepare_external_fold.py \
      --mimic_path model_data_mimic4.parquet \
      --eicu_path  model_data_eicu.parquet \
      --out_dir    artifacts_v2/folds \
      --internal_test_mode random --internal_test_frac 0.15 --seed 123
"""
from __future__ import annotations

import argparse
import json
import os
from typing import List, Tuple

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

# Single stratified holdout: validation fraction fixed to the paper value.
VAL_FRAC = 0.2
# Stay-level min-LOS safety net (Harutyunyan-style cohort is enforced upstream in
# make_data_*.py; this is redundant for fresh data but kept for legacy files).
MIN_LOS_HOURS = 4.0


# =========================================================================
# Config
# =========================================================================
Y_COL = "y_death_nextgrid"
Y_MASK_COL = "mask_death_valid_aligned"
TIME_MASK_COL = "time_mask"
STAY_COL = "stay_id"
TIME_COL = "grid"

MIMIC_ONLY_IDS = {"subject_id", "hadm_id"}
EICU_ONLY = {"hospitalid"}

EICU_ETHNICITY_TO_MIMIC_RACE = {
    "Caucasian":       "WHITE",
    "African American":"BLACK/AFRICAN AMERICAN",
    "Hispanic":        "HISPANIC/LATINO",
    "Asian":           "ASIAN",
    "Native American": "AMERICAN INDIAN/ALASKA NATIVE",
}
EICU_GENDER_TO_MIMIC = {
    "Male":   "M",
    "Female": "F",
}

LOS_COLS = ("icu_los_hours", "los_hours", "icu_los_hr", "los_hr")

GROUP_COL = "subject_id"            # patient identifier in MIMIC-IV
INTERNAL_TEST_FRAC = 0.15
# Max allowed absolute difference (proportion) between the stratum shares of the
# two sides of a split. StratifiedGroupKFold balances strata only approximately
# because whole patients move together.
STRATA_TOL = 0.02
SPLIT_METHOD = "StratifiedGroupKFold(shuffle=False) on seeded random relabel of subject_id"


# =========================================================================
# Helpers
# =========================================================================
def _load(path: str) -> pd.DataFrame:
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path, low_memory=False)


def _harmonize_eicu(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "ethnicity" in df.columns:
        df["race"] = df["ethnicity"].map(EICU_ETHNICITY_TO_MIMIC_RACE).fillna("OTHER")
        df.drop(columns=["ethnicity"], inplace=True)
    if "gender" in df.columns:
        df["gender"] = df["gender"].map(EICU_GENDER_TO_MIMIC).fillna("__NA__")
    return df


def _compute_stay_los(df: pd.DataFrame) -> pd.Series:
    """Try explicit LOS columns first, fallback to max(grid)."""
    for c in LOS_COLS:
        if c in df.columns:
            return pd.to_numeric(df.groupby(STAY_COL)[c].first(), errors="coerce")
    return df.groupby(STAY_COL)[TIME_COL].max()


def _filter_min_los(df: pd.DataFrame, min_h: float, label: str) -> pd.DataFrame:
    """Drop stays whose LOS is below min_h. (No upper bound — the per-DB LOS
    percentile truncation that used to cap long stays has been removed.)"""
    stay_los = _compute_stay_los(df)
    keep = stay_los[stay_los >= min_h].index
    n_before = stay_los.shape[0]
    df_out = df[df[STAY_COL].isin(keep)].copy()
    print(f"    [{label}] Min-LOS filter (≥{min_h}h): {n_before:,} -> {len(keep):,} stays")
    return df_out


# NOTE: Per-DB LOS percentile truncation has been removed. The make_data_*.py
# pipelines now apply the Harutyunyan-style cohort filters (adult-only,
# single-stay hadm, no ICU transfers, LOS ≥ min_los_hours) plus the label mask
# for rows whose prediction start (next_start_hr) < min_grid_offset_hours at
# extraction time, so downstream LOS truncation is no longer needed and would
# conflict with the benchmark cohort definition.


def _filter_by_valid_labels(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Drop stays that have zero valid label timepoints."""
    y = pd.to_numeric(df[Y_COL], errors="coerce")
    ym = pd.to_numeric(df[Y_MASK_COL], errors="coerce").fillna(0) if Y_MASK_COL in df.columns else pd.Series(1, index=df.index)
    tm = pd.to_numeric(df[TIME_MASK_COL], errors="coerce").fillna(0) if TIME_MASK_COL in df.columns else pd.Series(1, index=df.index)

    valid = ((ym > 0.5) & (tm > 0.5) & y.notna()).astype(int)
    stay_valid = valid.groupby(df[STAY_COL]).sum()
    keep = set(stay_valid[stay_valid > 0].index)

    n_before = df[STAY_COL].nunique()
    df_out = df[df[STAY_COL].isin(keep)].copy()
    print(f"    [{label}] Valid label filter: {n_before:,} -> {len(keep):,} stays (dropped {n_before - len(keep):,})")
    return df_out


def _build_stay_strata_median(df: pd.DataFrame) -> Tuple[pd.DataFrame, float]:
    """Build stay-level composite strata using y_stay and LOS median bin."""
    tmp = df[[STAY_COL, Y_COL]].copy()
    tmp[Y_COL] = pd.to_numeric(tmp[Y_COL], errors="coerce").fillna(0.0)

    if Y_MASK_COL in df.columns:
        m = pd.to_numeric(df[Y_MASK_COL], errors="coerce").fillna(0).astype(int) > 0
        if TIME_MASK_COL in df.columns:
            m = m & (pd.to_numeric(df[TIME_MASK_COL], errors="coerce").fillna(0).astype(int) > 0)
        tmp = tmp[m]

    stay_y = tmp.groupby(STAY_COL)[Y_COL].max().reset_index()
    stay_y["y_stay"] = (stay_y[Y_COL] >= 0.5).astype(int)

    stay_los = _compute_stay_los(df).rename("los_hours").reset_index()
    stay_df = stay_y.merge(stay_los, on=STAY_COL, how="inner")
    stay_df = stay_df[stay_df["los_hours"].notna()].copy()

    if len(stay_df) == 0:
        raise RuntimeError("No stays left with valid LOS after filtering.")

    los_median = float(stay_df["los_hours"].median())
    stay_df["los_bin_median"] = (stay_df["los_hours"] > los_median).astype(int)
    stay_df["strat_key"] = stay_df["y_stay"].astype(str) + "_" + stay_df["los_bin_median"].astype(str)

    return stay_df, los_median


# =========================================================================
# v2: patient-level (grouped) splitting
# =========================================================================
def stay_to_subject_map(df_orig: pd.DataFrame) -> pd.Series:
    """stay_id -> subject_id from the ORIGINAL MIMIC frame (subject_id is dropped
    from the modelling columns because eICU has no equivalent)."""
    if GROUP_COL not in df_orig.columns:
        raise RuntimeError(
            f"MIMIC frame has no '{GROUP_COL}' column — cannot build patient-level "
            "splits. Rebuild model_data_mimic4.parquet with make_data_mimic4.py "
            "(it keeps subject_id)."
        )
    m = df_orig[[STAY_COL, GROUP_COL]].drop_duplicates()
    dup = m[STAY_COL].duplicated(keep=False)
    if dup.any():
        raise RuntimeError(f"{int(dup.sum())} stays map to more than one {GROUP_COL}")
    out = m.set_index(STAY_COL)[GROUP_COL].astype("int64")
    out.index = out.index.astype("int64")
    return out


def grouped_stratified_split(stay_df: pd.DataFrame, stay_to_group: pd.Series,
                             frac: float, seed: int):
    """Patient-disjoint stratified holdout (SPLIT_METHOD).

    stay_df: output of _build_stay_strata_median (STAY_COL, strat_key, ...).
    Uses StratifiedGroupKFold(n_splits=round(1/frac)) and returns fold 0 as the
    holdout, so the realised holdout fraction is ~1/n_splits (reported by the
    caller). Returns (keep_stays, holdout_stays) as sorted int64 arrays.

    Randomness comes only from a seeded relabelling of the patients: shuffle=False
    processes groups in np.unique(codes) order, stable-sorts them by the std of
    their stratum distribution and assigns greedily, so ties are broken by the
    random codes. This path is the same in sklearn 1.7.x and >= 1.8 (the
    shuffle=True path is buggy in 1.7.x; see module docstring).
    """
    stays = stay_df[STAY_COL].to_numpy(np.int64)
    groups = stay_to_group.reindex(stays)
    if groups.isna().any():
        raise RuntimeError(f"{int(groups.isna().sum())} stays have no {GROUP_COL}")
    n_splits = max(2, int(round(1.0 / float(frac))))
    g = groups.to_numpy(np.int64)
    uniq, inv = np.unique(g, return_inverse=True)
    perm = np.random.default_rng(int(seed)).permutation(len(uniq))
    codes = perm[inv]                                   # patient -> seeded random code
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=False)
    keep_idx, ho_idx = next(sgkf.split(np.zeros(len(stays)), stay_df["strat_key"].to_numpy(),
                                       codes))
    keep, ho = np.sort(stays[keep_idx]), np.sort(stays[ho_idx])
    assert_patient_disjoint({"keep": keep, "holdout": ho}, stay_to_group)
    return keep, ho


def assert_patient_disjoint(named_stays: dict, stay_to_group: pd.Series):
    """Fail if any patient appears in more than one of the named stay sets."""
    names = list(named_stays)
    subj = {n: set(stay_to_group.reindex(np.asarray(named_stays[n], dtype=np.int64)).dropna()
                   .astype("int64").tolist()) for n in names}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = subj[a] & subj[b]
            if inter:
                raise AssertionError(
                    f"patient overlap between '{a}' and '{b}': {len(inter)} subjects "
                    f"(e.g. {sorted(inter)[:5]})")


def strata_balance(stay_df: pd.DataFrame, named_stays: dict, tol: float = STRATA_TOL) -> dict:
    """Stratum shares (y_stay x LOS-bin, plus overall positive-stay rate and LOS
    median) per side of a split; raises if any stratum share differs by > tol
    between sides. Returned dict is stored in meta.json for the paper's Table 1."""
    sd = stay_df.set_index(STAY_COL)
    out, shares = {}, {}
    for name, stays in named_stays.items():
        part = sd.loc[np.asarray(stays, dtype=np.int64)]
        sh = part["strat_key"].value_counts(normalize=True).sort_index()
        shares[name] = sh
        out[name] = {
            "stays": int(len(part)),
            "pos_stay_rate": float(part["y_stay"].mean()),
            "los_median_hours": float(part["los_hours"].median()),
            "strata": {k: float(v) for k, v in sh.items()},
        }
    names = list(named_stays)
    keys = sorted(set().union(*[set(v.index) for v in shares.values()]))
    worst = 0.0
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for k in keys:
                worst = max(worst, abs(float(shares[a].get(k, 0.0)) - float(shares[b].get(k, 0.0))))
    out["max_abs_share_diff"] = float(worst)
    if worst > tol:
        raise AssertionError(f"stratum shares differ by {worst:.4f} > {tol} between {names}: "
                             + json.dumps({n: out[n]["strata"] for n in names}))
    return out


def _common_columns(df_mimic: pd.DataFrame, df_eicu: pd.DataFrame) -> List[str]:
    mimic_cols = set(df_mimic.columns) - MIMIC_ONLY_IDS
    eicu_cols = set(df_eicu.columns) - EICU_ONLY
    common = sorted(mimic_cols & eicu_cols)
    return common


def _classify_columns(columns: List[str]) -> dict:
    id_cols = [STAY_COL, TIME_COL]
    label_cols = {Y_COL, Y_MASK_COL, TIME_MASK_COL}
    exclude = set(id_cols) | label_cols
    cat_cols = [c for c in columns if c in ("gender", "race", "insurance", "language", "marital_status", "anchor_year_group") and c not in exclude]
    # v2.2: explicit deny-list of outcome-adjacent / post-hoc columns, in addition to the
    # column intersection of the two databases (which is what used to keep them out).
    POSTHOC = {"icu_los_hours", "los_hours", "los", "dischtime", "admittime", "discharge_location",
               "hosp_los_days", "hosp_los_hours", "ed_los_hours", "hospital_expire_flag", "death_hr",
               "unitdischargestatus", "hospitaldischargestatus", "first_careunit", "last_careunit",
               "anchor_age", "anchor_year", "anchor_year_group"}
    num_cols = [c for c in columns if c not in exclude and c not in cat_cols and c not in POSTHOC]
    return {"id_cols": id_cols, "feature_numeric": num_cols, "feature_categorical": cat_cols}


def _write_fold(df_dev, stays_tr, stays_va, k, cv_dir, dev_name):
    """Materialise the holdout split (train.parquet + val.parquet) and return its
    relative paths."""
    stays_tr, stays_va = set(stays_tr), set(stays_va)
    df_tr = df_dev[df_dev[STAY_COL].isin(stays_tr)].copy()
    df_va = df_dev[df_dev[STAY_COL].isin(stays_va)].copy()

    fold_name = f"fold_{k}"
    fold_dir = os.path.join(cv_dir, fold_name)
    os.makedirs(fold_dir, exist_ok=True)
    df_tr.to_parquet(os.path.join(fold_dir, "train.parquet"), index=False)
    df_va.to_parquet(os.path.join(fold_dir, "val.parquet"), index=False)

    def _mort(df):
        tmp = df.groupby(STAY_COL)[Y_COL].max()
        return (tmp >= 0.5).mean()

    n_pos_va = int((df_va.groupby(STAY_COL)[Y_COL].max() >= 0.5).sum())
    print(
        f"    Fold {k}: Train: {df_tr[STAY_COL].nunique():,} stays, "
        f"{len(df_tr):,} rows, mort={_mort(df_tr):.2%} ({dev_name}) | "
        f"Val: {df_va[STAY_COL].nunique():,} stays, {len(df_va):,} rows, "
        f"mort={_mort(df_va):.2%}, pos_stays={n_pos_va:,} ({dev_name})"
    )
    return {
        "train": os.path.join("cv", fold_name, "train.parquet").replace("\\", "/"),
        "val": os.path.join("cv", fold_name, "val.parquet").replace("\\", "/"),
    }


# =========================================================================
# Main
# =========================================================================
def main():
    parser = argparse.ArgumentParser(
        description="MIMIC-IV -> eICU-CRD external-validation single stratified holdout.")
    parser.add_argument("--mimic_path", type=str, required=True)
    parser.add_argument("--eicu_path", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="artifacts_v2/folds",
                        help="Output dir (default: artifacts_v2/folds)")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--internal_test_mode", choices=("random", "none"), default="random",
                        help="random: patient-grouped, stratified MIMIC internal test (default); "
                             "none: no internal test (simulation)")
    parser.add_argument("--internal_test_frac", type=float, default=INTERNAL_TEST_FRAC,
                        help="target fraction of the internal test "
                             "(realised as ~1/round(1/frac), e.g. 0.15 -> 1/7)")
    parser.add_argument("--strata_tol", type=float, default=STRATA_TOL,
                        help="max |stratum share difference| allowed between split sides")
    parser.add_argument("--internal_test_seed", type=int, default=None,
                        help="seed for the internal-test split (default: --seed + 1000)")
    parser.add_argument("--eicu_patient_table", type=str, default=None,
                        help="v2.1: eICU patient.csv[.gz] (patientunitstayid, uniquepid) for the "
                             "patient-level bootstrap clusters of the external test (required)")
    parser.add_argument("--external_cluster_unit", choices=("uniquepid", "stay"), default="uniquepid",
                        help="uniquepid (default, needs --eicu_patient_table); stay = explicit "
                             "clusters = stays, for data without patient ids (simulation)")
    args = parser.parse_args()
    if args.external_cluster_unit == "uniquepid" and not args.eicu_patient_table:
        parser.error("--eicu_patient_table is required for patient-level external clusters "
                     "(or pass --external_cluster_unit stay explicitly)")
    it_seed = int(args.internal_test_seed if args.internal_test_seed is not None
                  else args.seed + 1000)

    print("=" * 60)
    print("  Direction: MIMIC-IV (train/val) -> eICU-CRD (test)")
    print("=" * 60)

    # 1. Load Data
    print("\n[Loading Data]")
    df_mimic = _load(args.mimic_path)
    print(f"    MIMIC-IV: {len(df_mimic):,} rows, {df_mimic[STAY_COL].nunique():,} stays")
    df_eicu = _load(args.eicu_path)
    print(f"    eICU-CRD: {len(df_eicu):,} rows, {df_eicu[STAY_COL].nunique():,} stays")

    # 2. Harmonize eICU
    print("\n[Harmonising eICU]")
    df_eicu = _harmonize_eicu(df_eicu)

    # 3. Filters (Applied BEFORE column alignment to use internal time/ID columns)
    print("\n[Applying Filters]")
    # NOTE: Adult-only / single-stay hadm / no-ICU-transfer / LOS≥4h, plus the
    # next_start_hr≥4h label mask, are now applied at extraction time in
    # make_data_mimic4.py and make_data_eicu.py (Harutyunyan 2019 convention).
    # The filters below are retained as safety nets in case raw parquet files
    # were produced by an older pipeline.
    # Stay-level: drop too-short stays (safety net; already enforced upstream)
    df_mimic = _filter_min_los(df_mimic, MIN_LOS_HOURS, "MIMIC")
    df_eicu  = _filter_min_los(df_eicu,  MIN_LOS_HOURS, "eICU")

    df_mimic = _filter_by_valid_labels(df_mimic, "MIMIC")
    df_eicu = _filter_by_valid_labels(df_eicu, "eICU")

    # 4. Column Alignment
    print("\n[Aligning Columns]")
    common = _common_columns(df_mimic, df_eicu)
    df_eicu_orig = df_eicu.copy()
    df_mimic_orig = df_mimic.copy()

    df_mimic = df_mimic[common].copy()
    df_eicu = df_eicu[common].copy()

    for mask_col in (Y_MASK_COL, TIME_MASK_COL):
        if mask_col not in common:
            df_eicu[mask_col] = df_eicu_orig[mask_col].values if mask_col in df_eicu_orig.columns else 1
            df_mimic[mask_col] = df_mimic_orig[mask_col].values if mask_col in df_mimic_orig.columns else 1
            print(f"    restored {mask_col}")

    print(f"    common columns: {len(df_mimic.columns)}")

    # 5. MIMIC-IV -> (internal test, dev); eICU-CRD -> external test.
    #    Every MIMIC split is PATIENT-level (v2).
    dev_name, test_name = "MIMIC-IV", "eICU-CRD"
    stay2subj = stay_to_subject_map(df_mimic_orig)
    print(f"    {dev_name}: {stay2subj.index.nunique():,} stays from "
          f"{stay2subj.nunique():,} patients "
          f"({(stay2subj.value_counts() > 1).sum():,} patients with >1 stay)")

    def _mort(df):
        tmp = df.groupby(STAY_COL)[Y_COL].max()
        return (tmp >= 0.5).mean()

    stay_df_all, _ = _build_stay_strata_median(df_mimic)
    all_stays = stay_df_all[STAY_COL].to_numpy(np.int64)
    it_info = {"mode": args.internal_test_mode}
    if args.internal_test_mode == "random":
        dev_stays, it_stays = grouped_stratified_split(
            stay_df_all, stay2subj, args.internal_test_frac, it_seed)
        it_info.update(target_frac=float(args.internal_test_frac),
                       n_splits=int(max(2, round(1.0 / args.internal_test_frac))),
                       seed=it_seed)
    else:
        dev_stays, it_stays = all_stays, np.array([], dtype=np.int64)
    it_info.update(stays=int(len(it_stays)),
                   realised_frac=float(len(it_stays) / max(1, len(all_stays))))
    balance = {}
    if len(it_stays):
        balance["internal_test_vs_dev"] = strata_balance(
            stay_df_all, {"dev": dev_stays, "internal_test": it_stays}, tol=args.strata_tol)

    df_dev = df_mimic[df_mimic[STAY_COL].isin(set(dev_stays))].copy()
    df_it = df_mimic[df_mimic[STAY_COL].isin(set(it_stays))].copy()
    df_test = df_eicu
    if len(it_stays):
        print(f"\n[Internal test ({args.internal_test_mode})] "
              f"{df_it[STAY_COL].nunique():,} stays, "
              f"{stay2subj.reindex(it_stays).nunique():,} patients, "
              f"{len(df_it):,} rows, mort={_mort(df_it):.2%} "
              f"(realised frac={it_info['realised_frac']:.4f})")

    # 6. Patient-grouped stratified HPO holdout on the dev set
    print(
        f"\n[Patient-level stratified holdout on {dev_name} dev] "
        f"(val_frac={VAL_FRAC}, seed={args.seed})"
    )
    stay_df, los_median = _build_stay_strata_median(df_dev)
    print(f"    {dev_name} dev LOS Median: {los_median:.1f}h")

    cv_dir = os.path.join(args.out_dir, "cv")
    external_dir = os.path.join(args.out_dir, "external")
    internal_dir = os.path.join(args.out_dir, "internal")
    groups_dir = os.path.join(args.out_dir, "groups")
    for d in (cv_dir, external_dir, internal_dir, groups_dir):
        os.makedirs(d, exist_ok=True)

    fold_paths = {}
    stays_tr, stays_va = grouped_stratified_split(stay_df, stay2subj, VAL_FRAC, int(args.seed))
    assert_patient_disjoint({"train": stays_tr, "val": stays_va, "internal_test": it_stays},
                            stay2subj)
    balance["hpo_train_vs_val"] = strata_balance(stay_df, {"train": stays_tr, "val": stays_va},
                                                 tol=args.strata_tol)
    for k, v in balance.items():
        print(f"    [strata] {k}: max |share diff| = {v['max_abs_share_diff']:.4f} | "
              + " | ".join(f"{n}: pos={v[n]['pos_stay_rate']:.3f} LOSmed={v[n]['los_median_hours']:.1f}h"
                           for n in v if n != "max_abs_share_diff"))
    fold_paths["fold_0"] = _write_fold(
        df_dev, stays_tr, stays_va, 0, cv_dir, dev_name
    )

    df_te = df_test
    df_te.to_parquet(os.path.join(external_dir, "test.parquet"), index=False)
    print(f"    External Test: {df_te[STAY_COL].nunique():,} stays, {len(df_te):,} rows, mort={_mort(df_te):.2%} ({test_name})")
    if len(it_stays):
        df_it.to_parquet(os.path.join(internal_dir, "test.parquet"), index=False)
    gmap = stay2subj.reindex(np.concatenate([np.asarray(stays_tr), np.asarray(stays_va),
                                             np.asarray(it_stays)])).rename(GROUP_COL)
    gmap.index.name = STAY_COL
    gmap.reset_index().to_parquet(os.path.join(groups_dir, "stay_subject.parquet"), index=False)

    # v2.1 F6: bootstrap clusters (= patients) of the two test sets
    cluster_unit, cluster_counts, cluster_paths = {}, {}, {}
    if len(it_stays):
        ci = pd.DataFrame({STAY_COL: np.sort(np.asarray(it_stays, np.int64))})
        ci["cluster_id"] = stay2subj.reindex(ci[STAY_COL]).to_numpy(np.int64)
        ci.to_parquet(os.path.join(groups_dir, "cluster_internal.parquet"), index=False)
        cluster_unit["internal"] = GROUP_COL
        cluster_paths["internal"] = "groups/cluster_internal.parquet"
        cluster_counts["internal"] = {"stays": int(len(ci)), "patients": int(ci["cluster_id"].nunique())}
    ext_stays = np.sort(df_te[STAY_COL].unique().astype(np.int64))
    ce = pd.DataFrame({STAY_COL: ext_stays})
    if args.external_cluster_unit == "uniquepid":
        pt = pd.read_csv(args.eicu_patient_table, usecols=["patientunitstayid", "uniquepid"])
        pt = pt.drop_duplicates("patientunitstayid")
        code_of = pd.Series(np.unique(pt["uniquepid"].astype(str), return_inverse=True)[1].astype(np.int64),
                            index=pt["patientunitstayid"].astype(np.int64).to_numpy())
        ce["cluster_id"] = code_of.reindex(ext_stays).to_numpy()
        if ce["cluster_id"].isna().any():
            miss = ce.loc[ce["cluster_id"].isna(), STAY_COL].tolist()
            raise RuntimeError(f"{len(miss)} external-test stays have no uniquepid in "
                               f"{args.eicu_patient_table} (e.g. {miss[:5]})")
        ce["cluster_id"] = ce["cluster_id"].astype(np.int64)
        cluster_unit["external"] = "uniquepid"
    else:
        ce["cluster_id"] = ext_stays
        cluster_unit["external"] = "stay"
        print("    [WARN] external clusters = stays (--external_cluster_unit stay)")
    ce.to_parquet(os.path.join(groups_dir, "cluster_external.parquet"), index=False)
    cluster_paths["external"] = "groups/cluster_external.parquet"
    cluster_counts["external"] = {"stays": int(len(ce)), "patients": int(ce["cluster_id"].nunique())}
    for k, v in cluster_counts.items():
        print(f"    [clusters] {k}: {v['stays']:,} stays / {v['patients']:,} {cluster_unit[k]} clusters")

    col_info = _classify_columns(list(df_dev.columns))
    meta = {
        "paths": {
            "cv_dir": "cv",
            "external_test": "external/test.parquet",
            "internal_test": "internal/test.parquet" if len(it_stays) else None,
            "groups": "groups/stay_subject.parquet",
            "clusters": cluster_paths,                   # v2.1 F6
            "folds": fold_paths,
        },
        "cols": {
            "id_cols": col_info["id_cols"], "y_col": Y_COL,
            "y_mask_col": Y_MASK_COL, "time_mask_col": TIME_MASK_COL,
            "feature_numeric": col_info["feature_numeric"],
            "feature_categorical": col_info["feature_categorical"],
        },
        "cv": {
            "seed": int(args.seed),
            "strategy": "patient_level_single_holdout_for_hpo",
            "val_frac": VAL_FRAC,
            "direction": "mimic2eicu",
            "dev_source": dev_name,
            "test_source": test_name,
            "los_median_hours": float(los_median),
            "split_unit": "patient",          # v2 (v1: stay)
            "group_col": GROUP_COL,
            "internal_test": it_info,
            "stratification": "y_stay x LOS-median bin (median of the set being split), patient-grouped",
            "strata_balance": balance,
            "strata_tol": float(args.strata_tol),   # also applied to the final resplit
            "layout_version": 2,
            "split_method": SPLIT_METHOD,                # v2.1 (sklearn-version independent)
            "sklearn_version": sklearn.__version__,
            "cluster_unit": cluster_unit,                # v2.1 F6: bootstrap resampling unit
            "cluster_counts": cluster_counts,
        },
        "filters": {
            "min_los_hours": MIN_LOS_HOURS,
            "note": "Adult-only, single-stay hadm, no ICU transfers, "
                    "LOS>=min_los_hours, plus the next_start_hr>=4h label "
                    "mask — all applied at extraction time in make_data_*.py "
                    "(Harutyunyan 2019, Sci Data).",
        },
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"\nDone! Artifacts saved under {args.out_dir}/")
    print("  Single holdout: cv/fold_0/train.parquet and cv/fold_0/val.parquet")
    print("  Internal test : internal/test.parquet" if len(it_stays) else "  Internal test : (none)")
    print("  External test : external/test.parquet")
    print("  Groups        : groups/stay_subject.parquet")
    print("  Clusters      : " + ", ".join(cluster_paths.values()))

if __name__ == "__main__":
    main()

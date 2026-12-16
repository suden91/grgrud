# make_data_mimic4.py
# ============================================================
# End-to-end builder (NO-LOCF / NO-CARRY-FORWARD):
# (A) Build df3: regular time grid + death label from icustays/admissions/patients.
#     - Follows the Harutyunyan 2019 (Sci Data) cohort definition:
#         * Exclude the whole hadm_id if it has 2+ stay_ids.
#         * Exclude the whole hadm_id if it has an ICU transfer
#           (checked via an 'icu' careunit move in mimic-iv `transfers`).
#         * Keep adult (>=18) patients only.
#     - The time grid is synthesised regularly (floor(LOS/GH)).
#     - Exclude stays with LOS < cfg.min_los_hours (default 4h, Harutyunyan).
#     - Mask (do NOT drop) the label on timepoint rows whose prediction-window
#       start (next_start_hr = (grid + 1) * GH) < cfg.min_grid_offset_hours
#       via mask_death_valid_aligned=0
#       (Harutyunyan: predictions "starting at four hours after admission").
#       The original benchmark restricts only the *prediction* times; the input
#       time series is used from ICU admission (hour 0) onwards, so these early
#       rows are kept as encoder input and only their labels are masked out.
# (B) static features merge (v2.2: age = age at ICU admission, see build_df3_from_cohort)
# (C) vitals last + obs/missing indicators   (no LOCF)
# (D) labs   last + obs/missing indicators   (no LOCF); v2.1 F9: lb_ph / lb_pao2
#     from arterial chartevents items (223830 / 220224), the other labs from labevents
# (E) Save: model_data_mimic4.parquet
#
# v2.1 (F2/F3): vital/lab itemids are NO LONGER mapped on the fly by regex at
# build time. Two-step, human-gated workflow:
#   1) python make_data_mimic4.py --mimic_iv_dir ... --dump_itemid_map cand.json [--dump_counts]
#      reads only d_items / d_labitems (plus chartevents/labevents with
#      --dump_counts), lists EVERY regex candidate with decision keep/exclude
#      (+ reason) and review flags, prints a table, and exits.
#   2) a human checks the table, resolves every "review": true entry and saves
#      the confirmed file as itemid_map_mimic4.json (committed to git).
#   3) python make_data_mimic4.py --mimic_iv_dir ... --itemid_map itemid_map_mimic4.json
#      builds with the decision=="keep" itemids only; the file's sha256 and the
#      per-channel itemid lists are written to <out>_meta.json.
#
# Key points:
#   - cfg.grid_hours: feature aggregation grid (e.g., 1h)
#   - cfg.horizon_hours: prediction window length for death label (e.g., 24h)
#   - cfg.min_age, cfg.min_los_hours, cfg.min_grid_offset_hours: cohort filter
#   - The time grid is synthesised directly from icu_los_hours instead of sofa.csv
#     (removes the external SOFA dependency).
#   - All SOFA-derived features/columns are removed.
# ============================================================

from __future__ import annotations

import os
import re
import sys
import json
import hashlib
import argparse
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional, List, Dict, Callable, Set

from dataset_meta import (
    is_categorical_dtype as _is_categorical_dtype,
    build_columns_catalog,
    write_dataset_meta,
)

# ============================================================
# 0) Config
# ============================================================
@dataclass
class CFG:
    mimic_iv_dir: str = "mimiciv/3.1"
    out_path: str = "model_data_mimic4.parquet"

    grid_hours: int = 1
    horizon_hours: int = 24

    min_age: int = 18
    min_los_hours: float = 4.0
    min_grid_offset_hours: float = 4.0
    max_age_cap: float = 90.0     # v2.2: ages above are set to 90 (eICU ">89" -> 90)

    chunksize: int = 2_000_000
    debug: bool = True
    itemid_map: str = ""          # v2.1: confirmed itemid map (required for a build)


# ============================================================
# 1) Paths helper
# ============================================================
def _paths(cfg: CFG):
    hosp_dir = os.path.join(cfg.mimic_iv_dir, "hosp")
    icu_dir = os.path.join(cfg.mimic_iv_dir, "icu")

    return {
        "HOSP_DIR": hosp_dir,
        "ICU_DIR": icu_dir,
        "ICUSTAYS_PATH": os.path.join(icu_dir, "icustays.csv.gz"),
        "ADMISSIONS_PATH": os.path.join(hosp_dir, "admissions.csv.gz"),
        "PATIENTS_PATH": os.path.join(hosp_dir, "patients.csv.gz"),
        "TRANSFERS_PATH": os.path.join(hosp_dir, "transfers.csv.gz"),
        "CHARTEVENTS_PATH": os.path.join(icu_dir, "chartevents.csv.gz"),
        "D_ITEMS_PATH": os.path.join(icu_dir, "d_items.csv.gz"),
        "LABEVENTS_PATH": os.path.join(hosp_dir, "labevents.csv.gz"),
        "D_LABITEMS_PATH": os.path.join(hosp_dir, "d_labitems.csv.gz"),
        "INPUTEVENTS_PATH": os.path.join(icu_dir, "inputevents.csv.gz"),
        "PROCEDUREEVENTS_PATH": os.path.join(icu_dir, "procedureevents.csv.gz"),
    }


# ============================================================
# 2) Common utils
# ============================================================
def _to_int_series(s):
    return pd.to_numeric(s, errors="coerce").astype("Int64")


def _safe_datetime(s):
    return pd.to_datetime(s, errors="coerce")


def _ensure_cols(df, cols):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")


def _filter_plausible_ranges(df, varname_col, value_col="valuenum"):
    v = pd.to_numeric(df[value_col], errors="coerce").astype(float)
    rules = {
        "lactate": (0.0, 30.0),
        "creatinine": (0.0, 20.0),
        "bilirubin": (0.0, 60.0),
        "wbc": (0.0, 300.0),
        "ph": (6.5, 8.0),
        "pao2": (10.0, 700.0),
        "platelet": (1.0, 2500.0),
        "hr": (0.0, 300.0),
        "rr": (0.0, 120.0),
        "spo2": (0.0, 100.0),
        "temp": (25.0, 45.0),
        "sbp": (0.0, 300.0),
        "dbp": (0.0, 200.0),
        "map": (0.0, 250.0),
        "fio2": (0.1, 1.0),
        "gcs_eye": (1.0, 4.0),
        "gcs_motor": (1.0, 6.0),
        "gcs_verbal": (1.0, 5.0),
    }
    keep = pd.Series(True, index=df.index)
    for name, (lo, hi) in rules.items():
        m = df[varname_col].eq(name)
        if m.any():
            keep.loc[m] = (v.loc[m] >= lo) & (v.loc[m] <= hi)
    return df[keep]


def _assert_unique_cols(df: pd.DataFrame, where: str):
    if not df.columns.is_unique:
        dup = df.columns[df.columns.duplicated()].tolist()
        raise RuntimeError(f"[{where}] Duplicate column names detected: {dup}")


def _merge_drop_overlap(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    on,
    how: str = "left",
    validate: Optional[str] = None,
    where: str = "merge",
) -> pd.DataFrame:
    on_set = set([on] if isinstance(on, str) else list(on))
    overlap = [c for c in right.columns if (c in left.columns) and (c not in on_set)]
    if overlap:
        right = right.drop(columns=overlap)
    out = left.merge(right, on=on, how=how, validate=validate)
    _assert_unique_cols(out, where)
    return out


def debug_death_and_label(df: pd.DataFrame, cfg: CFG, tag: str = ""):
    print(f"\n========== DEBUG REPORT {tag} ==========")
    if "stay_id" in df.columns:
        print("rows:", len(df), "stays:", df["stay_id"].nunique())
    else:
        print("rows:", len(df))

    if "y_death_nextgrid" in df.columns and "stay_id" in df.columns:
        y = pd.to_numeric(df["y_death_nextgrid"], errors="coerce").fillna(0)
        print("row-level y pos rate:", float((y == 1).mean()))
        s = df.assign(_y=y).groupby("stay_id")["_y"].max()
        print("stay-level any y=1:", int((s == 1).sum()), "/", len(s), f"({float((s==1).mean()):.4%})")

    for c in ["death_time_inhosp", "death_hr_inhosp_full", "death_hr_inhosp", "death_time", "death_hr"]:
        if c in df.columns:
            if "time" in c:
                nn = int(pd.to_datetime(df[c], errors="coerce").notna().sum())
            else:
                nn = int(pd.to_numeric(df[c], errors="coerce").notna().sum())
            print(f"{c} non-null rows:", nn, "/", len(df))

    if all(c in df.columns for c in ["stay_id", "baseline_time"]):
        bt = pd.to_datetime(df["baseline_time"], errors="coerce")
        H = int(cfg.horizon_hours)

        def _count_within(time_col):
            if time_col not in df.columns:
                return None
            t = pd.to_datetime(df[time_col], errors="coerce")
            delta_h = (t - bt).dt.total_seconds() / 3600.0
            return int(((delta_h >= 0) & (delta_h <= H)).sum())

        print("death_time_inhosp within first horizon rows:", _count_within("death_time_inhosp"))
        print("death_time within first horizon rows:", _count_within("death_time"))


def _exclude_multi_stay_and_transfers(
    icu: pd.DataFrame,
    transfers_path: str,
    debug: bool = True,
) -> pd.DataFrame:
    """Apply Harutyunyan-style hadm-level exclusion."""
    n_before = icu["hadm_id"].nunique()

    cnt = icu.groupby("hadm_id")["stay_id"].nunique()
    keep_hadm = set(cnt.index[cnt == 1].tolist())
    icu = icu[icu["hadm_id"].isin(keep_hadm)].copy()
    n_after = icu["hadm_id"].nunique()
    if debug:
        print(f"  [DF3] drop multi-stay hadm: {n_before:,} -> {n_after:,} hadm_ids")

    # v2.2: a within-stay ICU->ICU move is encoded by MIMIC-IV itself as
    # first_careunit != last_careunit on icustays (consecutive ICU units are merged
    # into one stay_id). Exclude the whole hadm — independent of the careunit regex.
    if {"first_careunit", "last_careunit"} <= set(icu.columns):
        moved = icu["first_careunit"].astype(str) != icu["last_careunit"].astype(str)
        bad_hadm_fl = set(icu.loc[moved, "hadm_id"].unique())
        icu = icu[~icu["hadm_id"].isin(bad_hadm_fl)].copy()
        if debug:
            print(f"  [DF3] drop hadm with first_careunit != last_careunit: "
                  f"{n_after:,} -> {icu['hadm_id'].nunique():,} hadm_ids ({len(bad_hadm_fl):,} removed)")
        n_after = icu["hadm_id"].nunique()

    if not os.path.exists(transfers_path):
        print(
            f"  [DF3][WARN] transfers.csv.gz not found at {transfers_path}; "
            f"skipping ICU-transfer exclusion."
        )
        return icu

    tx = pd.read_csv(
        transfers_path,
        usecols=["hadm_id", "careunit"],
        low_memory=False,
    )
    tx = tx[tx["hadm_id"].isin(set(icu["hadm_id"].unique()))].copy()
    cu = tx["careunit"].astype(str)
    is_icu = (
        cu.str.contains("Intensive Care", case=False, na=False)
        | cu.str.contains(r"\bICU\b", case=False, na=False, regex=True)
        | cu.str.contains(r"\(ICU\)", case=False, na=False, regex=True)
        | cu.str.contains("Coronary Care", case=False, na=False)
        | cu.str.contains(r"\bT?SICU\b", case=False, na=False, regex=True)   # v2.2: "Trauma SICU (TSICU)"
    )
    tx_icu = tx[is_icu]
    icu_unit_counts = tx_icu.groupby("hadm_id")["careunit"].nunique()
    bad_hadm = set(icu_unit_counts.index[icu_unit_counts > 1].tolist())
    if bad_hadm:
        icu = icu[~icu["hadm_id"].isin(bad_hadm)].copy()
    n_final = icu["hadm_id"].nunique()
    if debug:
        print(
            f"  [DF3] drop hadm with ICU transfers: {n_after:,} -> {n_final:,} hadm_ids "
            f"({len(bad_hadm):,} hadm_ids removed)"
        )

    return icu


# ============================================================
# 3) (A) Build df3 skeleton from cohort
# ============================================================
def build_df3_from_cohort(cfg: CFG, P: dict) -> pd.DataFrame:
    icu = pd.read_csv(
        P["ICUSTAYS_PATH"],
        usecols=["subject_id", "hadm_id", "stay_id", "intime", "outtime",
                 "first_careunit", "last_careunit"],
        parse_dates=["intime", "outtime"],
        low_memory=False,
    )

    pat = pd.read_csv(
        P["PATIENTS_PATH"],
        usecols=["subject_id", "anchor_age", "anchor_year"],
        parse_dates=None,
        low_memory=False,
    )
    pat["anchor_age"] = pd.to_numeric(pat["anchor_age"], errors="coerce")
    pat["anchor_year"] = pd.to_numeric(pat["anchor_year"], errors="coerce")
    n_before = len(icu)
    icu = icu.merge(pat[["subject_id", "anchor_age", "anchor_year"]], on="subject_id", how="left")
    # v2.2: age AT ICU ADMISSION (MIMIC-IV docs: age = anchor_age + (year(intime) - anchor_year)),
    # capped at cfg.max_age_cap like eICU's ">89" -> 90. The raw anchor_age is NOT a feature.
    icu["age"] = (icu["anchor_age"] + (icu["intime"].dt.year - icu["anchor_year"])).clip(upper=float(cfg.max_age_cap))
    icu = icu[icu["age"].notna() & (icu["age"] >= int(cfg.min_age))].copy()
    icu = icu.drop(columns=["anchor_age", "anchor_year"])
    if cfg.debug:
        print(f"  [DF3] adult filter (age at ICU admission >= {cfg.min_age}): {n_before:,} -> {len(icu):,} stays")

    icu = _exclude_multi_stay_and_transfers(
        icu,
        transfers_path=P["TRANSFERS_PATH"],
        debug=cfg.debug,
    )

    adm = pd.read_csv(
        P["ADMISSIONS_PATH"],
        usecols=["subject_id", "hadm_id", "deathtime"],
        parse_dates=["deathtime"],
        low_memory=False,
    )
    cohort = icu.merge(adm, on=["subject_id", "hadm_id"], how="left")

    cohort["baseline_time"] = cohort["intime"]
    cohort["icu_los_hours"] = (cohort["outtime"] - cohort["baseline_time"]).dt.total_seconds() / 3600.0

    cohort["death_time_inhosp"] = cohort["deathtime"]
    cohort["death_hr_inhosp_full"] = (
        cohort["death_time_inhosp"] - cohort["baseline_time"]
    ).dt.total_seconds() / 3600.0

    cohort["death_hr_inhosp"] = cohort["death_hr_inhosp_full"]
    if cfg.debug:
        n_inhosp = int(cohort["death_hr_inhosp"].notna().sum())
        n_icu = int(
            (
                cohort["death_hr_inhosp_full"].notna()
                & (cohort["death_hr_inhosp_full"] <= cohort["icu_los_hours"] + 1.0)
            ).sum()
        )
        print(
            f"  [DF3] death scope = in_hospital (Harutyunyan): "
            f"{n_inhosp:,} stays with in-hospital death "
            f"(of which {n_icu:,} died in ICU)"
        )

    cohort["death_time"] = cohort["deathtime"]
    cohort["death_hr"] = (cohort["death_time"] - cohort["baseline_time"]).dt.total_seconds() / 3600.0

    # v2.2: a death time BEFORE ICU admission is a data inconsistency -> drop the stay
    # (previously it was set to NaN, i.e. the stay was labelled as a survivor).
    bad_death = cohort["death_hr_inhosp_full"].notna() & (cohort["death_hr_inhosp_full"] < 0)
    if bad_death.any():
        if cfg.debug:
            print(f"  [DF3] drop stays with deathtime < intime: {int(bad_death.sum()):,} stays")
        cohort = cohort[~bad_death].copy()
    for c in ["death_hr_inhosp", "death_hr", "death_hr_inhosp_full"]:
        if c in cohort.columns:
            cohort.loc[(cohort[c] < 0) | (cohort[c] > 1e6), c] = np.nan

    n_before = len(cohort)
    cohort = cohort[
        cohort["icu_los_hours"].notna()
        & (cohort["icu_los_hours"] >= float(cfg.min_los_hours))
    ].copy()
    if cfg.debug:
        print(f"  [DF3] LOS >= {cfg.min_los_hours}h filter: {n_before:,} -> {len(cohort):,} stays")

    cohort["stay_id"] = _to_int_series(cohort["stay_id"])
    cohort = cohort.dropna(subset=["stay_id"]).copy()
    cohort["stay_id"] = cohort["stay_id"].astype(int)

    cohort_base = cohort[
        ["subject_id", "hadm_id", "stay_id", "baseline_time", "outtime", "icu_los_hours", "age",
         "death_time_inhosp", "death_hr_inhosp_full", "death_hr_inhosp", "death_time", "death_hr"]
    ].copy()

    GH = int(cfg.grid_hours)
    H = int(cfg.horizon_hours)

    n_grid = np.floor(cohort_base["icu_los_hours"].values / GH).astype(np.int64)
    n_grid = np.maximum(n_grid, 0)
    keep_stay = n_grid > 0
    if not keep_stay.any():
        raise RuntimeError(
            "[DF3] No stays produced any grid rows. "
            "Check icu_los_hours and grid_hours."
        )
    cohort_base = cohort_base.loc[keep_stay].reset_index(drop=True)
    n_grid = n_grid[keep_stay]

    df = cohort_base.loc[cohort_base.index.repeat(n_grid)].reset_index(drop=True)
    df["grid"] = df.groupby("stay_id", sort=False).cumcount().astype(np.int64)
    df["hr"] = (df["grid"] * GH).astype(np.int64)

    df["next_start_hr"] = (df["grid"] + 1) * GH
    df["next_end_hr"] = df["next_start_hr"] + H

    df["y_death_nextgrid"] = (
        df["death_hr_inhosp"].notna()
        & (df["death_hr_inhosp"] >= df["next_start_hr"])
        & (df["death_hr_inhosp"] < df["next_end_hr"])
    ).astype("int8")

    df = df[df["icu_los_hours"].notna() & (df["icu_los_hours"] >= df["next_start_hr"])].copy()
    df = df[df["death_hr_inhosp"].isna() | (df["death_hr_inhosp"] >= df["next_start_hr"])].copy()

    min_off = float(cfg.min_grid_offset_hours)
    df["mask_death_valid_aligned"] = (df["next_start_hr"] >= min_off).astype(np.int8)
    df["time_mask"] = np.int8(1)
    if cfg.debug:
        n_valid = int(df["mask_death_valid_aligned"].sum())
        print(f"  [DF3] grid-offset mask (label valid when next_start_hr >= {min_off}h): "
              f"{len(df):,} rows kept, {n_valid:,} with valid label")

    df = df.sort_values(["stay_id", "grid"]).reset_index(drop=True)

    _assert_unique_cols(df, "df3:build_df3_from_cohort")
    return df


# ============================================================
# 4) (B) Static features# ============================================================
def add_static_features(df: pd.DataFrame, P: dict) -> pd.DataFrame:
    patients = pd.read_csv(
        P["PATIENTS_PATH"],
        usecols=["subject_id", "gender"],
        low_memory=False,
    )
    admissions = pd.read_csv(
        P["ADMISSIONS_PATH"],
        usecols=[
            "subject_id","hadm_id",
            "admission_type","admission_location","discharge_location",
            "insurance","language","marital_status","race",
            "hospital_expire_flag",
            "edregtime","edouttime","admittime","dischtime"
        ],
        parse_dates=["edregtime","edouttime","admittime","dischtime"],
        low_memory=False,
    )
    icustays = pd.read_csv(
        P["ICUSTAYS_PATH"],
        usecols=["subject_id","hadm_id","stay_id","first_careunit","last_careunit","los"],
        low_memory=False,
    )

    admissions["ed_los_hours"]  = (admissions["edouttime"] - admissions["edregtime"]).dt.total_seconds() / 3600.0
    admissions["hosp_los_days"] = (admissions["dischtime"] - admissions["admittime"]).dt.total_seconds() / (3600 * 24)

    out = _merge_drop_overlap(
        df, icustays,
        on=["subject_id","hadm_id","stay_id"],
        how="left",
        validate="m:1",
        where="static:icustays"
    )

    out = _merge_drop_overlap(
        out, admissions.drop(columns=["subject_id"]),
        on="hadm_id",
        how="left",
        validate="m:1",
        where="static:admissions"
    )

    out = _merge_drop_overlap(
        out, patients,
        on="subject_id",
        how="left",
        validate="m:1",
        where="static:patients"
    )

    _assert_unique_cols(out, "static:final")
    return out


# ============================================================
# ============================================================
# 5) (C) Vitals/Labs last + indicators (NO-LOCF)
#     - shared helper factoring out the duplicated vitals/labs logic
# ============================================================

def _add_measurement_last_with_indicators(df: pd.DataFrame, cfg: CFG, *, var_col: str,
                                          prefix: str, **collect_kw) -> pd.DataFrame:
    """collect (one events file) + pivot — see _collect_measurement_last and
    _pivot_last_with_indicators."""
    m_last = _collect_measurement_last(df, cfg, var_col=var_col, **collect_kw)
    return _pivot_last_with_indicators(df, m_last, var_col=var_col, prefix=prefix)


def _collect_measurement_last(
    df: pd.DataFrame,
    cfg: CFG,
    *,
    events_path: str,
    usecols: List[str],
    id_filter_sets: Dict[str, Set[int]],
    stay_lookup: pd.DataFrame,
    merge_on: List[str],
    itemid_to_var: Dict[int, str],
    var_col: str,
    itemid_priority: Optional[Dict[int, int]] = None,
    time_col: str = "charttime",
    value_col: str = "valuenum",
    uom_col: str = "valueuom",
    postprocess: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None,
) -> Optional[pd.DataFrame]:
    """
    Shared chunk processing (one events file):
      - read events (csv) in chunks
      - filter by (id cols, itemid)
      - merge (intime/outtime) + filter by time range
      - compute grid (cfg.grid_hours)
      - select the last measurement per (stay_id, grid, var)
    Returns the long table (stay_id, grid, var_col, last), or None if nothing
    matched. _pivot_last_with_indicators turns it into wide columns.

    Notes:
      - stay_lookup must contain merge_on + ["stay_id", "intime", "outtime"].
      - itemid_to_var is an itemid -> var(str) mapping.
    """
    if df.empty:
        return None

    _ensure_cols(df, ["stay_id", "grid", "baseline_time", "outtime"])
    _ensure_cols(stay_lookup, merge_on + ["stay_id", "intime", "outtime"])

    GH = int(cfg.grid_hours)
    max_grid_by_stay = df.groupby("stay_id")["grid"].max().to_dict()

    selected_itemids = set(itemid_to_var.keys())
    if not selected_itemids:
        return None

    parts: List[pd.DataFrame] = []

    for ch in pd.read_csv(events_path, usecols=usecols, chunksize=cfg.chunksize, low_memory=False):
        # ids / itemid numeric + filter
        for c in list(id_filter_sets.keys()) + ["itemid"]:
            if c in ch.columns:
                ch[c] = pd.to_numeric(ch[c], errors="coerce")
        needed_num = [c for c in list(id_filter_sets.keys()) + ["itemid"] if c in ch.columns]
        ch = ch.dropna(subset=needed_num)
        for c in needed_num:
            ch[c] = ch[c].astype(int)

        for c, sset in id_filter_sets.items():
            if c in ch.columns:
                ch = ch[ch[c].isin(sset)]
        if ch.empty:
            continue

        ch = ch[ch["itemid"].isin(selected_itemids)]
        if ch.empty:
            continue

        ch[time_col] = _safe_datetime(ch[time_col])
        ch[value_col] = pd.to_numeric(ch[value_col], errors="coerce")
        ch = ch[ch[time_col].notna() & ch[value_col].notna()]
        if ch.empty:
            continue

        # merge intime/outtime
        tmp = ch.merge(stay_lookup, on=merge_on, how="inner")
        if tmp.empty:
            continue

        # within ICU stay window
        tmp = tmp[(tmp[time_col] >= tmp["intime"]) & (tmp["outtime"].isna() | (tmp[time_col] <= tmp["outtime"]))].copy()
        if tmp.empty:
            continue

        hr = ((tmp[time_col] - tmp["intime"]).dt.total_seconds() // 3600).astype("int64")
        tmp = tmp[hr >= 0].copy()
        if tmp.empty:
            continue
        tmp["hr"] = hr[hr >= 0]
        tmp["grid"] = (tmp["hr"] // GH).astype(int)

        tmp["max_grid"] = tmp["stay_id"].map(max_grid_by_stay)
        tmp = tmp[tmp["max_grid"].notna() & (tmp["grid"] <= tmp["max_grid"])].copy()
        if tmp.empty:
            continue

        tmp[var_col] = tmp["itemid"].map(itemid_to_var)
        tmp = tmp[tmp[var_col].notna()].copy()
        if tmp.empty:
            continue

        if postprocess is not None:
            tmp = postprocess(tmp)
            if tmp is None or tmp.empty:
                continue

        tmp = _filter_plausible_ranges(tmp, varname_col=var_col, value_col=value_col)
        if tmp.empty:
            continue

        # Deterministic "last value" (v2.1): sort by (charttime, itemid, value)
        # with a stable sort, so ties no longer depend on input row order. Rule:
        # the latest charttime wins; at the same charttime the LARGEST itemid
        # wins; at the same (charttime, itemid) the largest value wins.
        # v2.2: an optional source priority (e.g. arterial BP over non-invasive BP)
        # is applied BEFORE the time rule, so a grid hour that has both sources
        # keeps the preferred one (same rule as make_data_eicu.py: invasive first).
        tmp["_prio"] = tmp["itemid"].map(itemid_priority).fillna(0).astype(int) if itemid_priority else 0
        tmp = tmp.sort_values(["_prio", time_col, "itemid", value_col], kind="stable")
        key = ["stay_id", "grid", var_col]
        last = tmp.groupby(key, as_index=False).tail(1)[key + ["_prio", time_col, "itemid", value_col]]
        last = last.rename(columns={value_col: "last"})
        parts.append(last)

    if not parts:
        return None

    m_last = pd.concat(parts, ignore_index=True).sort_values(["_prio", time_col, "itemid", "last"], kind="stable")
    m_last = (m_last.groupby(["stay_id", "grid", var_col], as_index=False).tail(1)
              .drop(columns=["_prio", time_col, "itemid"]))
    return m_last


def _pivot_last_with_indicators(df: pd.DataFrame, m_last: Optional[pd.DataFrame], *,
                                var_col: str, prefix: str) -> pd.DataFrame:
    """Wide pivot of the long last-value table + obs/missing indicators:
    <prefix><var>_last (sorted by var), then _obs, then _missing columns."""
    if df.empty or m_last is None or m_last.empty:
        return df

    # values wide
    val_wide = m_last.pivot(index=["stay_id", "grid"], columns=var_col, values="last")
    val_wide.columns = [f"{prefix}{c}_last" for c in val_wide.columns]
    val_wide = val_wide.reset_index()

    # obs wide
    obs = m_last.copy()
    obs["obs"] = 1
    obs_wide = obs.pivot_table(index=["stay_id", "grid"], columns=var_col, values="obs", aggfunc="max")
    obs_wide = obs_wide.fillna(0).astype("int8")
    obs_wide.columns = [f"{prefix}{c}_obs" for c in obs_wide.columns]
    obs_wide = obs_wide.reset_index()

    out = df.merge(val_wide, on=["stay_id", "grid"], how="left").merge(obs_wide, on=["stay_id", "grid"], how="left")
    out = out.sort_values(["stay_id", "grid"]).reset_index(drop=True)

    val_cols = [c for c in out.columns if c.startswith(prefix) and c.endswith("_last")]
    for c in val_cols:
        out[c.replace("_last", "_missing")] = out[c].isna().astype("int8")

    obs_cols = [c for c in out.columns if c.startswith(prefix) and c.endswith("_obs")]
    if obs_cols:
        out[obs_cols] = out[obs_cols].fillna(0).astype("int8")

    return out


def _stay_time_lookup(df: pd.DataFrame) -> pd.DataFrame:
    """stay_id -> (intime, outtime) for stay-keyed events (chartevents)."""
    st = (df[["stay_id", "baseline_time", "outtime"]].drop_duplicates(subset=["stay_id"])
          .rename(columns={"baseline_time": "intime"}).copy())
    st["stay_id"] = pd.to_numeric(st["stay_id"], errors="coerce")
    st = st.dropna(subset=["stay_id", "intime"]).copy()
    st["stay_id"] = st["stay_id"].astype(int)
    return st


def _stay_hadm_lookup(df: pd.DataFrame) -> pd.DataFrame:
    """(subject_id, hadm_id) -> stay_id, intime, outtime for labevents."""
    st = (df[["subject_id", "hadm_id", "stay_id", "baseline_time", "outtime"]]
          .drop_duplicates(subset=["stay_id"]).rename(columns={"baseline_time": "intime"}).copy())
    for c in ("subject_id", "hadm_id", "stay_id"):
        st[c] = pd.to_numeric(st[c], errors="coerce")
    st = st.dropna(subset=["subject_id", "hadm_id", "stay_id", "intime"]).copy()
    for c in ("subject_id", "hadm_id", "stay_id"):
        st[c] = st[c].astype(int)
    return st


# v2.2: arterial-line BP items win over non-invasive/manual BP within a grid hour
# (make_data_eicu.py uses the same "invasive preferred" rule).
ARTERIAL_BP_PRIORITY = {220050: 1, 220051: 1, 220052: 1}   # ABP systolic / diastolic / mean


def _chartevents_postprocess(tmp: pd.DataFrame) -> pd.DataFrame:
    # temp F->C
    is_temp = tmp["vital"].eq("temp")
    if is_temp.any() and "valueuom" in tmp.columns:
        uom = tmp.loc[is_temp, "valueuom"].astype(str).str.upper()
        v = tmp.loc[is_temp, "valuenum"].astype(float)
        is_f = uom.str.contains("F", na=False) | (v >= 79)
        tmp.loc[is_temp & is_f, "valuenum"] = (tmp.loc[is_temp & is_f, "valuenum"] - 32) * (5 / 9)
    # FiO2: normalize percentage (>1) to fraction
    is_fio2 = tmp["vital"].eq("fio2")
    if is_fio2.any():
        v = tmp.loc[is_fio2, "valuenum"].astype(float)
        tmp.loc[is_fio2 & (v > 1.0), "valuenum"] = v[v > 1.0] / 100.0
    return tmp


def _aggregate_gcs(df3: pd.DataFrame) -> pd.DataFrame:
    """GCS: aggregate Eye+Motor+Verbal -> vs_gcs_* (sum of the observed parts)."""
    gcs_parts = ["vs_gcs_eye_last", "vs_gcs_motor_last", "vs_gcs_verbal_last"]
    if all(c in df3.columns for c in gcs_parts):
        gcs_vals = df3[gcs_parts].apply(pd.to_numeric, errors="coerce")
        # v2.2: the total is defined only when ALL three components are observed in
        # the grid hour (a partial sum, e.g. eye+motor, is not a GCS score).
        gcs_any = gcs_vals.notna().all(axis=1)
        n_partial = int((gcs_vals.notna().any(axis=1) & ~gcs_any).sum())
        df3["vs_gcs_last"] = gcs_vals.sum(axis=1).where(gcs_any, np.nan).astype("float32")
        df3["vs_gcs_obs"] = gcs_any.astype("int8")
        df3["vs_gcs_missing"] = (~gcs_any).astype("int8")
        print(f"    GCS partial-component grids set to missing: {n_partial:,}")
        # Drop sub-components
        drop_gcs = [c for c in df3.columns if c.startswith("vs_gcs_eye") or
                    c.startswith("vs_gcs_motor") or c.startswith("vs_gcs_verbal")]
        df3 = df3.drop(columns=drop_gcs)
        print(f"    GCS aggregated: {gcs_parts} → vs_gcs_last (obs={df3['vs_gcs_obs'].mean():.3f})")
    else:
        found = [c for c in gcs_parts if c in df3.columns]
        print(f"    [WARN] GCS sub-components missing: found={found}")
    return df3


def add_measurements(df: pd.DataFrame, cfg: CFG, P: dict, imap: dict) -> pd.DataFrame:
    """Vitals (vs_*), GCS total and labs (lb_*) from the confirmed itemid map.

    v2.1 F9: the lb_ph / lb_pao2 channels come from ARTERIAL chartevents items
    (imap["itemid_to_chart_lab"], e.g. 223830 "PH (Arterial)", 220224 "Arterial O2
    pressure"; Harutyunyan 2019 variable map, matching eICU lab pH / paO2), the
    other labs from labevents. chartevents is read ONCE for vitals + chart labs.
    The chart-lab rows are pivoted together with the labevents rows under the
    lb_ prefix, so the lb_* column names, order and dtypes are unchanged.
    """
    vit, chl, lab = imap["itemid_to_vital"], imap["itemid_to_chart_lab"], imap["itemid_to_lab"]
    if not vit or not chl or not lab:
        raise ValueError("itemid map has an empty vitals / chart_labs / labs group")
    clash = (set(vit.values()) | set(lab.values())) & set(chl.values())
    if clash or set(vit) & set(chl):
        raise ValueError(f"chart_labs overlap vitals/labs: channels {sorted(clash)}, "
                         f"itemids {sorted(set(vit) & set(chl))}")

    stay_time = _stay_time_lookup(df)
    chart = _collect_measurement_last(
        df, cfg, events_path=P["CHARTEVENTS_PATH"],
        usecols=["stay_id", "charttime", "itemid", "valuenum", "valueuom"],
        id_filter_sets={"stay_id": set(stay_time["stay_id"].tolist())},
        stay_lookup=stay_time, merge_on=["stay_id"],
        itemid_to_var={**vit, **chl}, var_col="vital", postprocess=_chartevents_postprocess,
        itemid_priority=ARTERIAL_BP_PRIORITY)
    chart_lab_names = set(chl.values())
    if chart is not None:
        is_cl = chart["vital"].isin(chart_lab_names)
        vit_last = chart[~is_cl]
        chl_last = chart[is_cl].rename(columns={"vital": "lab"})
    else:
        vit_last = chl_last = None

    df = _pivot_last_with_indicators(df, vit_last, var_col="vital", prefix="vs_")
    print("[3] +vitals (NO-LOCF):", df.shape)
    df = _aggregate_gcs(df)

    stay_table = _stay_hadm_lookup(df)
    lab_last = _collect_measurement_last(
        df, cfg, events_path=P["LABEVENTS_PATH"],
        usecols=["subject_id", "hadm_id", "itemid", "charttime", "valuenum", "valueuom"],
        id_filter_sets={"subject_id": set(stay_table["subject_id"].unique().tolist()),
                        "hadm_id": set(stay_table["hadm_id"].unique().tolist())},
        stay_lookup=stay_table, merge_on=["subject_id", "hadm_id"],
        itemid_to_var=lab, var_col="lab")
    parts = [x for x in (lab_last, chl_last) if x is not None and len(x)]
    m_lab = pd.concat(parts, ignore_index=True) if parts else None
    df = _pivot_last_with_indicators(df, m_lab, var_col="lab", prefix="lb_")
    print("[4] +labs   (NO-LOCF; ph/pao2 from arterial chartevents):", df.shape)
    return df


# ============================================================
# 6) itemid map: candidate dump (review gate) + confirmed-map loader (v2.1 F2/F3)
# ============================================================
VITAL_PATTERNS = {
    "hr":       [r"\bHeart Rate\b"],
    "rr":       [r"\bRespiratory Rate\b"],
    "spo2":     [r"\bSpO2\b", r"O2 Saturation"],
    "temp":     [r"Temperature"],
    "sbp":      [r"Blood Pressure systolic"],
    "dbp":      [r"Blood Pressure diastolic"],
    "map":      [r"Blood Pressure mean", r"\bMean BP\b", r"\bMAP\b"],
    "fio2":     [r"\bFiO2\b", r"Inspired O2 Fraction"],
    "gcs_eye":  [r"GCS.*Eye"],
    "gcs_motor":[r"GCS.*Motor"],
    "gcs_verbal":[r"GCS.*Verbal"],
}
LAB_PATTERNS = {
    "lactate":    [r"\bLactate\b"],
    "creatinine": [r"\bCreatinine\b"],
    "bilirubin":  [r"\bBilirubin\b.*\bTotal\b", r"\bTotal Bilirubin\b"],
    "wbc":        [r"\bWBC\b", r"White Blood Cells?"],
    "ph":         [r"\bpH\b"],
    "pao2":       [r"\bpO2\b", r"\bPaO2\b", r"pO2, Arterial"],
    "platelet":   [r"\bPlatelet\b", r"\bPlatelets\b"],
}
# v2.1 F9: pH and pO2 come from ARTERIAL chartevents items (Harutyunyan 2019
# itemid_to_variable_map: 223830 "PH (Arterial)", 220224 "Arterial O2 pressure"),
# matching eICU lab pH (blood gas) / paO2 (arterial). labevents 50820/50821 mix
# arterial and venous samples, so the labevents ph/pao2 channels are RETIRED:
# their candidates are still listed (decision exclude, reason LAB_RETIRED_REASON).
# The venous patterns are only there so venous items show up as "exclude: venous".
CHART_LAB_PATTERNS = {
    "ph":   [r"\bPH \(Arterial\)", r"\bPH \(Venous\)"],
    "pao2": [r"Arterial O2 pressure", r"Venous O2 Pressure"],
}
CHART_LAB_VENOUS_RE = re.compile(r"venous", re.IGNORECASE)
LAB_RETIRED = ("ph", "pao2")
LAB_RETIRED_REASON = "replaced by arterial chartevents item (F9)"
LAB_CHANNELS = tuple(v for v in LAB_PATTERNS if v not in LAB_RETIRED)
# Vital labels that are alarm limits / device settings, not measurements.
VITAL_EXCLUDE_RE = re.compile(r"Alarm|Limit|Desat|\(Set\)", re.IGNORECASE)
# Kept by default but flagged for a human decision.
VITAL_REVIEW_LABEL_RE = re.compile(
    r"Respiratory Rate \((spontaneous|Total)\)|Arterial O2 Saturation", re.IGNORECASE)
FIO2_PRIMARY_LABELS = {"inspired o2 fraction"}
NUMERIC_PARAM_TYPES = {"numeric", "numeric with tag"}


def _s(x) -> str:
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else str(x)


def _first_match(label: str, patterns: Dict[str, List[str]]):
    """(var, matched_patterns) of the first channel whose patterns match label
    (dict order = old setdefault order), plus every other matching channel."""
    hits = [(v, [p for p in pats if re.search(p, label, flags=re.IGNORECASE)])
            for v, pats in patterns.items()]
    hits = [(v, ps) for v, ps in hits if ps]
    if not hits:
        return None, [], []
    return hits[0][0], hits[0][1], [v for v, _ in hits[1:]]


def _vital_decision(var: str, label: str, matched: List[str], param_type: str) -> dict:
    if VITAL_EXCLUDE_RE.search(label):
        return {"decision": "exclude", "reason": "alarm/limit/setting label"}
    out = {"decision": "keep"}
    why = []
    if VITAL_REVIEW_LABEL_RE.search(label):
        why.append("respiratory-rate variant / arterial saturation")
    if var == "map" and matched == [r"\bMAP\b"]:
        why.append(r"matched only by \bMAP\b")
    if var == "fio2" and label.strip().lower() not in FIO2_PRIMARY_LABELS:
        why.append("FiO2 variant")
    if var == "temp" and param_type and param_type.strip().lower() not in NUMERIC_PARAM_TYPES:
        why.append(f"temperature item without valuenum (param_type={param_type})")
    if why:
        out.update(review=True, review_reason="; ".join(why))
    return out


# Every labevents channel is a BLOOD measurement (eICU uses exact blood-test names):
# d_labitems.fluid must equal "Blood" (case-insensitive, surrounding spaces
# ignored). Urine / ascites / pleural / other-fluid items are excluded with the
# fluid as the reason. pH / pO2 are arterial chartevents items (F9, CHART_LAB_PATTERNS).
LAB_FLUID = "blood"


def _lab_decision(var: str, label: str, fluid: str) -> dict:
    if var in LAB_RETIRED:
        return {"decision": "exclude", "reason": LAB_RETIRED_REASON}
    if str(fluid).strip().lower() != LAB_FLUID:
        return {"decision": "exclude", "reason": f"fluid={fluid}"}
    return {"decision": "keep"}


def _chart_lab_decision(var: str, label: str) -> dict:
    if CHART_LAB_VENOUS_RE.search(label):
        return {"decision": "exclude", "reason": "venous"}
    return {"decision": "keep"}


def build_itemid_candidates(ditems: pd.DataFrame, dlab: pd.DataFrame) -> dict:
    """Every regex candidate (keep AND exclude, with reasons) — the review sheet.
    Groups: vitals + chart_labs (chartevents, d_items) and labs (labevents,
    d_labitems; the retired ph/pao2 keys hold their excluded candidates)."""
    out = {"vitals": {v: [] for v in VITAL_PATTERNS},
           "chart_labs": {v: [] for v in CHART_LAB_PATTERNS},
           "labs": {v: [] for v in LAB_PATTERNS}}
    di = ditems.copy()
    if "linksto" in di.columns:
        di = di[di["linksto"].astype(str).eq("chartevents")]
    for r in di.itertuples(index=False):
        label = str(r.label)
        var, matched, also = _first_match(label, VITAL_PATTERNS)
        if var is None:
            continue
        ptype = _s(getattr(r, "param_type", ""))
        e = {"itemid": int(r.itemid), "label": label,
             "category": _s(getattr(r, "category", "")),
             "unitname": _s(getattr(r, "unitname", "")), "param_type": ptype,
             "matched": matched}
        if also:
            e["also_matches"] = also
        e.update(_vital_decision(var, label, matched, ptype))
        out["vitals"][var].append(e)
    for r in di.itertuples(index=False):           # v2.1 F9: arterial blood gases
        label = str(r.label)
        var, matched, also = _first_match(label, CHART_LAB_PATTERNS)
        if var is None:
            continue
        e = {"itemid": int(r.itemid), "label": label,
             "category": _s(getattr(r, "category", "")),
             "unitname": _s(getattr(r, "unitname", "")),
             "param_type": _s(getattr(r, "param_type", "")), "matched": matched}
        if also:
            e["also_matches"] = also
        e.update(_chart_lab_decision(var, label))
        out["chart_labs"][var].append(e)
    if "fluid" not in dlab.columns:
        raise ValueError("d_labitems has no 'fluid' column — cannot apply the lab specimen rule")
    for r in dlab.itertuples(index=False):
        label = str(r.label)
        var, matched, also = _first_match(label, LAB_PATTERNS)
        if var is None:
            continue
        e = {"itemid": int(r.itemid), "label": label, "fluid": _s(r.fluid),
             "category": _s(getattr(r, "category", "")), "matched": matched}
        if also:
            e["also_matches"] = also
        e.update(_lab_decision(var, label, _s(r.fluid)))
        out["labs"][var].append(e)
    for grp in out.values():
        for v in grp:
            grp[v].sort(key=lambda e: e["itemid"])
    return out


class _ValueSampler:
    """Exact row counts + a uniform sample (<= cap values per itemid, random-key
    reservoir) for the median / 1% / 99% quantiles of valuenum."""

    def __init__(self, cap: int = 200_000, seed: int = 0):
        self.cap, self.rng = int(cap), np.random.default_rng(seed)
        self.n_rows, self.n_num, self.keys, self.vals = {}, {}, {}, {}

    def add(self, itemid: np.ndarray, value: np.ndarray):
        for it, n in zip(*np.unique(itemid, return_counts=True)):
            self.n_rows[int(it)] = self.n_rows.get(int(it), 0) + int(n)
        ok = np.isfinite(value)
        itemid, value = itemid[ok], value[ok]
        if not len(itemid):
            return
        key = self.rng.random(len(itemid))
        order = np.argsort(itemid, kind="stable")
        itemid, value, key = itemid[order], value[order], key[order]
        uniq, start = np.unique(itemid, return_index=True)
        for it, a, b in zip(uniq, start, np.r_[start[1:], len(itemid)]):
            it = int(it)
            self.n_num[it] = self.n_num.get(it, 0) + int(b - a)
            k = np.r_[self.keys.get(it, np.empty(0)), key[a:b]]
            v = np.r_[self.vals.get(it, np.empty(0, np.float32)), value[a:b].astype(np.float32)]
            if len(k) > self.cap:
                sel = np.argpartition(k, self.cap)[:self.cap]
                k, v = k[sel], v[sel]
            self.keys[it], self.vals[it] = k, v

    def summary(self, itemid: int) -> dict:
        v = self.vals.get(itemid)
        out = {"n_rows": self.n_rows.get(itemid, 0), "n_valuenum": self.n_num.get(itemid, 0)}
        if v is not None and len(v):
            q = np.quantile(v.astype(np.float64), [0.01, 0.5, 0.99])
            out.update(p01=float(q[0]), median=float(q[1]), p99=float(q[2]),
                       quantiles_from=f"uniform sample of {len(v):,}" if out["n_valuenum"] > len(v) else "all values")
        return out


def _scan_counts(path: str, itemids: Set[int], chunksize: int) -> _ValueSampler:
    smp = _ValueSampler()
    n = 0
    for ch in pd.read_csv(path, usecols=["itemid", "valuenum"], chunksize=chunksize, low_memory=False):
        it = pd.to_numeric(ch["itemid"], errors="coerce")
        keep = it.isin(itemids).to_numpy()
        if keep.any():
            smp.add(it[keep].astype(np.int64).to_numpy(),
                    pd.to_numeric(ch["valuenum"], errors="coerce")[keep].to_numpy(np.float64))
        n += len(ch)
        print(f"    [counts] {os.path.basename(path)}: {n:,} rows scanned", end="\r", flush=True)
    print()
    return smp


def _print_candidate_table(cand: dict):
    for grp in ("vitals", "chart_labs", "labs"):
        print(f"\n=== {grp} candidates (decision | review | itemid | label | detail) ===")
        for var, items in cand[grp].items():
            print(f"  [{var}]" + ("  (NO CANDIDATES)" if not items else ""))
            for e in items:
                det = e.get("fluid", e.get("unitname", ""))
                if "n_rows" in e:
                    det += f" | n={e['n_rows']:,} med={e.get('median', float('nan')):.4g} " \
                           f"p01={e.get('p01', float('nan')):.4g} p99={e.get('p99', float('nan')):.4g}"
                why = e.get("reason") or e.get("review_reason") or ""
                print(f"    {e['decision']:7s} {'REVIEW' if e.get('review') else '      '} "
                      f"{e['itemid']:>7d}  {e['label'][:48]:48s} {det} {('— ' + why) if why else ''}")


def dump_itemid_map(P: dict, out_json: str, *, with_counts: bool = False,
                    chunksize: int = 2_000_000) -> dict:
    """Write the candidate review sheet. NEVER used directly for a build: a human
    resolves every review flag and saves the confirmed copy (see module header)."""
    ditems = pd.read_csv(P["D_ITEMS_PATH"], low_memory=False)
    dlab = pd.read_csv(P["D_LABITEMS_PATH"], low_memory=False)
    cand = build_itemid_candidates(ditems, dlab)
    if with_counts:
        print("[dump_counts] scanning chartevents + labevents — this takes a long time")
        for grps, path in ((("vitals", "chart_labs"), P["CHARTEVENTS_PATH"]),
                           (("labs",), P["LABEVENTS_PATH"])):
            ids = {e["itemid"] for g in grps for items in cand[g].values() for e in items}
            smp = _scan_counts(path, ids, chunksize)
            for g in grps:
                for items in cand[g].values():
                    for e in items:
                        e.update(smp.summary(e["itemid"]))
    cand["_about"] = {
        "status": "CANDIDATES — not a confirmed map",
        "how_to_confirm": "check every entry (esp. review: true), set decision keep/exclude, "
                          "delete the review flags (or set them to false), save as "
                          "itemid_map_mimic4.json and commit it",
        "d_items": os.path.basename(P["D_ITEMS_PATH"]),
        "d_labitems": os.path.basename(P["D_LABITEMS_PATH"]),
        "with_counts": bool(with_counts),
    }
    with open(out_json, "w") as f:
        json.dump(cand, f, indent=2)
    _print_candidate_table(cand)
    n_rev = sum(bool(e.get("review")) for g in ("vitals", "chart_labs", "labs")
                for it in cand[g].values() for e in it)
    print(f"\n[dump] {out_json}: {n_rev} entr{'y' if n_rev == 1 else 'ies'} flagged review: true")
    return cand


def load_itemid_map(path: str) -> dict:
    """Load a CONFIRMED map. Fails on: missing file, a missing group (vitals,
    chart_labs, labs), unresolved review flags, an itemid kept for two channels
    (also across vitals/chart_labs, which share chartevents), a channel with no
    kept itemid, or a kept itemid under a retired labevents channel (ph/pao2)."""
    if not path:
        raise ValueError("--itemid_map is required (create candidates with --dump_itemid_map)")
    if not os.path.exists(path):
        raise FileNotFoundError(f"itemid map {path} not found — run --dump_itemid_map first, "
                                "review the candidates and save the confirmed file")
    raw = open(path, "rb").read()
    m = json.loads(raw)
    res = {"sha256": hashlib.sha256(raw).hexdigest(),
           "channels": {"vitals": {}, "chart_labs": {}, "labs": {}},
           "itemid_to_vital": {}, "itemid_to_chart_lab": {}, "itemid_to_lab": {},
           "source_table": {}}
    unresolved, dup = [], []
    for grp in ("vitals", "chart_labs", "labs"):
        if grp not in m:
            hint = (" — maps made before v2.1 F9 lack it: re-run --dump_itemid_map"
                    if grp == "chart_labs" else "")
            raise ValueError(f"{path}: missing top-level key '{grp}'{hint}")
    for var in LAB_RETIRED:
        kept = [e["itemid"] for e in m["labs"].get(var, []) if e.get("decision") == "keep"]
        if kept:
            raise ValueError(f"{path}: labs.{var} keeps {kept} — {var} now comes from the "
                             "arterial chartevents item (chart_labs, v2.1 F9); set exclude")
    for grp, channels, dst, prefix, table in (
            ("vitals", tuple(VITAL_PATTERNS), "itemid_to_vital", "vs_", "chartevents"),
            ("chart_labs", tuple(CHART_LAB_PATTERNS), "itemid_to_chart_lab", "lb_", "chartevents"),
            ("labs", LAB_CHANNELS, "itemid_to_lab", "lb_", "labevents")):
        for var in channels:
            items = m[grp].get(var, [])
            kept = []
            for e in items:
                if e.get("review"):
                    unresolved.append(f"{grp}.{var}:{e['itemid']}")
                if e.get("decision") not in ("keep", "exclude"):
                    raise ValueError(f"{path}: {grp}.{var}:{e.get('itemid')} has decision "
                                     f"{e.get('decision')!r} (must be keep/exclude)")
                if e["decision"] == "keep":
                    it = int(e["itemid"])
                    if it in res[dst]:
                        dup.append(f"{it} ({res[dst][it]} & {var})")
                    res[dst][it] = var
                    kept.append(it)
            if not kept:
                raise ValueError(f"{path}: channel {grp}.{var} has no kept itemid")
            res["channels"][grp][var] = sorted(kept)
            res["source_table"][f"{prefix}{var}"] = table
    if unresolved:
        raise ValueError(f"{path}: {len(unresolved)} unresolved review flag(s) "
                         f"(e.g. {unresolved[:5]}) — decide keep/exclude and clear 'review'")
    both = sorted(set(res["itemid_to_vital"]) & set(res["itemid_to_chart_lab"]))
    dup += [f"{it} (vitals.{res['itemid_to_vital'][it]} & chart_labs.{res['itemid_to_chart_lab'][it]})"
            for it in both]
    if dup:
        raise ValueError(f"{path}: itemid kept for two channels: {dup[:5]}")
    return res


# ============================================================
# 7) Main pipeline
# ============================================================
def main(cfg: CFG):
    P = _paths(cfg)
    imap = load_itemid_map(cfg.itemid_map)       # fails fast, before the long build
    print(f"[0] itemid map: {cfg.itemid_map} (sha256 {imap['sha256'][:12]}) | "
          + " | ".join(" ".join(f"{k}={len(v)}" for k, v in sorted(imap["channels"][g].items()))
                       for g in ("vitals", "chart_labs", "labs")))

    df3 = build_df3_from_cohort(cfg, P)
    print("[1] df3 built:", df3.shape)
    if cfg.debug:
        debug_death_and_label(df3, cfg, tag="after df3")

    df3 = add_static_features(df3, P)
    print("[2] +static:", df3.shape)

    df3 = add_measurements(df3, cfg, P, imap)     # [3] vitals + GCS, [4] labs

    # ── ICU elapsed time as structured covariate (u pathway) ──
    df3["u__hours_since_admit"] = df3["grid"].astype(np.float32) * float(cfg.grid_hours)
    print(f"[5] +u__hours_since_admit (0 ~ {df3['u__hours_since_admit'].max():.0f}h):", df3.shape)

    if cfg.debug:
        debug_death_and_label(df3, cfg, tag="final df3")

    drop_cols = [
        "next_start_hr", "next_end_hr",
        "death_time_inhosp", "death_hr_inhosp", "death_hr_inhosp_orig",
        "death_hr_inhosp_full",
        "death_time", "death_hr", "hospital_expire_flag",
        # v2.2: post-hoc / outcome-adjacent and unused static columns must never
        # reach the feature table (they used to survive only because eICU lacks them)
        "los", "admittime", "dischtime", "edregtime", "edouttime", "ed_los_hours",
        "hosp_los_days", "discharge_location", "admission_type", "admission_location",
        "first_careunit", "last_careunit", "insurance", "language", "marital_status",
        "anchor_age", "anchor_year", "anchor_year_group", "outtime",
    ]
    df3 = df3.drop(columns=[c for c in drop_cols if c in df3.columns], errors="ignore")

    df3.to_parquet(cfg.out_path, index=False)
    print(f"[SAVE] {cfg.out_path}  ({len(df3):,} rows, {df3['stay_id'].nunique():,} stays)")

    write_dataset_meta(
        df3, cfg,
        out_path=cfg.out_path,
        source="MIMIC-IV-3.1",
        label_definition=(
            "y_death_nextgrid = 1 iff death_hr_inhosp is in [next_start_hr, next_end_hr). "
            "death_hr_inhosp is derived from admissions.deathtime; "
            "scope='in_hospital' (Harutyunyan-original, includes post-ICU in-hospital deaths)."
        ),
        cohort={
            "min_age": int(cfg.min_age),
            "min_los_hours": float(cfg.min_los_hours),
            "min_grid_offset_hours": float(cfg.min_grid_offset_hours),
            "convention": "Harutyunyan 2019 (Sci Data) — adult-only, "
                          "single-stay hadm, no ICU transfers; input time series "
                          "kept from ICU admission (hour 0), with the death label "
                          "masked (mask_death_valid_aligned=0) on rows whose "
                          "prediction-window start (next_start_hr) < "
                          "min_grid_offset_hours after admission",
        },
        note="NO-LOCF; NO-carry-forward; observations only (no treatment features); "
             "cohort-based grid (no SOFA); Harutyunyan-style cohort definition",
        extra={"itemid_map": {"path": cfg.itemid_map, "sha256": imap["sha256"],
                              "channels": imap["channels"],
                              "source_table": imap["source_table"]}},
    )

    return df3


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Build model_data from MIMIC-IV.")
    parser.add_argument("--mimic_iv_dir", type=str, default="mimiciv/3.1")
    parser.add_argument("--out_path", type=str, default="model_data_mimic4.parquet")
    parser.add_argument("--chunksize", type=int, default=2_000_000)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--itemid_map", type=str, default=None,
                        help="CONFIRMED itemid map JSON (required for a build; "
                             "create candidates first with --dump_itemid_map)")
    parser.add_argument("--dump_itemid_map", type=str, default=None, metavar="OUT.json",
                        help="write every regex candidate itemid (keep/exclude + reason) "
                             "to OUT.json, print a table, and exit (reads d_items/d_labitems only)")
    parser.add_argument("--dump_counts", action="store_true",
                        help="with --dump_itemid_map: also scan chartevents/labevents "
                             "(SLOW — full pass over both files) for per-itemid row counts "
                             "and valuenum median / 1% / 99%")
    args = parser.parse_args(argv)
    if args.dump_counts and not args.dump_itemid_map:
        parser.error("--dump_counts requires --dump_itemid_map")
    if not args.dump_itemid_map and not args.itemid_map:
        parser.error("--itemid_map is required for a build. Create candidates with "
                     "--dump_itemid_map OUT.json, review them, and save the confirmed "
                     "file (e.g. itemid_map_mimic4.json).")
    return args


if __name__ == "__main__":
    args = parse_args()
    if args.dump_itemid_map:
        dump_itemid_map(_paths(CFG(mimic_iv_dir=args.mimic_iv_dir)), args.dump_itemid_map,
                        with_counts=args.dump_counts, chunksize=args.chunksize)
        sys.exit(0)
    # Cohort parameters (grid_hours=1, horizon_hours=24, min_age=18,
    # min_los_hours=4.0, min_grid_offset_hours=4.0) are fixed by the CFG defaults
    # to the paper's Harutyunyan-style cohort definition.
    cfg = CFG(
        mimic_iv_dir=args.mimic_iv_dir,
        out_path=args.out_path,
        chunksize=args.chunksize,
        debug=(not args.quiet),
        itemid_map=args.itemid_map,
    )
    _ = main(cfg)

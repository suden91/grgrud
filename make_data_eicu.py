"""
make_data_eicu.py — eICU-CRD → model_data_eicu.parquet
=========================================================
Builds an hourly-grid dataset from eICU-CRD with identical column naming
to make_data_mimic4.py, enabling direct use with load_fold_bundle_v12().

Output columns (matching MIMIC-IV pipeline):
  ID:      stay_id, grid
  Labels:  y_death_nextgrid, mask_death_valid_aligned, time_mask
  Vitals:  vs_{name}_last, vs_{name}_obs, vs_{name}_missing
  Labs:    lb_{name}_last, lb_{name}_obs, lb_{name}_missing
  Static:  age, gender, ethnicity, hospitalid, icu_los_hours

Usage:
    python make_data_eicu.py --eicu_dir eicu-crd/2.0 \
                             --out_path model_data_eicu.parquet

Notes
-----
* eICU uses minute-offsets from ICU admission for all timestamps.
* grid = offset_minutes // 60 for a 1-hour grid.
* Cohort definition follows Harutyunyan 2019 (Sci Data) as closely as
  possible given eICU's schema:
    - adults only (age ≥ cfg.min_age)
    - exclude any hospital admission with multiple ICU stays
      (patienthealthsystemstayid with more than one patientunitstayid);
      this naturally subsumes the "ICU transfer" exclusion in eICU,
      where transfers between ICU units are represented as separate
      patientunitstayid rows under one patienthealthsystemstayid.
    - LOS < cfg.min_los_hours → drop stay (default 4h)
    - next_start_hr ((grid + 1) * GH) < cfg.min_grid_offset_hours → mask the label
      (mask_death_valid_aligned=0), NOT drop the row (default 4h). The original
      benchmark restricts only prediction times; the input series is used from
      ICU admission (hour 0), so these early rows are kept as encoder input.
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from dataset_meta import write_dataset_meta


# ============================================================
# Config
# ============================================================
@dataclass
class CFG:
    eicu_dir: str = "eicu-crd/2.0"
    out_path: str = "model_data_eicu.parquet"

    grid_hours: int = 1
    horizon_hours: int = 24

    # Cohort filters (Harutyunyan 2019, Sci Data)
    min_age: int = 18
    min_los_hours: float = 4.0
    min_grid_offset_hours: float = 4.0
    chunksize: int = 2_000_000
    debug: bool = True


# ============================================================
# Paths
# ============================================================
def _resolve(eicu_dir: str, table: str) -> str:
    for ext in (".csv.gz", ".csv", ".parquet"):
        p = os.path.join(eicu_dir, f"{table}{ext}")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Cannot find {table}[.csv.gz|.csv|.parquet] in {eicu_dir}")


def _read(path: str, **kw) -> pd.DataFrame:
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path, low_memory=False, **kw)


# ============================================================
# 1) Cohort + Grid + Death Label
# ============================================================
def build_cohort_grid(cfg: CFG) -> pd.DataFrame:
    """Build (stay_id, grid) skeleton with in-hospital death labels."""
    path = _resolve(cfg.eicu_dir, "patient")
    pat = _read(path, usecols=[
        "patientunitstayid", "patienthealthsystemstayid",
        "age", "gender", "ethnicity",
        "unitdischargeoffset", "unitdischargestatus",
        "hospitaldischargeoffset", "hospitaldischargestatus",
        "uniquepid", "unitvisitnumber",
        "hospitalid",
    ])

    pat = pat.rename(columns={"patientunitstayid": "stay_id"})

    pat["age"] = pat["age"].astype(str).str.strip()
    pat.loc[pat["age"].str.contains(">", na=False), "age"] = "90"
    pat["age"] = pd.to_numeric(pat["age"], errors="coerce").clip(upper=90.0)   # v2.2: column name 'age' (= MIMIC age at ICU admission)

    pat["icu_los_hours"] = pat["unitdischargeoffset"] / 60.0
    pat["hosp_los_hours"] = pd.to_numeric(
        pat["hospitaldischargeoffset"], errors="coerce"
    ) / 60.0

    pat["icu_expired"] = (
        pat["unitdischargestatus"].astype(str).str.strip().str.lower() == "expired"
    )
    pat["hosp_expired"] = (
        pat["hospitaldischargestatus"].astype(str).str.strip().str.lower() == "expired"
    )

    hosp_hr = pat["hosp_los_hours"]
    valid_hosp = hosp_hr.notna() & (hosp_hr > 0)
    # v2.2: in-hospital death = ICU death OR hospital death (a unit "Expired" with a
    # non-"Expired" hospital status is a recording inconsistency, not a survivor).
    # Death time: the ICU discharge offset for ICU deaths (the hospital discharge
    # offset can lag the actual death by administrative processing), else the
    # hospital discharge offset.
    expired = pat["icu_expired"].values | pat["hosp_expired"].values
    death_hr = np.where(
        expired,
        np.where(pat["icu_expired"].values, pat["icu_los_hours"].values,
                 np.where(valid_hosp.values, hosp_hr.values, pat["icu_los_hours"].values)),
        np.nan,
    )
    pat["death_hr"] = death_hr
    if cfg.debug:
        n_inhosp = int(expired.sum())
        n_icu = int(pat["icu_expired"].sum())
        n_mis = int((pat["icu_expired"] & ~pat["hosp_expired"]).sum())
        print(
            f"  [LABEL] scope=in_hospital (Harutyunyan): "
            f"{n_inhosp:,} in-hospital deaths "
            f"(of which {n_icu:,} died in the ICU; {n_mis:,} unit-Expired without hospital-Expired)"
        )

    # Cohort filters (Harutyunyan 2019)
    n0 = len(pat)
    pat = pat[pat["age"].notna() & (pat["age"] >= cfg.min_age)].copy()
    if cfg.debug:
        print(f"  [FILTER] age >= {cfg.min_age}: {n0} -> {len(pat)}")

    n0 = len(pat)
    cnt = pat.groupby("patienthealthsystemstayid")["stay_id"].nunique()
    keep_hospadm = set(cnt.index[cnt == 1].tolist())
    pat = pat[pat["patienthealthsystemstayid"].isin(keep_hospadm)].copy()
    if cfg.debug:
        print(
            "  [FILTER] drop multi-stay hospital admissions "
            "(patienthealthsystemstayid w/ >1 stays): "
            f"{n0} -> {len(pat)}"
        )

    n0 = len(pat)
    pat = pat[pat["icu_los_hours"] >= float(cfg.min_los_hours)].copy()
    if cfg.debug:
        print(f"  [FILTER] LOS >= {cfg.min_los_hours}h: {n0} -> {len(pat)}")

    GH = int(cfg.grid_hours)
    # Vectorised: per-stay grid 0..floor(LOS/GH) (= max_grid+1 rows). A stay with max_grid==0 keeps 1 row.
    n_grid = (pat["icu_los_hours"].to_numpy() // GH).astype(np.int64) + 1
    df = pat[["stay_id"]].reset_index(drop=True)
    df = df.loc[df.index.repeat(n_grid)].reset_index(drop=True)
    df["grid"] = df.groupby("stay_id", sort=False).cumcount()
    df["stay_id"] = df["stay_id"].astype(np.int64)
    df["grid"] = df["grid"].astype(np.int32)

    static = pat[["stay_id", "age", "gender", "ethnicity",
                  "icu_los_hours", "death_hr", "hospitalid"]].copy()
    static["stay_id"] = static["stay_id"].astype(np.int64)
    df = df.merge(static, on="stay_id", how="left")

    H = int(cfg.horizon_hours)
    df["next_start_hr"] = (df["grid"] + 1) * GH
    df["next_end_hr"] = df["next_start_hr"] + H

    df["y_death_nextgrid"] = (
        df["death_hr"].notna()
        & (df["death_hr"] >= df["next_start_hr"])
        & (df["death_hr"] < df["next_end_hr"])
    ).astype("int8")

    df = df[df["icu_los_hours"] >= df["next_start_hr"]].copy()
    df = df[df["death_hr"].isna() | (df["death_hr"] >= df["next_start_hr"])].copy()

    min_off = float(cfg.min_grid_offset_hours)
    df["mask_death_valid_aligned"] = (df["next_start_hr"] >= min_off).astype(np.int8)
    df["time_mask"] = np.int8(1)
    if cfg.debug:
        n_valid = int(df["mask_death_valid_aligned"].sum())
        print(f"  [FILTER] grid-offset mask (label valid when next_start_hr >= {min_off}h): "
              f"{len(df):,} rows kept, {n_valid:,} with valid label")
    df["u__hours_since_admit"] = (df["grid"] * GH).astype(np.float32)

    df = df.sort_values(["stay_id", "grid"]).reset_index(drop=True)

    if cfg.debug:
        n_stays = df["stay_id"].nunique()
        n_pos = int(df.groupby("stay_id")["y_death_nextgrid"].max().sum())
        print(f"  [GRID] {len(df):,} rows, {n_stays:,} stays, "
              f"{n_pos:,} positive ({100*n_pos/n_stays:.2f}%)")

    return df


# ============================================================
# 2) Vitals# ============================================================
# Plausible ranges (same as MIMIC-IV pipeline)
VITAL_RANGES = {
    "hr":   (0, 300),   "rr":   (0, 120),  "spo2": (0, 100),
    "temp": (25, 45),   "sbp":  (0, 300),  "dbp":  (0, 200),
    "map":  (0, 250),   "fio2": (0.1, 1.0),
    "gcs_eye": (1, 4),  "gcs_motor": (1, 6), "gcs_verbal": (1, 5),
}


def _add_vital_cols(df: pd.DataFrame, obs: pd.DataFrame, name: str):
    """Merge a (stay_id, grid, value) observation frame into df as vs_{name}_last/obs/missing."""
    if obs.empty:
        df[f"vs_{name}_last"] = np.nan
        df[f"vs_{name}_obs"] = np.int8(0)
        df[f"vs_{name}_missing"] = np.int8(1)
        return df

    obs = obs.rename(columns={"value": f"vs_{name}_last"})
    obs[f"vs_{name}_obs"] = np.int8(1)
    df = df.merge(obs[["stay_id", "grid", f"vs_{name}_last", f"vs_{name}_obs"]],
                  on=["stay_id", "grid"], how="left")
    df[f"vs_{name}_obs"] = df[f"vs_{name}_obs"].fillna(0).astype("int8")
    df[f"vs_{name}_missing"] = (df[f"vs_{name}_last"].isna()).astype("int8")
    return df


def _grid_last(records: pd.DataFrame, GH: int) -> pd.DataFrame:
    """Given (stay_id, offset_minutes, value), compute grid and take last per grid."""
    if records.empty:
        return pd.DataFrame(columns=["stay_id", "grid", "value"])
    records = records.copy()
    records["grid"] = (records["offset"] // (GH * 60)).astype(int)
    # v2.2: deterministic — latest offset wins; ties broken by the larger value
    # (stable sort; mirrors make_data_mimic4.py's (charttime, itemid, value) rule).
    records = records.sort_values(["offset", "value"], kind="stable")
    return records.groupby(["stay_id", "grid"], as_index=False).tail(1)[["stay_id", "grid", "value"]]


def _apply_range(records: pd.DataFrame, lo: float, hi: float) -> pd.DataFrame:
    return records[(records["value"] >= lo) & (records["value"] <= hi)].copy()


def add_vitals(df: pd.DataFrame, cfg: CFG) -> pd.DataFrame:
    """Add 11 vital sign channels from eICU tables."""
    GH = int(cfg.grid_hours)
    stay_set = set(df["stay_id"].unique())

    # ── vitalPeriodic: HR, RR, SpO2, Temp, invasive BP ──
    vp_path = _resolve(cfg.eicu_dir, "vitalPeriodic")
    vp_cols = {
        "heartrate": "hr", "respiration": "rr", "sao2": "spo2",
        "temperature": "temp",
        "systemicsystolic": "sbp_inv", "systemicdiastolic": "dbp_inv",
        "systemicmean": "map_inv",
    }
    vp_data = {v: [] for v in vp_cols.values()}

    for ch in pd.read_csv(vp_path, usecols=["patientunitstayid", "observationoffset"] + list(vp_cols.keys()),
                          chunksize=cfg.chunksize, low_memory=False):
        ch = ch.rename(columns={"patientunitstayid": "stay_id", "observationoffset": "offset"})
        ch = ch[ch["stay_id"].isin(stay_set) & (ch["offset"] >= 0)].copy()
        if ch.empty:
            continue
        for src_col, name in vp_cols.items():
            vals = ch[["stay_id", "offset", src_col]].rename(columns={src_col: "value"}).dropna(subset=["value"])
            vals["value"] = pd.to_numeric(vals["value"], errors="coerce")
            vals = vals.dropna(subset=["value"])
            if not vals.empty:
                vp_data[name].append(vals)

    vp_merged = {k: pd.concat(v, ignore_index=True) if v else pd.DataFrame(columns=["stay_id","offset","value"])
                 for k, v in vp_data.items()}

    # ── vitalAperiodic: noninvasive BP ──
    va_path = _resolve(cfg.eicu_dir, "vitalAperiodic")
    va_cols = {
        "noninvasivesystolic": "sbp_ni", "noninvasivediastolic": "dbp_ni",
        "noninvasivemean": "map_ni",
    }
    va_data = {v: [] for v in va_cols.values()}
    for ch in pd.read_csv(va_path, usecols=["patientunitstayid", "observationoffset"] + list(va_cols.keys()),
                          chunksize=cfg.chunksize, low_memory=False):
        ch = ch.rename(columns={"patientunitstayid": "stay_id", "observationoffset": "offset"})
        ch = ch[ch["stay_id"].isin(stay_set) & (ch["offset"] >= 0)].copy()
        if ch.empty:
            continue
        for src_col, name in va_cols.items():
            vals = ch[["stay_id", "offset", src_col]].rename(columns={src_col: "value"}).dropna(subset=["value"])
            vals["value"] = pd.to_numeric(vals["value"], errors="coerce")
            vals = vals.dropna(subset=["value"])
            if not vals.empty:
                va_data[name].append(vals)

    va_merged = {k: pd.concat(v, ignore_index=True) if v else pd.DataFrame(columns=["stay_id","offset","value"])
                 for k, v in va_data.items()}

    # ── BP: invasive preferred, noninvasive fallback ──
    for bp_name in ["sbp", "dbp", "map"]:
        # v2.2: plausible-range filter BEFORE the grid aggregation (as in MIMIC-IV)
        inv = _apply_range(vp_merged[f"{bp_name}_inv"], *VITAL_RANGES[bp_name])
        ni = _apply_range(va_merged[f"{bp_name}_ni"], *VITAL_RANGES[bp_name])
        inv_g = _grid_last(inv, GH)
        ni_g = _grid_last(ni, GH)
        # Merge: prefer invasive
        merged = inv_g.copy() if not inv_g.empty else pd.DataFrame(columns=["stay_id","grid","value"])
        if not ni_g.empty:
            # Only fill where invasive is missing
            ni_g = ni_g.rename(columns={"value": "value_ni"})
            if merged.empty:
                merged = ni_g.rename(columns={"value_ni": "value"})
            else:
                merged = merged.merge(ni_g, on=["stay_id", "grid"], how="outer")
                merged["value"] = merged["value"].fillna(merged.get("value_ni"))
                merged = merged.drop(columns=["value_ni"], errors="ignore")
        df = _add_vital_cols(df, merged, bp_name)

    # ── HR, RR, SpO2 from vitalPeriodic ──
    for name in ["hr", "rr", "spo2"]:
        obs = _grid_last(_apply_range(vp_merged[name], *VITAL_RANGES[name]), GH)   # v2.2: range first
        df = _add_vital_cols(df, obs, name)

    # ── Temperature: nurseCharting (C and F) + vitalPeriodic fallback ──
    nc_path = _resolve(cfg.eicu_dir, "nurseCharting")
    temp_parts = []
    for ch in pd.read_csv(nc_path, usecols=["patientunitstayid", "nursingchartoffset",
                          "nursingchartcelltypevalname", "nursingchartvalue"],
                          chunksize=cfg.chunksize, low_memory=False):
        ch = ch.rename(columns={"patientunitstayid": "stay_id", "nursingchartoffset": "offset"})
        ch = ch[ch["stay_id"].isin(stay_set) & (ch["offset"] >= 0)].copy()
        if ch.empty:
            continue
        # Temperature (C)
        tc = ch[ch["nursingchartcelltypevalname"] == "Temperature (C)"].copy()
        tc["value"] = pd.to_numeric(tc["nursingchartvalue"], errors="coerce")
        # Temperature (F) → convert to C
        tf = ch[ch["nursingchartcelltypevalname"] == "Temperature (F)"].copy()
        tf["value"] = (pd.to_numeric(tf["nursingchartvalue"], errors="coerce") - 32) * 5 / 9
        temp_parts.append(tc[["stay_id", "offset", "value"]].dropna(subset=["value"]))
        temp_parts.append(tf[["stay_id", "offset", "value"]].dropna(subset=["value"]))

    # vitalPeriodic temp fallback (range filter catches F/C mix)
    vp_temp = vp_merged["temp"].copy()
    if not vp_temp.empty:
        temp_parts.append(vp_temp)

    all_temp = pd.concat(temp_parts, ignore_index=True) if temp_parts else pd.DataFrame(columns=["stay_id","offset","value"])
    all_temp = _apply_range(all_temp, *VITAL_RANGES["temp"])
    temp_grid = _grid_last(all_temp, GH)
    df = _add_vital_cols(df, temp_grid, "temp")

    # ── FiO2: respiratoryCharting ──
    rc_path = _resolve(cfg.eicu_dir, "respiratoryCharting")
    fio2_parts = []
    FIO2_LABELS = {"FiO2", "FIO2 (%)", "Set Fraction of Inspired Oxygen (FIO2)"}
    for ch in pd.read_csv(rc_path, usecols=["patientunitstayid", "respchartoffset",
                          "respchartvaluelabel", "respchartvalue"],
                          chunksize=cfg.chunksize, low_memory=False):
        ch = ch.rename(columns={"patientunitstayid": "stay_id", "respchartoffset": "offset"})
        ch = ch[ch["stay_id"].isin(stay_set) & (ch["offset"] >= 0)].copy()
        fio2 = ch[ch["respchartvaluelabel"].isin(FIO2_LABELS)].copy()
        fio2["value"] = pd.to_numeric(fio2["respchartvalue"], errors="coerce").astype(float)
        # Normalize: >1 → percentage, divide by 100
        fio2.loc[fio2["value"] > 1.0, "value"] = fio2.loc[fio2["value"] > 1.0, "value"] / 100.0
        fio2_parts.append(fio2[["stay_id", "offset", "value"]].dropna(subset=["value"]))

    all_fio2 = pd.concat(fio2_parts, ignore_index=True) if fio2_parts else pd.DataFrame(columns=["stay_id","offset","value"])
    all_fio2 = _apply_range(all_fio2, *VITAL_RANGES["fio2"])
    df = _add_vital_cols(df, _grid_last(all_fio2, GH), "fio2")

    # ── GCS: nurseCharting Eyes/Motor/Verbal + recorded total ──
    # Already read nurseCharting above, but GCS needs a separate pass since we
    # need different valnames. Re-scan.
    # v2.2: eICU hospitals that chart only the total ("GCS Total" under the
    # 'Glasgow coma score' label, or 'Score (Glasgow Coma Scale)'/'Value') used to be
    # dropped, which lowered the eICU GCS observation rate (0.16 vs 0.28 in MIMIC-IV).
    # The total is now: sum of the three components when ALL are observed in the
    # grid hour, else the recorded total in that hour. Partial sums are never used.
    GCS_MAP = {"Eyes": "gcs_eye", "Motor": "gcs_motor", "Verbal": "gcs_verbal"}
    GCS_TOTAL_LABEL = "Score (Glasgow Coma Scale)"
    gcs_data = {v: [] for v in GCS_MAP.values()}
    gcs_total_parts = []
    for ch in pd.read_csv(nc_path, usecols=["patientunitstayid", "nursingchartoffset",
                          "nursingchartcelltypevallabel", "nursingchartcelltypevalname",
                          "nursingchartvalue"],
                          chunksize=cfg.chunksize, low_memory=False):
        ch = ch.rename(columns={"patientunitstayid": "stay_id", "nursingchartoffset": "offset"})
        ch = ch[ch["stay_id"].isin(stay_set) & (ch["offset"] >= 0)].copy()
        if ch.empty:
            continue
        for label, name in GCS_MAP.items():
            sub = ch[ch["nursingchartcelltypevalname"] == label].copy()
            sub["value"] = pd.to_numeric(sub["nursingchartvalue"], errors="coerce")
            sub = sub[["stay_id", "offset", "value"]].dropna(subset=["value"])
            if not sub.empty:
                gcs_data[name].append(sub)
        tot = ch[(ch["nursingchartcelltypevalname"] == "GCS Total")
                 | (ch["nursingchartcelltypevallabel"] == GCS_TOTAL_LABEL)].copy()
        tot["value"] = pd.to_numeric(tot["nursingchartvalue"], errors="coerce")
        tot = tot[["stay_id", "offset", "value"]].dropna(subset=["value"])
        if not tot.empty:
            gcs_total_parts.append(tot)

    for name in GCS_MAP.values():
        parts = gcs_data[name]
        all_gcs = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["stay_id","offset","value"])
        all_gcs = _apply_range(all_gcs, *VITAL_RANGES[name])
        df = _add_vital_cols(df, _grid_last(all_gcs, GH), name)
    all_tot = (pd.concat(gcs_total_parts, ignore_index=True) if gcs_total_parts
               else pd.DataFrame(columns=["stay_id", "offset", "value"]))
    all_tot = _apply_range(all_tot, 3.0, 15.0)
    df = _add_vital_cols(df, _grid_last(all_tot, GH), "gcs_total_rec")

    # ── GCS aggregate (same rule as MIMIC-IV: all three components, else recorded total) ──
    gcs_parts = ["vs_gcs_eye_last", "vs_gcs_motor_last", "vs_gcs_verbal_last"]
    if all(c in df.columns for c in gcs_parts):
        gcs_vals = df[gcs_parts].apply(pd.to_numeric, errors="coerce")
        gcs_full = gcs_vals.notna().all(axis=1)
        tot_rec = pd.to_numeric(df["vs_gcs_total_rec_last"], errors="coerce")
        gcs_total = gcs_vals.sum(axis=1).where(gcs_full, tot_rec)
        gcs_any = gcs_total.notna()
        n_partial = int((gcs_vals.notna().any(axis=1) & ~gcs_full & tot_rec.isna()).sum())
        n_from_total = int((~gcs_full & tot_rec.notna()).sum())
        df["vs_gcs_last"] = gcs_total.astype("float32")
        df["vs_gcs_obs"] = gcs_any.astype("int8")
        df["vs_gcs_missing"] = (~gcs_any).astype("int8")
        drop_gcs = [c for c in df.columns if c.startswith("vs_gcs_eye")
                    or c.startswith("vs_gcs_motor") or c.startswith("vs_gcs_verbal")
                    or c.startswith("vs_gcs_total_rec")]
        df = df.drop(columns=drop_gcs)
        print(f"    GCS: {n_from_total:,} grids from the recorded total, "
              f"{n_partial:,} partial-component grids set to missing")

    if cfg.debug:
        vs_cols = [c for c in df.columns if c.endswith("_obs")]
        for c in vs_cols:
            print(f"    {c}: obs_rate={df[c].mean():.4f}")

    return df


# ============================================================
# 3) Labs
# ============================================================
LAB_RANGES = {
    "lactate": (0, 30), "creatinine": (0, 20), "bilirubin": (0, 60),
    "wbc": (0, 300), "ph": (6.5, 8.0), "pao2": (10, 700), "platelet": (1, 2500),
}

LAB_NAME_MAP = {
    # eICU labname → pipeline name
    "lactate":          "lactate",
    "creatinine":       "creatinine",
    "total bilirubin":  "bilirubin",
    "WBC x 1000":       "wbc",
    "pH":               "ph",
    "paO2":             "pao2",
    "platelets x 1000": "platelet",
}


def add_labs(df: pd.DataFrame, cfg: CFG) -> pd.DataFrame:
    """Add 7 lab channels from eICU lab table."""
    GH = int(cfg.grid_hours)
    stay_set = set(df["stay_id"].unique())
    lab_path = _resolve(cfg.eicu_dir, "lab")

    lab_data = {v: [] for v in LAB_NAME_MAP.values()}
    target_labnames = set(LAB_NAME_MAP.keys())

    for ch in pd.read_csv(lab_path, usecols=["patientunitstayid", "labresultoffset", "labname", "labresult"],
                          chunksize=cfg.chunksize, low_memory=False):
        ch = ch.rename(columns={"patientunitstayid": "stay_id", "labresultoffset": "offset"})
        ch = ch[ch["stay_id"].isin(stay_set) & (ch["offset"] >= 0)].copy()
        ch = ch[ch["labname"].isin(target_labnames)].copy()
        if ch.empty:
            continue
        ch["value"] = pd.to_numeric(ch["labresult"], errors="coerce")
        ch = ch.dropna(subset=["value"])
        for eicu_name, pipe_name in LAB_NAME_MAP.items():
            sub = ch[ch["labname"] == eicu_name][["stay_id", "offset", "value"]].copy()
            if not sub.empty:
                lab_data[pipe_name].append(sub)

    for name, parts in lab_data.items():
        all_lab = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["stay_id","offset","value"])
        all_lab = _apply_range(all_lab, *LAB_RANGES[name])
        obs = _grid_last(all_lab, GH)
        df = _add_vital_cols(df, obs, name)  # reuse — produces lb_ prefix below

    # Rename vs_ → lb_ for labs
    for name in LAB_NAME_MAP.values():
        for suffix in ("_last", "_obs", "_missing"):
            old = f"vs_{name}{suffix}"
            new = f"lb_{name}{suffix}"
            if old in df.columns:
                df = df.rename(columns={old: new})

    return df


# ============================================================
# 5) Final cleanup
# ============================================================
def finalize(df: pd.DataFrame, cfg: CFG) -> pd.DataFrame:
    """Clean up columns for pipeline compatibility."""
    # Fill NaN in value columns
    vs_cols = [c for c in df.columns if c.startswith("vs_") and c.endswith("_last")]
    lb_cols = [c for c in df.columns if c.startswith("lb_") and c.endswith("_last")]
    for c in vs_cols + lb_cols:
        df[c] = df[c].fillna(0.0).astype(np.float32)

    # Ensure obs/missing are int8
    for c in df.columns:
        if c.endswith("_obs") or c.endswith("_missing"):
            df[c] = df[c].fillna(0).astype("int8")

    # Drop intermediate columns
    drop_cols = ["next_start_hr", "next_end_hr", "death_hr",
                 "icu_expired", "unitvisitnumber", "uniquepid"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    df = df.sort_values(["stay_id", "grid"]).reset_index(drop=True)
    return df


# ============================================================
# Main
# ============================================================
def main(cfg: CFG) -> pd.DataFrame:
    print("[1] Building cohort + grid...")
    df = build_cohort_grid(cfg)

    print(f"[2] Adding vitals... (this reads nurseCharting ~150M rows, may take a few minutes)")
    df = add_vitals(df, cfg)
    print(f"    vitals done: {df.shape}")

    print("[3] Adding labs...")
    df = add_labs(df, cfg)
    print(f"    labs done: {df.shape}")

    print("[4] Finalizing...")
    df = finalize(df, cfg)

    # ── Save ──
    out_path = cfg.out_path
    if out_path.endswith(".parquet"):
        df.to_parquet(out_path, index=False)
    else:
        df.to_csv(out_path, index=False)
    print(f"[SAVE] {out_path}: {df.shape[0]:,} rows, {df.shape[1]} cols, "
          f"{df['stay_id'].nunique():,} stays")

    # ── Meta ──
    write_dataset_meta(
        df, cfg,
        out_path=out_path,
        source="eICU-CRD 2.0",
        label_definition=(
            "y_death_nextgrid = 1 iff death_hr is in [next_start_hr, next_end_hr). "
            "scope='in_hospital' (death_hr = hospitaldischargeoffset/60 when "
            "hospitaldischargestatus='Expired', falling back to unitdischargeoffset/60 when needed)."
        ),
        cohort={
            "min_age": int(cfg.min_age),
            "min_los_hours": float(cfg.min_los_hours),
            "min_grid_offset_hours": float(cfg.min_grid_offset_hours),
            "convention": "Harutyunyan 2019 (Sci Data) — adult-only, "
                          "single ICU stay per hospital admission; input time series "
                          "kept from ICU admission (hour 0), with the death label "
                          "masked (mask_death_valid_aligned=0) on rows whose "
                          "prediction-window start (next_start_hr) < "
                          "min_grid_offset_hours after admission",
        },
    )

    return df


def parse_args():
    parser = argparse.ArgumentParser(description="Build model_data from eICU-CRD.")
    parser.add_argument("--eicu_dir", type=str, default="eicu-crd/2.0")
    parser.add_argument("--out_path", type=str, default="model_data_eicu.parquet")
    parser.add_argument("--chunksize", type=int, default=2_000_000)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    # Cohort parameters (grid_hours=1, horizon_hours=24, min_age=18,
    # min_los_hours=4.0, min_grid_offset_hours=4.0) are fixed by the CFG defaults
    # to match the MIMIC-IV builder and the paper's cohort definition.
    cfg = CFG(
        eicu_dir=args.eicu_dir,
        out_path=args.out_path,
        chunksize=args.chunksize,
        debug=not args.quiet,
    )
    main(cfg)

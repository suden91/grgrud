"""
cluster_map.py — v2.1 F6: resampling units for the evaluation bootstraps.

Every evaluation bootstrap (paired compare, per-model metrics, DiD, Brier
decomposition, calibration bands) resamples CLUSTERS of rows. In v2.1 the
cluster is the PATIENT:
  internal test (MIMIC-IV): subject_id  -> folds/groups/cluster_internal.parquet
  external test (eICU-CRD): uniquepid   -> folds/groups/cluster_external.parquet
(both written by prepare_external_fold.py; columns stay_id, cluster_id).

No silent fallback: --cluster_unit patient (default) REQUIRES a cluster map and
fails if any stay is missing from it. Stay-level resampling (the v2 behaviour)
is only used when --cluster_unit stay is given explicitly, and the unit is
written to every output JSON (cluster_info).
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd

CLUSTER_UNITS = ("patient", "stay")


def add_cluster_args(ap, *, per_split: bool = False, default_unit: str = "patient"):
    """--cluster_unit {patient,stay} and --cluster_map PATH (or, with per_split,
    --cluster_map_internal / --cluster_map_external)."""
    ap.add_argument("--cluster_unit", choices=CLUSTER_UNITS, default=default_unit,
                    help=f"bootstrap resampling unit (default {default_unit}): patient needs a "
                         "cluster map; stay = explicit stay resampling, recorded in the output")
    if per_split:
        for sp in ("internal", "external"):
            ap.add_argument(f"--cluster_map_{sp}", default=None,
                            help=f"stay_id -> cluster_id parquet for the {sp} test "
                                 f"(folds/groups/cluster_{sp}.parquet)")
    else:
        ap.add_argument("--cluster_map", default=None,
                        help="stay_id -> cluster_id parquet (folds/groups/cluster_<split>.parquet)")


def load_cluster_map(path: str) -> pd.Series:
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"cluster map {path!r} not found")
    df = pd.read_parquet(path)
    if not {"stay_id", "cluster_id"} <= set(df.columns):
        raise ValueError(f"{path}: needs columns stay_id, cluster_id (has {list(df.columns)})")
    if df["stay_id"].duplicated().any():
        raise ValueError(f"{path}: duplicated stay_id")
    return pd.Series(df["cluster_id"].to_numpy(np.int64),
                     index=df["stay_id"].to_numpy(np.int64), name="cluster_id")


def resolve(unit: str, path: Optional[str]) -> tuple:
    """(unit, cluster map Series or None). Raises when unit=patient has no map."""
    if unit not in CLUSTER_UNITS:
        raise ValueError(f"cluster_unit must be one of {CLUSTER_UNITS}, got {unit!r}")
    if unit == "stay":
        if path:
            raise ValueError("--cluster_unit stay given together with a cluster map — "
                             "drop one of them")
        return unit, None
    if not path:
        raise ValueError("patient-level bootstrap needs a cluster map (--cluster_map ...); "
                         "pass --cluster_unit stay to resample stays explicitly")
    return unit, load_cluster_map(path)


def cluster_ids(stay_ids: np.ndarray, cmap: Optional[pd.Series], where: str = "") -> np.ndarray:
    """Per-row cluster ids (int64) for the resampling. cmap None -> the stay ids
    themselves (explicit stay-level unit). Fails if a stay is not in the map."""
    stay_ids = np.asarray(stay_ids, dtype=np.int64)
    if cmap is None:
        return stay_ids
    c = cmap.reindex(stay_ids)
    if c.isna().any():
        miss = pd.unique(stay_ids[c.isna().to_numpy()])
        raise ValueError(f"{where}: {len(miss)} stay(s) missing from the cluster map "
                         f"(e.g. {miss[:5].tolist()})")
    return c.to_numpy(np.int64)


def cluster_info(unit: str, path: Optional[str], clusters: np.ndarray, stays: np.ndarray) -> dict:
    return {"cluster_unit": unit, "cluster_map": path,
            "n_clusters": int(len(np.unique(clusters))), "n_stays": int(len(np.unique(stays)))}


def method_name(unit: str) -> str:
    return "patient-level cluster bootstrap" if unit == "patient" else \
        "stay-resampled bootstrap (explicit --cluster_unit stay)"

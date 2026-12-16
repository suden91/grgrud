import datetime
import json
import dataclasses

import numpy as np
import pandas as pd


SCHEMA_VERSION = "1.0"
COHORT_KEYS = [
    "min_age",
    "min_los_hours",
    "min_grid_offset_hours",
    "convention",
]


def is_categorical_dtype(dt):
    return isinstance(dt, pd.CategoricalDtype)


def build_columns_catalog(df, cfg=None) -> dict:
    cols = list(df.columns)

    id_cols = [c for c in ["subject_id", "hadm_id", "stay_id", "grid", "hr", "row_id"] if c in df.columns]
    time_cols = [c for c in ["baseline_time", "intime", "outtime", "admittime", "dischtime", "edregtime", "edouttime"] if c in df.columns]

    label_cols = [c for c in ["y_death_nextgrid"] if c in df.columns]
    label_aux_cols = [c for c in [
        "next_start_hr", "next_end_hr",
        "icu_los_hours",
        "death_time_inhosp", "death_hr_inhosp_full", "death_hr_inhosp",
        "death_time", "death_hr",
        "hospital_expire_flag",
    ] if c in df.columns]

    vit_last    = [c for c in cols if c.startswith("vs_") and c.endswith("_last")]
    vit_obs     = [c for c in cols if c.startswith("vs_") and c.endswith("_obs")]
    vit_missing = [c for c in cols if c.startswith("vs_") and c.endswith("_missing")]

    lab_last    = [c for c in cols if c.startswith("lb_") and c.endswith("_last")]
    lab_obs     = [c for c in cols if c.startswith("lb_") and c.endswith("_obs")]
    lab_missing = [c for c in cols if c.startswith("lb_") and c.endswith("_missing")]

    in_cols = [c for c in cols if c.startswith("in_cat__")]
    pr_cols = [c for c in cols if c.startswith("pr_cat__")]
    reserved = set(
        id_cols + time_cols + label_cols + label_aux_cols +
        vit_last + vit_obs + vit_missing +
        lab_last + lab_obs + lab_missing +
        in_cols + pr_cols
    )

    static_candidates = [c for c in cols if c not in reserved]

    static_cat = []
    static_num = []
    static_time_extra = []
    for c in static_candidates:
        dt = df[c].dtype
        if np.issubdtype(dt, np.datetime64):
            static_time_extra.append(c)
        elif pd.api.types.is_bool_dtype(dt) or pd.api.types.is_object_dtype(dt) or is_categorical_dtype(dt):
            static_cat.append(c)
        else:
            if pd.api.types.is_numeric_dtype(dt):
                static_num.append(c)
            else:
                static_cat.append(c)

    time_cols = sorted(set(time_cols + static_time_extra))

    grouped_all = set().union(
        id_cols, time_cols, label_cols, label_aux_cols,
        vit_last, vit_obs, vit_missing,
        lab_last, lab_obs, lab_missing,
        in_cols, pr_cols,
        static_cat, static_num
    )
    other_cols = [c for c in cols if c not in grouped_all]

    dtypes = {c: str(df[c].dtype) for c in cols}

    groups = {
        "id": id_cols,
        "time": time_cols,
        "label": label_cols,
        "label_aux": label_aux_cols,

        "vitals_last": vit_last,
        "vitals_obs": vit_obs,
        "vitals_missing": vit_missing,

        "labs_last": lab_last,
        "labs_obs": lab_obs,
        "labs_missing": lab_missing,

        "interventions_input": in_cols,
        "interventions_procedure": pr_cols,

        "static_categorical": static_cat,
        "static_numeric": static_num,

        "other": other_cols,
    }

    counts = {k: len(v) for k, v in groups.items()}
    return {
        "n_cols_total": len(cols),
        "groups": groups,
        "counts": counts,
        "dtypes": dtypes,
    }


def _normalize_cohort(cohort):
    return {k: cohort.get(k, None) for k in COHORT_KEYS}


def write_dataset_meta(
    df,
    cfg,
    *,
    out_path,
    source,
    label_definition,
    cohort=None,
    note=None,
    extra=None,
):
    label_col = "y_death_nextgrid"
    stays = int(df["stay_id"].nunique())
    mortality = (
        float(df.groupby("stay_id")[label_col].max().mean())
        if label_col in df.columns
        else None
    )
    meta = {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": source,
        "config": dataclasses.asdict(cfg),
        "cohort": _normalize_cohort(cohort or {}),
        "label": {
            "definition": label_definition,
            "scope": "in_hospital",
        },
        "stats": {
            "rows": int(df.shape[0]),
            "cols": int(df.shape[1]),
            "stays": stays,
            "mortality_rate": mortality,
        },
        "columns_catalog": build_columns_catalog(df, cfg),
    }
    if note:
        meta["note"] = note
    if extra:
        meta.update(extra)       # e.g. v2.1 MIMIC itemid map (path, sha256, channels)
    path = out_path.rsplit(".", 1)[0] + "_meta.json"
    with open(path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[SAVE] meta: {path}")
    return path

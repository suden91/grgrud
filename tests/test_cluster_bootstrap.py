#!/usr/bin/env python3
"""
tests/test_cluster_bootstrap.py — v2.1 F6: patient-level cluster bootstrap.
CPU only, synthetic predictions. Run from the code root:
  python tests/test_cluster_bootstrap.py      (pytest also collects them)
"""
import json
import os
import subprocess
import sys
import tempfile

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import numpy as np
import pandas as pd

import cluster_map as cm


def _synthetic(tmp, n_pat=150, stays_per_pat=5, T=12, seed=0):
    """Strong within-patient correlation: a patient effect drives both the risk
    and the model error, shared by all of the patient's stays."""
    rng = np.random.default_rng(seed)
    rows = []
    sid = 0
    for pat in range(n_pat):
        u = rng.normal(0, 1.5)                       # patient effect on the risk
        v = rng.normal(0, 1.2)                       # patient-specific error of model a
        for _ in range(stays_per_pat):
            sid += 1
            logit = -3.0 + u + rng.normal(0, 0.3, T)
            y = (rng.random(T) < 1 / (1 + np.exp(-logit))).astype(float)
            pa = 1 / (1 + np.exp(-(logit + 0.8 * u + v)))      # errors shared by the patient's stays
            pb = 1 / (1 + np.exp(-(logit + rng.normal(0, 0.8, T))))
            rows.append(pd.DataFrame({"stay_id": sid, "grid": np.arange(T), "y": y, "y_valid": 1,
                                      "pa": pa, "pb": pb, "pat": 7000 + pat}))
    df = pd.concat(rows, ignore_index=True)
    paths = {}
    for k in ("pa", "pb"):
        paths[k] = os.path.join(tmp, f"preds_{k}_s1.parquet")
        df[["stay_id", "grid", "y", "y_valid"]].assign(p=df[k]).to_parquet(paths[k], index=False)
    st = df.drop_duplicates("stay_id")
    paths["map"] = os.path.join(tmp, "cluster.parquet")
    pd.DataFrame({"stay_id": st.stay_id.astype("int64"), "cluster_id": st.pat.astype("int64")}) \
        .to_parquet(paths["map"], index=False)
    paths["idmap"] = os.path.join(tmp, "identity.parquet")
    pd.DataFrame({"stay_id": st.stay_id.astype("int64"), "cluster_id": st.stay_id.astype("int64")}) \
        .to_parquet(paths["idmap"], index=False)
    return paths


def _run(*args):
    r = subprocess.run([sys.executable, "export_timepoint_predictions.py", *args],
                       cwd=CODE, capture_output=True, text=True)
    return r


def _metrics(paths, out, *extra):
    r = _run("--metrics_pred", f"a={paths['pa']}", f"b={paths['pb']}", "--n_boot", "1000",
             "--n_jobs", "2", "--metrics_out", out, *extra)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.load(open(out))


def _compare(paths, out, *extra):
    r = _run("--compare_base", paths["pa"], "--compare_to", paths["pb"], "--n_boot", "1000",
             "--n_jobs", "2", "--no_calib", "--compare_out", out, *extra)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.load(open(out))


def test_patient_ci_at_least_as_wide_as_stay_ci():
    with tempfile.TemporaryDirectory() as tmp:
        p = _synthetic(tmp)
        m_st = _metrics(p, os.path.join(tmp, "m_st.json"), "--cluster_unit", "stay")
        m_pt = _metrics(p, os.path.join(tmp, "m_pt.json"), "--cluster_map", p["map"])
        c_st = _compare(p, os.path.join(tmp, "c_st.json"), "--cluster_unit", "stay")
        c_pt = _compare(p, os.path.join(tmp, "c_pt.json"), "--cluster_map", p["map"])
    assert m_pt["cluster_unit"] == "patient" and m_st["cluster_unit"] == "stay"
    assert m_pt["models"]["a"]["n_clusters"] == 150 and m_pt["models"]["a"]["n_stays"] == 750
    widths = []
    for k in ("a", "b"):
        for met in ("brier", "pr_auc", "roc_auc"):
            w_st = m_st["models"][k][f"{met}_ci_hi"] - m_st["models"][k][f"{met}_ci_lo"]
            w_pt = m_pt["models"][k][f"{met}_ci_hi"] - m_pt["models"][k][f"{met}_ci_lo"]
            widths.append((f"{k}.{met}", w_st, w_pt))
    rs, rp = c_st["comparisons"][0], c_pt["comparisons"][0]
    for met in ("auroc", "auprc", "brier", "ece"):
        widths.append((f"d_{met}", rs[f"d_{met}_ci_hi"] - rs[f"d_{met}_ci_lo"],
                       rp[f"d_{met}_ci_hi"] - rp[f"d_{met}_ci_lo"]))
    for name, w_st, w_pt in widths:
        assert w_pt >= w_st, (name, w_st, w_pt)
    test_patient_ci_at_least_as_wide_as_stay_ci.widths = widths   # for the report


def test_identity_map_equals_stay_unit():
    with tempfile.TemporaryDirectory() as tmp:
        p = _synthetic(tmp, n_pat=60)
        a = _compare(p, os.path.join(tmp, "a.json"), "--cluster_unit", "stay")
        b = _compare(p, os.path.join(tmp, "b.json"), "--cluster_map", p["idmap"])
    ra, rb = a["comparisons"][0], b["comparisons"][0]
    for k, v in ra.items():
        if isinstance(v, float) and k != "cluster_unit":
            assert (np.isnan(v) and np.isnan(rb[k])) or v == rb[k], k


def test_missing_stay_or_missing_map_fails():
    with tempfile.TemporaryDirectory() as tmp:
        p = _synthetic(tmp, n_pat=20)
        short = os.path.join(tmp, "short.parquet")
        pd.read_parquet(p["map"]).iloc[1:].to_parquet(short, index=False)
        r = _run("--metrics_pred", f"a={p['pa']}", "--n_boot", "10", "--n_jobs", "1",
                 "--cluster_map", short)
        assert r.returncode != 0 and "missing from the cluster map" in r.stderr, r.stderr[-500:]
        r = _run("--metrics_pred", f"a={p['pa']}", "--n_boot", "10", "--n_jobs", "1")
        assert r.returncode != 0 and "needs a cluster map" in r.stderr, r.stderr[-500:]
        r = _run("--compare_base", p["pa"], "--compare_to", p["pb"], "--n_boot", "10",
                 "--n_jobs", "1", "--cluster_map", short)
        assert r.returncode != 0 and "missing from the cluster map" in r.stderr
    try:
        cm.resolve("stay", "x.parquet")
    except ValueError:
        pass
    else:
        raise AssertionError("stay unit + map accepted")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"[ok] {fn.__name__}")
    for name, w_st, w_pt in getattr(test_patient_ci_at_least_as_wide_as_stay_ci, "widths", []):
        print(f"    CI width {name:10s} stay={w_st:.5f} patient={w_pt:.5f} ratio={w_pt / w_st:.2f}")
    print(f"all {len(fns)} cluster-bootstrap tests passed")

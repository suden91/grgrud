#!/usr/bin/env python3
"""
tests/test_hospital_strata.py — v2.1 F7: per-hospital inclusion = n_stays >= 300
AND n_death_stays >= 10 (death stay = any y==1 at a valid timepoint).
Run from the code root:  python tests/test_hospital_strata.py   (pytest also collects them)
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

import hospital_strata_eval as hs


def _frame(spec, T=6, seed=0):
    """spec: {hospitalid: (n_stays, n_death_stays)}; each death stay has its
    LAST 3 timepoints positive (so positive timepoints = 3 x deaths)."""
    rng = np.random.default_rng(seed)
    rows, sid = [], 0
    for hid, (n, nd) in spec.items():
        for i in range(n):
            sid += 1
            y = np.zeros(T)
            if i < nd:
                y[-3:] = 1
            rows.append(pd.DataFrame({"stay_id": sid, "grid": np.arange(T), "y": y, "y_valid": 1,
                                      "p": np.clip(0.05 + 0.5 * y + rng.normal(0, 0.05, T), 0.001, 0.999),
                                      "hospitalid": hid}))
    return pd.concat(rows, ignore_index=True)


def test_nine_death_stays_excluded_ten_included():
    d = _frame({1: (300, 9), 2: (300, 10), 3: (299, 40), 4: (500, 12)})
    c = hs.hospital_counts(d)
    assert c.loc[1, "n_death_stays"] == 9 and c.loc[2, "n_death_stays"] == 10
    assert c.loc[2, "n_pos"] == 30 and c.loc[3, "n_stays"] == 299
    inc = hs.hospital_included(c, 300, 10)
    assert inc.to_dict() == {1: False, 2: True, 3: False, 4: True}
    # legacy positive-timepoint filter only when asked for (default 0)
    assert hs.hospital_included(c, 300, 10, min_pos=31).to_dict() == {1: False, 2: False, 3: False, 4: True}


def test_cli_table_and_summary():
    with tempfile.TemporaryDirectory() as tmp:
        d = _frame({1: (300, 9), 2: (300, 10), 4: (500, 12)})
        d[["stay_id", "hospitalid"]].drop_duplicates().to_parquet(f"{tmp}/eicu.parquet", index=False)
        for k, shift in (("grud", 0.0), ("grgrud_markov", 0.02)):
            d[["stay_id", "grid", "y", "y_valid"]].assign(p=np.clip(d.p + shift, 0, 1)) \
                .to_parquet(f"{tmp}/preds_{k}_s1.parquet", index=False)
        r = subprocess.run([sys.executable, "hospital_strata_eval.py",
                            "--pred", f"grud={tmp}/preds_grud_s1.parquet",
                            "--pred", f"grgrud_markov={tmp}/preds_grgrud_markov_s1.parquet",
                            "--eicu_parquet", f"{tmp}/eicu.parquet", "--out_prefix", f"{tmp}/h"],
                           cwd=CODE, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-1500:]
        tab = pd.read_csv(f"{tmp}/h_by_hospital.csv")
        sm = json.load(open(f"{tmp}/h_summary.json"))
    assert sorted(tab.hospitalid.unique()) == [2, 4] and "n_death_stays" in tab
    assert sm["n_hospitals"] == 2 and sm["n_hospitals_with_predictions"] == 3
    assert sm["inclusion"]["min_stays"] == 300 and sm["inclusion"]["min_death_stays"] == 10
    assert sm["inclusion"]["min_pos_timepoints"] == 0 and sm["death_stays_covered"] == 22


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"[ok] {fn.__name__}")
    print(f"all {len(fns)} hospital-strata tests passed")

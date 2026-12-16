#!/usr/bin/env python3
"""
tests/test_calibration.py — v2.1 F8: calibration-in-the-large (CITL) intercept.
Run from the code root:  python tests/test_calibration.py   (pytest also collects them)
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
from scipy.optimize import brentq
from scipy.special import expit, logit

from export_timepoint_predictions import _calib_citl, _calib_slope_intercept

RESULTS = {}


def _cohort(n, seed, loc=-2.0, sd=0.8):
    rng = np.random.default_rng(seed)
    q = expit(rng.normal(loc, sd, n))
    y = (rng.random(n) < q).astype(float)
    return q, y


def test_overconfident_but_calibrated_in_the_large():
    """Mean prediction == event rate (overconfident, slope ~0.5): CITL ~ 0,
    joint intercept clearly not 0."""
    q, y = _cohort(50_000, 1)
    raw = 2.0 * logit(q)
    c = brentq(lambda c: expit(raw + c).mean() - y.mean(), -20, 20, xtol=1e-14)
    p = expit(raw + c)
    assert p.min() > 1e-6 and p.max() < 1 - 1e-6           # clipping is a no-op
    citl = _calib_citl(y, p)
    slope, joint = _calib_slope_intercept(y, p)
    RESULTS["overconfident"] = dict(citl=citl, slope=slope, joint=joint)
    assert abs(citl) < 1e-6, citl
    assert abs(slope - 0.5) < 0.05 and abs(joint) > 0.1, (slope, joint)


def test_known_offset_recovered():
    """y ~ Bern(q), p = sigmoid(logit(q) - 0.7): under-prediction by 0.7 on the
    logit scale -> CITL = +0.7 +- 0.05 (n = 200,000)."""
    q, y = _cohort(200_000, 2)
    p = expit(logit(q) - 0.7)
    citl = _calib_citl(y, p)
    RESULTS["offset_0.7"] = dict(citl=citl)
    assert abs(citl - 0.7) < 0.05, citl
    assert _calib_citl(y, expit(logit(q) + 0.7)) < 0       # over-prediction -> negative


def test_matches_brentq():
    for seed in (3, 4, 5):
        q, y = _cohort(20_000, seed, loc=-3.0, sd=1.5)
        rng = np.random.default_rng(seed)
        p = expit(logit(q) * rng.uniform(0.5, 1.5) + rng.normal(0, 0.5))
        pc = np.clip(p, 1e-6, 1 - 1e-6)
        ref = brentq(lambda a: np.sum(expit(logit(pc) + a) - y), -30, 30, xtol=1e-14, rtol=1e-15)
        got = _calib_citl(y, p)
        RESULTS.setdefault("brentq_absdiff", []).append(abs(got - ref))
        assert abs(got - ref) < 1e-8, (seed, got, ref)


def test_degenerate_inputs():
    assert np.isnan(_calib_citl(np.zeros(10), np.full(10, 0.1)))
    assert np.isnan(_calib_citl(np.ones(10), np.full(10, 0.1)))
    assert np.isfinite(_calib_citl(np.r_[0, 1.0], np.r_[1e-12, 1 - 1e-12]))   # clipped, still finite


def test_citl_in_outputs_even_with_no_calib():
    q, y = _cohort(4000, 6)
    with tempfile.TemporaryDirectory() as tmp:
        st = np.repeat(np.arange(400), 10)
        for k, sh in (("a", 0.0), ("b", -0.7)):
            pd.DataFrame({"stay_id": st, "grid": np.tile(np.arange(10), 400), "y": y, "y_valid": 1,
                          "p": expit(logit(q) + sh)}).to_parquet(f"{tmp}/preds_{k}_s1.parquet", index=False)
        common = ["--n_boot", "50", "--n_jobs", "1", "--cluster_unit", "stay"]
        r = subprocess.run([sys.executable, "export_timepoint_predictions.py", "--compare_base",
                            f"{tmp}/preds_a_s1.parquet", "--compare_to", f"{tmp}/preds_b_s1.parquet",
                            "--no_calib", "--compare_out", f"{tmp}/c.json", *common],
                           cwd=CODE, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-1500:]
        r2 = subprocess.run([sys.executable, "export_timepoint_predictions.py", "--metrics_pred",
                             f"b={tmp}/preds_b_s1.parquet", "--metrics_out", f"{tmp}/m.json", *common],
                            cwd=CODE, capture_output=True, text=True)
        assert r2.returncode == 0, r2.stderr[-1500:]
        c = json.load(open(f"{tmp}/c.json"))["comparisons"][0]
        m = json.load(open(f"{tmp}/m.json"))["models"]["b"]
    assert np.isnan(c["slope_base"])                              # --no_calib skips the slope fit
    assert np.isfinite(c["citl_base"]) and c["citl_other_ci_lo"] < c["citl_other"] < c["citl_other_ci_hi"]
    assert c["citl_other"] > 0.4 and abs(m["citl"] - c["citl_other"]) < 1e-12
    assert "citl_ci_lo" in m and "citl_by_seed" in m


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"[ok] {fn.__name__}")
    o = RESULTS["overconfident"]
    print(f"    overconfident: CITL={o['citl']:.3e}  slope={o['slope']:.4f}  joint intercept={o['joint']:+.4f}")
    print(f"    offset -0.7  : CITL={RESULTS['offset_0.7']['citl']:+.4f}")
    print(f"    vs brentq    : max |diff| = {max(RESULTS['brentq_absdiff']):.2e}")
    print(f"all {len(fns)} calibration tests passed")

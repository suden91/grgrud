#!/usr/bin/env python3
"""
tests/test_v2_invariants.py — CPU-only, data-free checks for the v2 changes.
Run from the code root:  python tests/test_v2_invariants.py
(each test is a plain function; pytest also collects them.)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch


def test_input_decay_receives_gradient():
    """v1 bug regression: zero-initialised W_gamma_x got exactly zero gradient."""
    import model_base as mb
    cell = mb.GRUDCell(input_dim=4, hidden_size=6)
    assert float(cell.W_gamma_x.detach().min()) >= mb.INPUT_DECAY_W_INIT[0] > 0
    B, T, D = 3, 7, 4
    torch.manual_seed(0)
    x = torch.randn(B, T, D)
    m = (torch.rand(B, T, D) > 0.5).float()
    h = cell.forward_sequence(x, m, mb.compute_delta_from_mask(m), mb.compute_last_observed(x, m))
    h.pow(2).sum().backward()
    assert float(cell.W_gamma_x.grad.abs().sum()) > 0
    assert float(cell.b_gamma_x.grad.abs().sum()) > 0


def test_input_decay_guard_raises_when_frozen():
    import model_base as mb
    cell_model = torch.nn.Sequential(mb.GRUDCell(input_dim=3, hidden_size=4))
    snap = mb.input_decay_snapshot(cell_model)
    try:
        mb.check_input_decay_moved(cell_model, snap, "t")
    except mb.InputDecayFrozenError:
        pass
    else:
        raise AssertionError("guard did not raise on unchanged parameters")
    with torch.no_grad():
        mb.find_grud_cell(cell_model).W_gamma_x.add_(1e-3)
    mb.check_input_decay_moved(cell_model, snap, "t")      # must not raise
    assert not issubclass(mb.InputDecayFrozenError, RuntimeError)   # not swallowed by HPO


def _toy_stays(n_subj=400, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    sid = 0
    for subj in range(n_subj):
        for _ in range(rng.integers(1, 4)):          # 1-3 stays per patient
            sid += 1
            T = int(rng.integers(6, 60))
            dies = rng.random() < 0.12
            y = np.zeros(T, np.int8)
            if dies:
                y[-min(T, 24):] = 1
            rows.append(pd.DataFrame({"stay_id": sid, "subject_id": 10_000 + subj,
                                      "grid": np.arange(T), "y_death_nextgrid": y,
                                      "mask_death_valid_aligned": 1, "time_mask": 1,
                                      "icu_los_hours": float(T)}))
    return pd.concat(rows, ignore_index=True)


def _toy_stay_df(n_subj, seed=0):
    """Stay-level frame (STAY_COL, y_stay, los_hours, strat_key) + stay->subject
    map, built directly (vectorised) for the large-cohort split tests."""
    import prepare_external_fold as pef
    rng = np.random.default_rng(seed)
    n_st = rng.integers(1, 4, n_subj)                    # 1-3 stays per patient
    subj = np.repeat(np.arange(n_subj, dtype=np.int64) + 10_000, n_st)
    stays = np.arange(1, len(subj) + 1, dtype=np.int64)
    los = rng.integers(6, 60, len(stays)).astype(float)
    y = (rng.random(len(stays)) < 0.12).astype(int)
    med = float(np.median(los))
    sd = pd.DataFrame({pef.STAY_COL: stays, "y_stay": y, "los_hours": los})
    sd["strat_key"] = sd["y_stay"].astype(str) + "_" + (sd["los_hours"] > med).astype(int).astype(str)
    return sd, pd.Series(subj, index=stays, name=pef.GROUP_COL)


def test_grouped_split_is_patient_disjoint_and_stratified():
    import prepare_external_fold as pef
    df = _toy_stays()
    s2s = pef.stay_to_subject_map(df)
    stay_df, _ = pef._build_stay_strata_median(df)
    keep, ho = pef.grouped_stratified_split(stay_df, s2s, 0.2, 7)
    assert len(set(keep) & set(ho)) == 0 and len(keep) + len(ho) == len(stay_df)
    pef.assert_patient_disjoint({"a": keep, "b": ho}, s2s)          # raises on overlap
    bal = pef.strata_balance(stay_df, {"a": keep, "b": ho})          # default tol 0.02
    assert bal["max_abs_share_diff"] <= pef.STRATA_TOL
    try:   # the disjointness check must actually detect overlap
        pef.assert_patient_disjoint({"a": keep, "b": np.r_[ho, keep[:1]]}, s2s)
    except AssertionError:
        pass
    else:
        raise AssertionError("overlap not detected")


def test_grouped_split_large_cohort_balanced_random_disjoint():
    """v2.1 F1 (sklearn 1.7.1 shuffle bug): on 50k patients the seeded-relabel
    split is (a) tightly stratified, (b) still random across seeds, (c) disjoint."""
    import prepare_external_fold as pef
    stay_df, s2s = _toy_stay_df(50_000, seed=3)
    holdout_subj = {}
    for seed in (1, 2):
        keep, ho = pef.grouped_stratified_split(stay_df, s2s, 0.2, seed)
        bal = pef.strata_balance(stay_df, {"keep": keep, "holdout": ho})
        assert bal["max_abs_share_diff"] < 0.001, (seed, bal["max_abs_share_diff"])   # (a)
        pef.assert_patient_disjoint({"keep": keep, "holdout": ho}, s2s)               # (c)
        assert len(keep) + len(ho) == len(stay_df)
        holdout_subj[seed] = set(s2s.reindex(ho).tolist())
    a, b = holdout_subj[1], holdout_subj[2]
    jac = len(a & b) / len(a | b)
    assert jac < 0.5, jac                                                             # (b)


def test_final_resplit_uses_groups():
    import model_base as mb
    import prepare_external_fold as pef
    df = _toy_stays(seed=1)
    groups = pef.stay_to_subject_map(df)
    tr, es = mb.stratified_holdout_split(df.drop(columns=["subject_id"]), seed=321, frac=0.2,
                                         groups=groups)                # default tol 0.02
    pef.assert_patient_disjoint({"train": tr, "early_stop": es}, groups)


def test_final_resplit_enforces_strata_tol():
    """The final resplit fails (not warns) over tolerance and reports its balance."""
    import model_base as mb
    import prepare_external_fold as pef
    df = _toy_stays(seed=1).drop(columns=["subject_id"])
    groups = pef.stay_to_subject_map(_toy_stays(seed=1))
    bal = {}
    mb.stratified_holdout_split(df, seed=321, frac=0.2, groups=groups,
                                strata_tol=0.02, balance_out=bal)
    assert bal["tol"] == 0.02 and 0 < bal["max_abs_share_diff"] <= 0.02
    try:
        mb.stratified_holdout_split(df, seed=321, frac=0.2, groups=groups, strata_tol=0.0)
    except AssertionError:
        pass
    else:
        raise AssertionError("resplit over tolerance did not raise")


def test_bonferroni_counts_every_comparison():
    """A NaN p-value must not shrink the family (x4 stays x4 in this toy case)."""
    from export_timepoint_predictions import _bonferroni
    adj = _bonferroni([0.01, float("nan"), 0.2, 0.3])
    assert abs(adj[0] - 0.04) < 1e-12 and np.isnan(adj[1]) and adj[3] == 1.0


def test_registry_and_uniform_api():
    import model_registry as reg
    assert reg.PROPOSED == "grgrud_markov" and reg.PROPOSED in reg.DEFAULT_ARMS
    assert set(reg.COMPARATORS) == {"grud", "grud_fc", "cwlstm"}   # paper: Bonferroni x3
    assert reg.label("grgrud_markov") == "GR-GRU-D" and reg.label("grgrud_markov_platt") == "GR-GRU-D + Platt"
    assert "grud_matched" not in reg.ARMS
    for k in reg.ARMS:
        mod, cls, enf, pre = reg.get_hooks(k)
        for attr in ("train_on_split", "run_main", "apply_trial_params",
                     "suggest_trial_params", "run_cpu_smoke_test"):
            assert hasattr(mod, attr), (k, attr)
    # key semantics: the proposed model has the unconditional Markov prior
    from grgrud_markov import GRGRUDMarkovModel
    from model_base import CFG
    cfg = CFG(); cfg.enc_hidden = 8; cfg.z_dim = 4; cfg.trans_hidden = 8; cfg.dec_hidden = 8
    assert GRGRUDMarkovModel(3, 2, cfg).core.trans_cond_dim == 0


def test_all_smoke():
    import model_registry as reg
    for k in reg.ARMS:
        reg.get_hooks(k)[0].run_cpu_smoke_test()


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"[ok] {fn.__name__}")
    print(f"all {len(fns)} v2 invariant tests passed")

#!/usr/bin/env python3
"""
tests/test_itemid_map.py — v2.1 F2/F3/F9 checks for make_data_mimic4.py, without
real MIMIC data (fake d_items / d_labitems / events files).
Run from the code root:  python tests/test_itemid_map.py   (pytest also collects them)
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

import make_data_mimic4 as md

D_ITEMS = [  # itemid, label, linksto, category, unitname, param_type
    (220045, "Heart Rate", "chartevents", "Routine Vital Signs", "bpm", "Numeric"),
    (220046, "Heart rate Alarm - High", "chartevents", "Alarms", "bpm", "Numeric"),
    (220047, "Heart Rate Alarm - Low", "chartevents", "Alarms", "bpm", "Numeric"),
    (220277, "O2 saturation pulseoxymetry", "chartevents", "Respiratory", "%", "Numeric"),
    (223769, "O2 Saturation Pulseoxymetry Alarm - High", "chartevents", "Alarms", "%", "Numeric"),
    (226253, "SpO2 Desat Limit", "chartevents", "Alarms", "%", "Numeric"),
    (220227, "Arterial O2 Saturation", "chartevents", "Labs", "%", "Numeric"),
    (220210, "Respiratory Rate", "chartevents", "Respiratory", "insp/min", "Numeric"),
    (224688, "Respiratory Rate (Set)", "chartevents", "Respiratory", "insp/min", "Numeric"),
    (224689, "Respiratory Rate (spontaneous)", "chartevents", "Respiratory", "insp/min", "Numeric"),
    (224690, "Respiratory Rate (Total)", "chartevents", "Respiratory", "insp/min", "Numeric"),
    (223761, "Temperature Fahrenheit", "chartevents", "Routine Vital Signs", "°F", "Numeric"),
    (223762, "Temperature Celsius", "chartevents", "Routine Vital Signs", "°C", "Numeric"),
    (224642, "Temperature Site", "chartevents", "Routine Vital Signs", "", "Text"),
    (220050, "Arterial Blood Pressure systolic", "chartevents", "Routine Vital Signs", "mmHg", "Numeric"),
    (220051, "Arterial Blood Pressure diastolic", "chartevents", "Routine Vital Signs", "mmHg", "Numeric"),
    (220052, "Arterial Blood Pressure mean", "chartevents", "Routine Vital Signs", "mmHg", "Numeric"),
    (225312, "ART BP Mean (MAP)", "chartevents", "Routine Vital Signs", "mmHg", "Numeric"),
    (223835, "Inspired O2 Fraction", "chartevents", "Respiratory", "", "Numeric"),
    (229841, "FiO2 Measured", "chartevents", "Respiratory", "", "Numeric"),
    (220739, "GCS - Eye Opening", "chartevents", "Neurological", "", "Text"),
    (223900, "GCS - Verbal Response", "chartevents", "Neurological", "", "Text"),
    (223901, "GCS - Motor Response", "chartevents", "Neurological", "", "Text"),
    (999001, "Heart Rate", "datetimeevents", "x", "", "Date time"),   # not chartevents
    # v2.1 F9: arterial blood gases from chartevents (venous variants must be excluded)
    (223830, "PH (Arterial)", "chartevents", "Labs", "", "Numeric"),
    (220274, "PH (Venous)", "chartevents", "Labs", "", "Numeric"),
    (220224, "Arterial O2 pressure", "chartevents", "Labs", "mmHg", "Numeric"),
    (226063, "Venous O2 Pressure", "chartevents", "Labs", "mmHg", "Numeric"),
]
D_LABITEMS = [  # itemid, label, fluid, category
    (50813, "Lactate", "Blood", "Blood Gas"),
    (50912, "Creatinine", "Blood", "Chemistry"),
    (51082, "Creatinine, Urine", "Urine", "Chemistry"),
    (50885, "Bilirubin, Total", "Blood", "Chemistry"),
    (51028, "Bilirubin, Total, Ascites", "Ascites", "Chemistry"),
    (51301, "White Blood Cells", "Blood", "Hematology"),
    (51516, "WBC", "Urine", "Hematology"),
    (51128, "WBC, Ascites", "Ascites", "Hematology"),
    (51461, "WBC, Pleural", "Pleural", "Hematology"),
    (50820, "pH", "Blood", "Blood Gas"),
    (51491, "pH", "Urine", "Hematology"),
    (50821, "pO2", "Blood", "Blood Gas"),
    (51265, "Platelet Count", "Blood", "Hematology"),
]


def _fake_mimic(tmp):
    os.makedirs(os.path.join(tmp, "icu")); os.makedirs(os.path.join(tmp, "hosp"))
    pd.DataFrame(D_ITEMS, columns=["itemid", "label", "linksto", "category", "unitname", "param_type"]) \
        .to_csv(os.path.join(tmp, "icu", "d_items.csv.gz"), index=False)
    pd.DataFrame(D_LABITEMS, columns=["itemid", "label", "fluid", "category"]) \
        .to_csv(os.path.join(tmp, "hosp", "d_labitems.csv.gz"), index=False)
    return tmp


def _entry(cand, grp, itemid):
    for var, items in cand[grp].items():
        for e in items:
            if e["itemid"] == itemid:
                return var, e
    return None, None


def _dump(tmp):
    out = os.path.join(tmp, "cand.json")
    r = subprocess.run([sys.executable, "make_data_mimic4.py", "--mimic_iv_dir", _fake_mimic(tmp),
                        "--dump_itemid_map", out], cwd=CODE, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "candidates" in r.stdout          # human-readable table on stdout
    return json.load(open(out))


def test_dump_vitals_exclude_and_review():
    with tempfile.TemporaryDirectory() as tmp:
        cand = _dump(tmp)
    for it in (220046, 220047, 223769, 226253, 224688):         # alarms, Desat, (Set)
        var, e = _entry(cand, "vitals", it)
        assert e is not None and e["decision"] == "exclude", (it, e)
        assert e["reason"]
    for it in (220045, 220277, 220210, 223761, 223762, 220050, 220052, 223835, 220739):
        var, e = _entry(cand, "vitals", it)
        assert e["decision"] == "keep" and not e.get("review"), (it, e)
    for it in (224689, 224690, 220227, 225312, 229841, 224642):  # human decides
        var, e = _entry(cand, "vitals", it)
        assert e["decision"] == "keep" and e.get("review") is True and e["review_reason"], (it, e)
    assert _entry(cand, "vitals", 999001)[1] is None             # linksto != chartevents
    assert _entry(cand, "vitals", 220227)[0] == "spo2"


def test_dump_labs_blood_only():
    with tempfile.TemporaryDirectory() as tmp:
        cand = _dump(tmp)
    for it, fl in ((51082, "Urine"), (51516, "Urine"), (51028, "Ascites"),
                   (51128, "Ascites"), (51461, "Pleural")):
        var, e = _entry(cand, "labs", it)
        assert e is not None and e["decision"] == "exclude" and e["reason"] == f"fluid={fl}", (it, e)
    for it in (50813, 50912, 50885, 51301, 51265):
        assert _entry(cand, "labs", it)[1]["decision"] == "keep", it
    for it in (50820, 50821, 51491):              # F9: labevents ph/pao2 retired, still listed
        var, e = _entry(cand, "labs", it)
        assert var in ("ph", "pao2") and e["decision"] == "exclude", (it, e)
        assert e["reason"] == "replaced by arterial chartevents item (F9)", e
    assert _entry(cand, "labs", 51028)[0] == "bilirubin" and _entry(cand, "labs", 51461)[0] == "wbc"


def test_dump_chart_labs_arterial_only():
    """v2.1 F9: only the arterial PH / O2-pressure chartevents items are kept."""
    with tempfile.TemporaryDirectory() as tmp:
        cand = _dump(tmp)
    kept = sorted(e["itemid"] for items in cand["chart_labs"].values() for e in items
                  if e["decision"] == "keep")
    assert kept == [220224, 223830], kept
    assert _entry(cand, "chart_labs", 223830)[0] == "ph" and _entry(cand, "chart_labs", 220224)[0] == "pao2"
    for it in (220274, 226063):
        var, e = _entry(cand, "chart_labs", it)
        assert e["decision"] == "exclude" and e["reason"] == "venous", (it, e)
    for it in (223830, 220274, 220224, 226063):          # not mistaken for vitals
        assert _entry(cand, "vitals", it)[1] is None


def test_labs_require_fluid_column():
    import make_data_mimic4 as md2
    ditems = pd.DataFrame(D_ITEMS, columns=["itemid", "label", "linksto", "category", "unitname", "param_type"])
    dlab = pd.DataFrame([r[:2] for r in D_LABITEMS], columns=["itemid", "label"])
    try:
        md2.build_itemid_candidates(ditems, dlab)
    except ValueError as e:
        assert "fluid" in str(e)
    else:
        raise AssertionError("missing fluid column accepted")


def test_dump_counts():
    with tempfile.TemporaryDirectory() as tmp:
        _fake_mimic(tmp)
        rng = np.random.default_rng(0)
        hr = rng.normal(80, 10, 5000)
        pd.DataFrame({"itemid": np.r_[np.full(5000, 220045), [220046] * 3, [223830] * 3],
                      "valuenum": np.r_[hr, [120, 130, np.nan], [7.30, 7.40, 7.35]]}) \
            .to_csv(os.path.join(tmp, "icu", "chartevents.csv.gz"), index=False)
        pd.DataFrame({"itemid": [50912, 50912, 51082], "valuenum": [1.0, 3.0, 80.0]}) \
            .to_csv(os.path.join(tmp, "hosp", "labevents.csv.gz"), index=False)
        out = os.path.join(tmp, "cand.json")
        r = subprocess.run([sys.executable, "make_data_mimic4.py", "--mimic_iv_dir", tmp,
                            "--dump_itemid_map", out, "--dump_counts", "--chunksize", "700"],
                           cwd=CODE, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        cand = json.load(open(out))
    e = _entry(cand, "vitals", 220045)[1]
    assert e["n_rows"] == 5000 and abs(e["median"] - np.median(hr)) < 1e-3
    assert abs(e["p99"] - np.quantile(hr, 0.99)) < 1e-3
    e = _entry(cand, "vitals", 220046)[1]
    assert e["n_rows"] == 3 and e["n_valuenum"] == 2
    assert _entry(cand, "labs", 50912)[1]["median"] == 2.0
    assert _entry(cand, "vitals", 220210)[1]["n_rows"] == 0
    e = _entry(cand, "chart_labs", 223830)[1]                # chart labs scanned in chartevents
    assert e["n_rows"] == 3 and abs(e["median"] - 7.35) < 1e-6


def _confirm(cand):
    """What the human does: resolve review flags (here: keep everything flagged)."""
    for grp in ("vitals", "chart_labs", "labs"):
        for items in cand[grp].values():
            for e in items:
                e.pop("review", None)
    cand.pop("_about", None)
    return cand


def test_load_confirmed_map_and_gates():
    with tempfile.TemporaryDirectory() as tmp:
        cand = _dump(tmp)
        raw = os.path.join(tmp, "cand.json")
        try:                                       # unresolved review flags -> fail
            md.load_itemid_map(raw)
        except ValueError as e:
            assert "review" in str(e)
        else:
            raise AssertionError("unresolved review flags accepted")
        conf = os.path.join(tmp, "itemid_map_mimic4.json")
        json.dump(_confirm(cand), open(conf, "w"))
        m = md.load_itemid_map(conf)
        assert 220046 not in m["itemid_to_vital"] and m["itemid_to_vital"][220045] == "hr"
        assert m["channels"]["vitals"]["hr"] == [220045] and len(m["sha256"]) == 64
        assert m["itemid_to_chart_lab"] == {223830: "ph", 220224: "pao2"}         # F9
        assert set(m["channels"]["labs"]) == {"lactate", "creatinine", "bilirubin", "wbc", "platelet"}
        assert m["source_table"]["lb_ph"] == m["source_table"]["lb_pao2"] == "chartevents"
        assert m["source_table"]["lb_lactate"] == "labevents" and m["source_table"]["vs_hr"] == "chartevents"
        conf_d = json.load(open(conf))
        bad = []
        old = {k: v for k, v in conf_d.items() if k != "chart_labs"}               # pre-F9 map
        bad.append((old, "chart_labs"))
        b = json.loads(json.dumps(conf_d)); b["labs"]["ph"][0]["decision"] = "keep"  # retired channel kept
        bad.append((b, "arterial chartevents"))
        b = json.loads(json.dumps(conf_d)); b["chart_labs"]["ph"].append(
            {"itemid": 220045, "label": "x", "decision": "keep"})                   # also a vital
        bad.append((b, "two channels"))
        for i, (d, msg) in enumerate(bad):
            pth = os.path.join(tmp, f"bad{i}.json"); json.dump(d, open(pth, "w"))
            try:
                md.load_itemid_map(pth)
            except ValueError as e:
                assert msg in str(e), (msg, str(e))
            else:
                raise AssertionError(f"bad map {i} accepted")
        try:
            md.load_itemid_map(os.path.join(tmp, "nope.json"))
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("missing map accepted")


def test_build_requires_itemid_map():
    r = subprocess.run([sys.executable, "make_data_mimic4.py", "--mimic_iv_dir", "/nonexistent"],
                       cwd=CODE, capture_output=True, text=True)
    assert r.returncode != 0 and "--itemid_map is required" in r.stderr, (r.returncode, r.stderr)


def test_same_time_selection_is_order_independent():
    """Several values at the same (stay, grid, var, charttime): result must not
    depend on the input row order (or on chunk boundaries)."""
    df = pd.DataFrame({"stay_id": [1, 1, 2], "grid": [0, 1, 0],
                       "baseline_time": pd.to_datetime(["2100-01-01 00:00"] * 2 + ["2100-01-02 00:00"]),
                       "outtime": pd.to_datetime(["2100-01-01 05:00"] * 2 + ["2100-01-02 05:00"])})
    ev = pd.DataFrame({
        "stay_id":  [1, 1, 1, 1, 1, 2, 2],
        "charttime": ["2100-01-01 00:30", "2100-01-01 00:30", "2100-01-01 00:30",
                      "2100-01-01 01:10", "2100-01-01 01:10", "2100-01-02 00:20", "2100-01-02 00:20"],
        "itemid":   [220050, 220179, 220179, 220050, 220179, 220179, 220179],
        "valuenum": [110.0, 120.0, 125.0, 90.0, 95.0, 100.0, 101.0],
        "valueuom": "mmHg"})
    stay_time = df[["stay_id", "baseline_time", "outtime"]].drop_duplicates("stay_id") \
        .rename(columns={"baseline_time": "intime"})
    outs = []
    with tempfile.TemporaryDirectory() as tmp:
        for k in range(6):
            path = os.path.join(tmp, f"ev{k}.csv")
            ev.sample(frac=1.0, random_state=k).to_csv(path, index=False)
            cfg = md.CFG(chunksize=(2 if k % 2 else 100))
            o = md._add_measurement_last_with_indicators(
                df, cfg, events_path=path, usecols=list(ev.columns), id_filter_sets={"stay_id": {1, 2}},
                stay_lookup=stay_time, merge_on=["stay_id"], itemid_to_var={220050: "sbp", 220179: "sbp"},
                var_col="vital", prefix="vs_")
            outs.append(o)
    for o in outs[1:]:
        pd.testing.assert_frame_equal(outs[0], o)
    v = outs[0].set_index(["stay_id", "grid"])["vs_sbp_last"]
    assert v[(1, 0)] == 125.0 and v[(1, 1)] == 95.0 and v[(2, 0)] == 101.0   # largest itemid, then value


# Column layout of the measurement block produced BEFORE F9 (labevents ph/pao2),
# captured from commit 1f9c29b on the fake data below — F9 must not change it.
LAYOUT_BEFORE_F9 = [
    "stay_id", "subject_id", "hadm_id", "grid", "baseline_time", "outtime",
    "vs_hr_last", "vs_sbp_last", "vs_hr_obs", "vs_sbp_obs", "vs_hr_missing", "vs_sbp_missing",
    "vs_gcs_last", "vs_gcs_obs", "vs_gcs_missing",
    "lb_bilirubin_last", "lb_creatinine_last", "lb_lactate_last", "lb_pao2_last", "lb_ph_last",
    "lb_platelet_last", "lb_wbc_last",
    "lb_bilirubin_obs", "lb_creatinine_obs", "lb_lactate_obs", "lb_pao2_obs", "lb_ph_obs",
    "lb_platelet_obs", "lb_wbc_obs",
    "lb_bilirubin_missing", "lb_creatinine_missing", "lb_lactate_missing", "lb_pao2_missing",
    "lb_ph_missing", "lb_platelet_missing", "lb_wbc_missing"]


def test_ph_pao2_from_chartevents_layout_unchanged():
    """v2.1 F9: lb_ph_* / lb_pao2_* come from chartevents 223830 / 220224; the
    labevents 50820 / 50821 rows are ignored; names/order/dtypes unchanged."""
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(f"{tmp}/icu"); os.makedirs(f"{tmp}/hosp")
        P = md._paths(md.CFG(mimic_iv_dir=tmp))
        t0 = pd.Timestamp("2100-01-01 00:00")
        df = pd.DataFrame({"stay_id": np.repeat([11, 12], 6), "subject_id": np.repeat([101, 102], 6),
                           "hadm_id": np.repeat([1001, 1002], 6), "grid": np.tile(np.arange(6), 2)})
        df["baseline_time"] = t0 + pd.to_timedelta(np.where(df.stay_id == 11, 0, 24), unit="h")
        df["outtime"] = df["baseline_time"] + pd.Timedelta(hours=6)
        T = lambda st, h: str(t0 + pd.Timedelta(hours=(0 if st == 11 else 24) + h, minutes=7))
        ch, lb = [], []
        for st, subj, hadm in ((11, 101, 1001), (12, 102, 1002)):
            for it, v in ((220045, 80.0), (220050, 120.0), (220739, 3), (223900, 4), (223901, 5)):
                ch += [(st, T(st, h), it, v + h, "") for h in (0, 2)]
            ch += [(st, T(st, 1), 223830, 7.31, ""), (st, T(st, 3), 223830, 7.42, ""),
                   (st, T(st, 0), 220224, 85.0, "mmHg")]
            lb += [(subj, hadm, 50820, T(st, 1), 6.9, ""), (subj, hadm, 50820, T(st, 5), 7.0, ""),
                   (subj, hadm, 50821, T(st, 2), 444.0, "mmHg")]           # must NOT be used
            lb += [(subj, hadm, it, T(st, 1), v, "") for it, v in
                   ((50813, 2.0), (50912, 1.1), (50885, 0.8), (51301, 9.0), (51265, 200.0))]
        pd.DataFrame(ch, columns=["stay_id", "charttime", "itemid", "valuenum", "valueuom"]) \
            .to_csv(P["CHARTEVENTS_PATH"], index=False)
        pd.DataFrame(lb, columns=["subject_id", "hadm_id", "itemid", "charttime", "valuenum", "valueuom"]) \
            .to_csv(P["LABEVENTS_PATH"], index=False)
        imap = {"itemid_to_vital": {220045: "hr", 220050: "sbp", 220739: "gcs_eye",
                                    223900: "gcs_verbal", 223901: "gcs_motor"},
                "itemid_to_chart_lab": {223830: "ph", 220224: "pao2"},
                "itemid_to_lab": {50813: "lactate", 50912: "creatinine", 50885: "bilirubin",
                                  51301: "wbc", 51265: "platelet"}}
        out = md.add_measurements(df, md.CFG(mimic_iv_dir=tmp, chunksize=5), P, imap)
    assert list(out.columns) == LAYOUT_BEFORE_F9, list(out.columns)
    assert str(out["lb_ph_last"].dtype) == "float64" and str(out["lb_ph_obs"].dtype) == "int8"
    assert str(out["lb_ph_missing"].dtype) == "int8" and str(out["vs_gcs_last"].dtype) == "float32"
    v = out.set_index(["stay_id", "grid"])
    assert v.loc[(11, 1), "lb_ph_last"] == 7.31 and v.loc[(12, 3), "lb_ph_last"] == 7.42
    assert v.loc[(11, 0), "lb_pao2_last"] == 85.0
    assert v["lb_ph_last"].dropna().isin([7.31, 7.42]).all()               # never 6.9 / 7.0
    assert v["lb_pao2_last"].dropna().eq(85.0).all()                       # never 444
    assert v.loc[(11, 5), "lb_ph_missing"] == 1 and v["lb_ph_obs"].sum() == 4


def test_audit_mimic_rebuild():
    sys.path.insert(0, os.path.join(CODE, "tools"))
    import audit_mimic_rebuild as au
    rng = np.random.default_rng(0)
    n = 300
    old = pd.DataFrame({"stay_id": np.repeat(np.arange(30), 10), "grid": np.tile(np.arange(10), 30),
                        "y_death_nextgrid": rng.integers(0, 2, n), "mask_death_valid_aligned": 1,
                        "vs_hr_last": rng.normal(80, 5, n), "vs_hr_obs": 1, "vs_hr_missing": 0})
    new = old.sample(frac=1.0, random_state=1).copy()             # row order must not matter
    new.loc[new.index[:30], "vs_hr_last"] += 1.0                  # measurements may change
    fails, lines = au.audit(old, new)
    assert not fails and any("| vs_hr |" in x and "0.1000" in x for x in lines), (fails, lines)
    bad = new.copy(); bad.loc[bad.index[0], "y_death_nextgrid"] ^= 1   # labels may not
    fails, _ = au.audit(old, bad)
    assert fails and "y_death_nextgrid" in fails[0]
    fails, _ = au.audit(old, new.iloc[1:])
    assert any("row count" in f for f in fails)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"[ok] {fn.__name__}")
    print(f"all {len(fns)} itemid-map tests passed")

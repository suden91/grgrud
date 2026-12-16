#!/usr/bin/env bash
# tests/e2e_cpu.sh — CPU end-to-end run of the WHOLE v2 pipeline on synthetic data
# (sim_generate.py), with patients that have 1-3 stays so the patient-level
# splitting is exercised. Checks plumbing only (shapes, files, splits, stats
# code paths) — the numbers are meaningless. ~40 min on a CPU (reference run: 41 min).
#   usage (code root):  bash tests/e2e_cpu.sh [workdir]
set -euo pipefail
CODE="$(cd "$(dirname "$0")/.." && pwd)"
W="${1:-/tmp/grgrud_e2e}"; mkdir -p "$W"
cd "$CODE"
python sim_generate.py --n_stays 700 --dynamics dynamic --shift 0 --coding mimic --seed 11 --out "$W/dev_raw.parquet"
python sim_generate.py --n_stays 350 --dynamics dynamic --shift 0.75 --coding eicu --seed 12 \
  --stay_id_offset 1000000 --out "$W/eicu.parquet"
python - "$W" <<'PY'
import sys, numpy as np, pandas as pd
w = sys.argv[1]; d = pd.read_parquet(f"{w}/dev_raw.parquet"); rng = np.random.default_rng(0)
st = d.stay_id.unique(); subj = np.repeat(np.arange(len(st)), rng.integers(1, 4, len(st)))[:len(st)]
d["subject_id"] = d.stay_id.map(dict(zip(st, 50000 + subj))).astype("int64")
d.to_parquet(f"{w}/mimic.parquet", index=False)
print("synthetic dev:", len(st), "stays /", d.subject_id.nunique(), "patients")
# v2.1 F6: eICU patient table (patientunitstayid -> uniquepid), patients with 1-3 stays
e = pd.read_parquet(f"{w}/eicu.parquet"); est = np.sort(e.stay_id.unique())
pid = np.repeat(np.arange(len(est)), rng.integers(1, 4, len(est)))[:len(est)]
pd.DataFrame({"patientunitstayid": est, "uniquepid": [f"{100 + i // 1000:03d}-{i:05d}" for i in pid]}) \
  .to_csv(f"{w}/eicu_patient.csv", index=False)
print("synthetic eICU:", len(est), "stays /", len(np.unique(pid)), "patients")
# v2.1 F7: synthetic hospitals (5) so the hospital stage runs in e2e for the first time
e["hospitalid"] = e.stay_id.map(dict(zip(est, rng.integers(1, 6, len(est))))).astype("int64")
e.to_parquet(f"{w}/eicu.parquet", index=False)
PY
export ROOT="$W/art" MIMIC_PARQUET="$W/mimic.parquet" EICU_PARQUET="$W/eicu.parquet"
export EICU_PATIENT_TABLE="$W/eicu_patient.csv"
export HOSP_MIN_STAYS=20 HOSP_MIN_DEATH_STAYS=2    # tiny synthetic cohort (real run: 300 / 10)
export DEVICE=cpu EXTRA_TRAIN="--epochs 2" N_TRIALS=2 SEEDS="1 2" N_BOOT=30 SHIFT_N_BOOT=30
export FIG_N_BOOT=20 JOBS=2 HPO_PRUNE=0 INTERNAL_TEST_FRAC=0.25 STRATA_TOL=0.12
./run_pipeline.sh folds smoke hpo seeds export recalib metrics compare shift hospital plots collect
python - "$ROOT" <<'PY'
import json, sys, glob, os
r = sys.argv[1]
for f in sorted(glob.glob(f"{r}/cv_*/summary_seed_1.json")):
    s = json.load(open(f)); d = s.get("input_decay")
    assert s["internal_test"] is not None, f
    assert s["final_training"]["split_unit"] == "patient", f
    assert d is None or d["W_gamma_x"]["n_exact_zero"] == 0, f
for f in ("compare/internal/paired_vs_grgrud_markov.json", "compare/external/paired_vs_grgrud_markov.json",
          "compare/shift_interaction.json", "metrics/recalib_params.json",
          "paper_numbers/paper_numbers.md"):
    assert os.path.exists(f"{r}/{f}"), f
meta = json.load(open(f"{r}/folds/meta.json"))["cv"]     # v2.1 F1 / F6
assert meta["split_method"].startswith("StratifiedGroupKFold(shuffle=False)") and meta["sklearn_version"]
assert meta["cluster_unit"] == {"internal": "subject_id", "external": "uniquepid"}, meta["cluster_unit"]
for sp in ("internal", "external"):                      # v2.1 F6: patient-level bootstrap
    for f in (f"compare/{sp}/paired_vs_grgrud_markov.json", f"compare/{sp}/paired_grud_fc_vs_grud.json",
              f"metrics/{sp}/per_model_metrics.json"):
        c = json.load(open(f"{r}/{f}"))
        assert c["cluster_unit"] == "patient" and c["method"].startswith(("paired patient-level", "patient-level")), f
    c = json.load(open(f"{r}/compare/{sp}/paired_vs_grgrud_markov.json"))["comparisons"][0]
    assert c["n_clusters"] < c["n_stays"], (sp, c["n_clusters"], c["n_stays"])
sh = json.load(open(f"{r}/compare/shift_interaction.json"))
assert sh["cluster_unit"] == "patient"
assert all(row[sp]["info"]["n_clusters"] < row[sp]["info"]["n_stays"] for row in sh["rows"] for sp in ("internal", "external"))
for sp in ("internal", "external"):                      # v2.1 F8: CITL everywhere (incl. recalibrated)
    for f in (f"compare/{sp}/paired_vs_grgrud_markov.json", f"compare/{sp}/paired_grgrud_markov_vs_grud_platt.json"):
        c = json.load(open(f"{r}/{f}"))["comparisons"][0]
        assert all(k in c for k in ("citl_base", "citl_base_ci_lo", "citl_other", "citl_other_ci_hi")), f
    m = json.load(open(f"{r}/metrics/{sp}/per_model_metrics.json"))["models"]
    assert all("citl" in v and "citl_ci_lo" in v for v in m.values()) and "grud_platt" in m
assert "CITL" in open(f"{r}/paper_numbers/paper_numbers.md").read()
hs = json.load(open(f"{r}/figs/external/hospital_strata_summary.json"))   # v2.1 F7
assert os.path.exists(f"{r}/figs/external/hospital_strata_by_hospital.csv") and hs["n_hospitals"] >= 1
assert hs["inclusion"]["min_death_stays"] == 2 and hs["inclusion"]["min_pos_timepoints"] == 0
for sp in ("internal", "external"):                      # v2.1 F5: H3(c)
    c = json.load(open(f"{r}/compare/{sp}/paired_grud_fc_vs_grud.json"))
    assert c["family"] == "H3c_exploratory" and c["multiplicity"] == "none", c["family"]
    assert "d_auprc_p_bonf" not in c["comparisons"][0]
assert "H3(c)" in open(f"{r}/paper_numbers/paper_numbers.md").read()
print("[e2e] OK — all v2 artifacts present and invariants hold")
PY

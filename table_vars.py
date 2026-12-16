#!/usr/bin/env python3
"""table_vars.py — Table 2 (tab:vars) numbers from the fold parquets: variable distributions per split.

Usage (server):
    source ~/venvs/grgrud/bin/activate
    python table_vars.py --root artifacts_v2 --out artifacts_v2/metrics/table_vars.json [--tex artifacts_v2/metrics/table_vars.tex]

Same inputs as table1_cohort.py:
    development   = folds/cv/fold_0/train.parquet + val.parquet
    internal_test = folds/internal/test.parquet
    external_test = folds/external/test.parquet
Per split:
  stay level  (one row per stay_id): age median (Q1, Q3); male %; icu_los_hours median (Q1, Q3)
  time level  (ALL hourly grid rows, not only valid time points): for each of the 16 observation
              variables, observation rate % = mean(<var>_obs) and median (Q1, Q3) of <var>_last
              over rows with <var>_obs == 1.
Checks printed and stored in the json:
  * units: the fold parquets hold the builder's output BEFORE standardisation (prepare_external_fold.py
    only selects/writes columns; model_base.load_fold_bundle_v12 fits the standardiser at training time).
    Temperature is converted to °C and FiO2 to a fraction in make_data_{mimic4,eicu}.py; min/max of
    every variable are printed so the units can be eyeballed (temp 25-45, fio2 <= 1).
  * sum of the 16 observation rates on fold_0 TRAIN + 1 (u__hours_since_admit, always observed)
    must reproduce sum(obs_rate)=7.431 / alpha_o=0.1346 of the training log (model_base._obs_rate_from_mask
    averages the mask over all rows of the training frame).
"""
import argparse, json, os
import numpy as np
import pandas as pd

VARS = ["vs_hr", "vs_rr", "vs_spo2", "vs_temp", "vs_sbp", "vs_dbp", "vs_map", "vs_fio2", "vs_gcs",
        "lb_lactate", "lb_creatinine", "lb_bilirubin", "lb_wbc", "lb_platelet", "lb_ph", "lb_pao2"]
# display name, unit, decimals for median/quartiles  (units = what the builders store; check min/max)
META = {
    "vs_hr":        ("Heart rate", "/min", 0),
    "vs_rr":        ("Respiratory rate", "/min", 0),
    "vs_spo2":      ("SpO$_2$", "\\%", 0),
    "vs_temp":      ("Temperature", "\\textdegree C", 1),
    "vs_sbp":       ("Systolic BP", "mmHg", 0),
    "vs_dbp":       ("Diastolic BP", "mmHg", 0),
    "vs_map":       ("Mean arterial pressure", "mmHg", 0),
    "vs_fio2":      ("FiO$_2$", "fraction", 2),
    "vs_gcs":       ("Glasgow Coma Scale", "", 0),
    "lb_lactate":   ("Lactate", "mmol/L", 1),
    "lb_creatinine":("Creatinine", "mg/dL", 1),
    "lb_bilirubin": ("Bilirubin", "mg/dL", 1),
    "lb_wbc":       ("White blood cells", "$10^{9}$/L", 1),
    "lb_platelet":  ("Platelets", "$10^{9}$/L", 0),
    "lb_ph":        ("pH", "", 2),
    "lb_pao2":      ("PaO$_2$", "mmHg", 0),
}
STATIC = ["stay_id", "grid", "age", "gender", "icu_los_hours", "u__hours_since_admit"]
COLS = STATIC + [f"{v}_last" for v in VARS] + [f"{v}_obs" for v in VARS]
SPLITS = ["development", "internal_test", "external_test"]
SPLIT_HDR = {"development": "Development", "internal_test": "Internal test", "external_test": "External test"}


def q(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return {"n": 0, "median": None, "q1": None, "q3": None, "min": None, "max": None}
    return {"n": int(s.size), "median": float(s.median()), "q1": float(s.quantile(0.25)),
            "q3": float(s.quantile(0.75)), "min": float(s.min()), "max": float(s.max())}


def split_stats(df):
    st = df.drop_duplicates("stay_id")
    g = st["gender"].astype(str)
    out = {
        "n_stays": int(st.shape[0]),
        "n_grid_rows": int(df.shape[0]),
        "stay": {
            "age": q(st["age"]),
            # denominator = stays with a recorded sex (M/F); "__NA__" (eICU unknown/other) counted separately
            "male_pct": round(100 * float((g == "M").sum() / max(1, int(g.isin(["M", "F"]).sum()))), 1),
            "gender_unknown_stays": int((~g.isin(["M", "F"])).sum()),
            "gender_counts": {k: int(v) for k, v in g.value_counts().items()},
            "icu_los_hours": q(st["icu_los_hours"]),
        },
        "time": {},
    }
    for v in VARS:
        obs = pd.to_numeric(df[f"{v}_obs"], errors="coerce").fillna(0) > 0.5
        vals = df.loc[obs, f"{v}_last"]
        d = q(vals)
        d["obs_rate_pct"] = round(100 * float(obs.mean()), 2)
        d["obs_rate"] = float(obs.mean())
        out["time"][v] = d
    return out


def fmt(x, nd):
    return "--" if x is None else f"{x:.{nd}f}"


def tex_rows(res):
    L = []
    def cell3(fn):
        return " & ".join(fn(res[sp]) for sp in SPLITS)
    L.append("\t\t\t\\multicolumn{4}{@{}l}{\\textit{Stay level}} \\\\")
    L.append("\t\t\tICU stays & " + cell3(lambda r: f"{r['n_stays']:,}") + " \\\\")
    L.append("\t\t\tAge (years), median (Q1, Q3) & " + cell3(lambda r: f"{fmt(r['stay']['age']['median'],0)} ({fmt(r['stay']['age']['q1'],0)}, {fmt(r['stay']['age']['q3'],0)})") + " \\\\")
    L.append("\t\t\tMale (\\%) & " + cell3(lambda r: f"{r['stay']['male_pct']:.1f}") + " \\\\")
    L.append("\t\t\tICU length of stay (h), median (Q1, Q3) & " + cell3(lambda r: f"{fmt(r['stay']['icu_los_hours']['median'],1)} ({fmt(r['stay']['icu_los_hours']['q1'],1)}, {fmt(r['stay']['icu_los_hours']['q3'],1)})") + " \\\\")
    L.append("\t\t\t\\addlinespace[2pt]")
    L.append("\t\t\t\\multicolumn{4}{@{}l}{\\textit{Time-point level (hourly grid rows): observed rate (\\%) / median (Q1, Q3) of observed values}} \\\\")
    L.append("\t\t\tHourly grid rows & " + cell3(lambda r: f"{r['n_grid_rows']:,}") + " \\\\")
    for v in VARS:
        name, unit, nd = META[v]
        label = name + (f" ({unit})" if unit else "")
        L.append(f"\t\t\t{label} & " + cell3(lambda r, v=v, nd=nd: f"{fmt(r['time'][v]['median'],nd)} ({fmt(r['time'][v]['q1'],nd)}, {fmt(r['time'][v]['q3'],nd)})") + " \\\\")
        L.append("\t\t\t\\quad observed (\\%) & " + cell3(lambda r, v=v: f"{r['time'][v]['obs_rate_pct']:.1f}") + " \\\\")
    return "\n".join(L)


def tex_table(res):
    body = tex_rows(res)
    return ("\\begin{table}[!htbp]\n\t\\centering\n\t\\begin{threeparttable}\n"
            "\t\t\\caption{Distribution of the input variables by data split}\n\t\t\\label{tab:vars}\n\t\t\\widetabfont\n"
            "\t\t\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}lccc@{}}\n\t\t\t\\toprule\n"
            "\t\t\t & " + " & ".join(SPLIT_HDR[sp] for sp in SPLITS) + " \\\\\n\t\t\t\\midrule\n"
            + body + "\n\t\t\t\\bottomrule\n\t\t\\end{tabular*}\n"
            "\t\t\\begin{tablenotes}[flushleft]\\footnotesize\n"
            "\t\t\t\\item Development = HPO train + validation of MIMIC-IV (fold 0); internal test = MIMIC-IV held-out test; external test = eICU-CRD. "
            "Male (\\%) is among stays with a recorded sex. Observed rate is the share of hourly grid rows (all rows, including those before 4 h) in which the variable was recorded; "
            "medians and quartiles are over recorded values only (no carry-forward). Values are in the stored units before standardisation.\n"
            "\t\t\\end{tablenotes}\n\t\\end{threeparttable}\n\\end{table}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="artifacts_v2")
    ap.add_argument("--out", default=None, help="json path (e.g. artifacts_v2/metrics/table_vars.json)")
    ap.add_argument("--tex", default=None, help="optional path for the LaTeX table (also printed)")
    ap.add_argument("--expect_sum_obs", type=float, default=7.431, help="sum(obs_rate) from the training log")
    a = ap.parse_args()
    F = os.path.join(a.root, "folds")

    def rd(p):
        path = os.path.join(F, p)
        df = pd.read_parquet(path)
        missing = [c for c in COLS if c not in df.columns]
        if missing:
            raise SystemExit(f"{path}: missing columns {missing}")
        return df[COLS]

    tr, va = rd("cv/fold_0/train.parquet"), rd("cv/fold_0/val.parquet")
    it, ex = rd("internal/test.parquet"), rd("external/test.parquet")
    frames = {"development": pd.concat([tr, va], ignore_index=True), "internal_test": it, "external_test": ex}
    res = {sp: split_stats(df) for sp, df in frames.items()}

    # ---- check 1: units (raw, converted) — print min/max of every variable per split
    print("[units] fold parquets are the builders' output before standardisation (standardiser is fitted in model_base at train time)")
    print("[units] expected: vs_temp within 25-45 (°C), vs_fio2 within 0.1-1.0 (fraction); all others in clinical units")
    print(f"{'variable':14s} " + " | ".join(f"{sp:>26s}" for sp in SPLITS))
    unit_flags = []
    for v in VARS:
        print(f"{v:14s} " + " | ".join(f"[{fmt(res[sp]['time'][v]['min'],2)}, {fmt(res[sp]['time'][v]['max'],2)}] n={res[sp]['time'][v]['n']:,}" for sp in SPLITS))
        for sp in SPLITS:
            mx = res[sp]["time"][v]["max"]; mn = res[sp]["time"][v]["min"]
            if v == "vs_temp" and mx is not None and (mx > 46 or mn < 24):
                unit_flags.append(f"{sp}: vs_temp range [{mn:.1f}, {mx:.1f}] not °C-like")
            if v == "vs_fio2" and mx is not None and mx > 1.0:
                unit_flags.append(f"{sp}: vs_fio2 max {mx:.2f} > 1 (percent, not fraction?)")
    for f in unit_flags:
        print("[WARN]", f)
    if not unit_flags:
        print("[units] OK — temperature in °C, FiO2 as a fraction in all splits")

    # ---- check 2: sum of observation rates on fold_0 TRAIN (+1 for u__hours_since_admit) vs the training log
    u_all = tr["u__hours_since_admit"].notna().mean()
    rates = {v: float((pd.to_numeric(tr[f"{v}_obs"], errors="coerce").fillna(0) > 0.5).mean()) for v in VARS}
    s16 = sum(rates.values()); s17 = s16 + float(u_all)
    alpha_o = 1.0 / s17
    print(f"[alpha_o] fold_0 train: sum of 16 obs rates = {s16:.4f}; u__hours_since_admit observed = {u_all:.4f}; "
          f"sum over 17 = {s17:.4f} -> alpha_o = {alpha_o:.6g}  (log: sum=7.431, alpha_o=0.134569; expected {a.expect_sum_obs})")
    sum_ok = abs(s17 - a.expect_sum_obs) < 0.0015
    print("[alpha_o]", "OK — matches the training log / Sec. 4.2" if sum_ok else "MISMATCH — check which rows the log averaged over")
    print(f"[alpha_o] mean obs rate per variable (17) = {100*s17/17:.1f}%  (paper: 43.7%)")

    # ---- print the per-split summary
    for sp in SPLITS:
        r = res[sp]
        print(f"\n== {sp}: stays={r['n_stays']:,} rows={r['n_grid_rows']:,} | age {fmt(r['stay']['age']['median'],0)} "
              f"({fmt(r['stay']['age']['q1'],0)}, {fmt(r['stay']['age']['q3'],0)}) | male {r['stay']['male_pct']}% {r['stay']['gender_counts']} | "
              f"LOS h {fmt(r['stay']['icu_los_hours']['median'],1)} ({fmt(r['stay']['icu_los_hours']['q1'],1)}, {fmt(r['stay']['icu_los_hours']['q3'],1)})")
        for v in VARS:
            d = r["time"][v]; nd = META[v][2]
            print(f"   {v:14s} obs={d['obs_rate_pct']:6.2f}%  median {fmt(d['median'],nd)} ({fmt(d['q1'],nd)}, {fmt(d['q3'],nd)})")

    out = {
        "source": "folds/cv/fold_0/{train,val}.parquet (development), folds/internal/test.parquet, folds/external/test.parquet",
        "units_note": ("values are the builders' output before standardisation; temperature converted to °C and FiO2 to a "
                       "fraction in make_data_*.py; no carry-forward (medians over rows with <var>_obs==1)"),
        "units_ok": not unit_flags, "unit_warnings": unit_flags,
        "time_level_basis": "all hourly grid rows (including rows before 4 h, i.e. not restricted to valid time points)",
        "alpha_o_check": {"split": "fold_0 train", "sum_obs_rate_16": s16, "u_hours_observed_rate": float(u_all),
                          "sum_obs_rate_17": s17, "alpha_o": alpha_o, "expected_sum": a.expect_sum_obs, "ok": bool(sum_ok),
                          "per_variable_obs_rate_train": rates},
        "variables": {v: {"name": META[v][0], "unit": META[v][1].replace("\\%", "%").replace("\\textdegree ", "°"), "decimals": META[v][2]} for v in VARS},
        "splits": res,
    }
    tex = tex_table(res)
    print("\n% ---- tab:vars (LaTeX)\n" + tex)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
        print("[saved]", a.out)
    if a.tex:
        os.makedirs(os.path.dirname(a.tex) or ".", exist_ok=True)
        open(a.tex, "w", encoding="utf-8").write(tex + "\n")
        print("[saved]", a.tex)


if __name__ == "__main__":
    main()

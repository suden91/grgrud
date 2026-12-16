#!/usr/bin/env python3
"""tools/make_tables.py — regenerate the result tables of the manuscript from the pipeline json files.

Reproduces Table 3-6 of grgrud_main_1016.tex (2026-10-17) EXACTLY as they stand:
  Table 3 tab:main_int, Table 4 tab:main_ext  per-model metrics
  Table 5 tab:paired                          paired differences (reference GR-GRU-D)
  Table 6 tab:recalib                         Brier/ECE before and after Platt + paired differences
Formatting: unscaled values 3 decimals (AUPRC, AUROC, dAUPRC, seed SD); scaled columns x10^3 with
2 decimals (Brier, ECE, dAUROC, dBrier, dECE). Every number is rounded ONCE from the raw json.

Multiplicity: the confirmatory family is GR-GRU-D vs. the three reported comparators (GRU-D,
GRU-D-FC, CW-LSTM), so the adjusted p used for the table marks is p_adj = min(1, 3 * p_raw),
computed here from the raw two-sided p (`d_<metric>_p`); it equals the pipeline json's
`d_<metric>_p_bonf` (compare stage, Bonferroni x3).

Input layouts (choose one):
  --root artifacts_v2            pipeline layout written by run_pipeline.sh (default)
  --results_dir <dir>            flat copy: metrics_{sp}.json, paired_vs_grgrud_markov_{sp}.json,
                                 h3c_{sp}.json, paired_grgrud_markov[_platt]_vs_grud_platt_{sp}.json,
                                 per_model_metrics_platt_{sp}.json
Usage:
  python tools/make_tables.py --tex paper/grgrud_main.tex            # check: print differences
  python tools/make_tables.py --tex paper/grgrud_main.tex --write    # replace the four tables (backup .bak)
  python tools/make_tables.py --print                                # print the four tables to stdout
"""
import argparse, json, re, shutil, sys, difflib
def WARN(msg): print("[WARN] "+msg, file=sys.stderr)
import os
SP = ("internal", "external")
_ap0 = argparse.ArgumentParser(add_help=False)
_ap0.add_argument("--root", default="artifacts_v2"); _ap0.add_argument("--results_dir", default=None)
_a0, _ = _ap0.parse_known_args()
def _path(f):
    if _a0.results_dir: return os.path.join(_a0.results_dir, f)
    for sp in SP:
        m = {f"metrics_{sp}.json": f"metrics/{sp}/per_model_metrics.json",
             f"paired_vs_grgrud_markov_{sp}.json": f"compare/{sp}/paired_vs_grgrud_markov.json",
             f"h3c_{sp}.json": f"compare/{sp}/paired_grud_fc_vs_grud.json",
             f"paired_grgrud_markov_vs_grud_platt_{sp}.json": f"compare/{sp}/paired_grgrud_markov_vs_grud_platt.json",
             f"paired_grgrud_markov_platt_vs_grud_platt_{sp}.json": f"compare/{sp}/paired_grgrud_markov_platt_vs_grud_platt.json",
             f"per_model_metrics_platt_{sp}.json": f"metrics/{sp}/per_model_metrics_platt.json"}
        if f in m: return os.path.join(_a0.root, m[f])
    raise KeyError(f)
J = lambda f: json.load(open(_path(f), encoding="utf-8"))
M = {sp: J(f"metrics_{sp}.json")["models"] for sp in SP}
P = {sp: {c["other"].replace("preds_", ""): c for c in J(f"paired_vs_grgrud_markov_{sp}.json")["comparisons"]} for sp in SP}
H3 = {sp: J(f"h3c_{sp}.json")["comparisons"][0] for sp in SP}
H4 = {sp: {"raw": J(f"paired_grgrud_markov_vs_grud_platt_{sp}.json")["comparisons"][0],
           "both": J(f"paired_grgrud_markov_platt_vs_grud_platt_{sp}.json")["comparisons"][0]} for sp in SP}
def _pl(sp):
    try: return J(f"per_model_metrics_platt_{sp}.json")["models"]["grgrud_markov_platt"]
    except (OSError, KeyError): return M[sp]["grgrud_markov_platt"]   # v2.2: platt arms are in per_model_metrics.json
PL = {sp: _pl(sp) for sp in SP}
NAME = {"grud": "GRU-D", "grud_fc": "GRU-D-FC", "grgrud_markov": "GR-GRU-D", "cwlstm": "CW-LSTM"}
MODELS = ("grud", "grud_fc", "grgrud_markov", "cwlstm")
MET = ("auprc", "auroc", "brier", "ece")
BS = "\\"
a3 = lambda x: f"{x:.3f}"; s3 = lambda x: f"{x:+.3f}"
k2 = lambda x: f"{x*1e3:.2f}"; ks2 = lambda x: f"{x*1e3:+.2f}"

def ece_of(sp, k):
    if k == "grgrud_markov":
        c = P[sp]["grud"]; return c["ece_base"], c["ece_base_ci_lo"], c["ece_base_ci_hi"]
    c = P[sp][k]; return c["ece_other"], c["ece_other_ci_lo"], c["ece_other_ci_hi"]
def mark_main(p):   # Bonferroni x3 (GRU-D, GRU-D-FC, CW-LSTM)
    pa = min(1, 3 * p); return "\\rlap{$^{*}$}" if pa < 0.01 else ("\\rlap{$^{\\dagger}$}" if pa < 0.05 else "")
def mark_raw(p):
    return "\\rlap{$^{\\ddagger}$}" if p < 0.001 else ("\\rlap{$^{\\S}$}" if p < 0.05 else "")
def bold(x): return BS + "textbf{" + x + "}"

def main_table(sp, lab, cap):
    L = []
    BEST = {}
    for j, (fn, best) in enumerate(((a3, max), (a3, max), (k2, min))):   # bold = strictly best at shown precision
        key = ("pr_auc", "roc_auc", "brier")[j]; vals = {k: float(fn(M[sp][k][key])) for k in MODELS}
        b = best(vals, key=vals.get); BEST[j] = b if list(vals.values()).count(vals[b]) == 1 else None
        if BEST[j] != "grgrud_markov": WARN(f"{sp} {key}: GR-GRU-D is not strictly best ({vals}); bold goes to {BEST[j]}")
    for k in MODELS:
        m = M[sp][k]; e = ece_of(sp, k)
        cols = [(a3, m["pr_auc"], m["pr_auc_ci_lo"], m["pr_auc_ci_hi"]), (a3, m["roc_auc"], m["roc_auc_ci_lo"], m["roc_auc_ci_hi"]),
                (k2, m["brier"], m["brier_ci_lo"], m["brier_ci_hi"]), (k2,) + tuple(e)]
        bk = k == "grgrud_markov"; nm = bold(NAME[k]) if bk else NAME[k]
        L.append("\t\t\t" + nm + " & " + " & ".join((bold(f(v)) if (j < 3 and BEST[j] == k) else f(v)) for j, (f, v, lo, hi) in enumerate(cols)) + " " + BS * 2)
        L.append("\t\t\t & " + " & ".join("(" + f(lo) + ", " + f(hi) + ")" for (f, v, lo, hi) in cols) + " " + BS * 2)
    sd = ", ".join(NAME[k] + " " + f"{M[sp][k]['pr_auc_seed_std']:.3f}" for k in MODELS)
    X = BS + "times10^{3}"
    return ("\\begin{table}[!htbp]\n\t\\centering\n\t\\begin{threeparttable}\n"
            "\t\t\\caption{" + cap + "}\n\t\t\\label{" + lab + "}\n\t\t\\cistabfont\n\t\t\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}lcccc@{}}\n\t\t\t\\toprule\n"
            "\t\t\tModel & AUPRC & AUROC & Brier ($" + X + "$) & ECE ($" + X + "$) \\\\\n\t\t\t\\midrule\n" + "\n".join(L) + "\n\t\t\t\\bottomrule\n\t\t\\end{tabular*}\n"
            "\t\t\\begin{tablenotes}[flushleft]\\footnotesize\n"
            "\t\t\t\\item Values are seed means with percentile 95\\% confidence intervals from the patient-level bootstrap in parentheses. Standard deviation of AUPRC across the five seeds: " + sd + ".\n"
            "\t\t\\end{tablenotes}\n\t\\end{threeparttable}\n\\end{table}")

F = {"auprc": s3, "auroc": ks2, "brier": ks2, "ece": ks2}
C = {"auprc": a3, "auroc": lambda x: f"{x*1e3:.2f}", "brier": lambda x: f"{x*1e3:.2f}", "ece": lambda x: f"{x*1e3:.2f}"}
def drow(label, c, mk):
    a = "\t\t\t" + label + " & " + " & ".join("$" + F[m](c["d_" + m]) + "$" + mk(c["d_" + m + "_p"]) for m in MET) + " " + BS * 2
    b = "\t\t\t & " + " & ".join("($" + C[m](c["d_" + m + "_ci_lo"]) + "$, $" + C[m](c["d_" + m + "_ci_hi"]) + "$)" for m in MET) + " " + BS * 2
    return a + "\n" + b
def paired_table():
    L = []
    for sp, tt in (("internal", "Internal test set (MIMIC-IV)"), ("external", "External test set (eICU-CRD)")):
        if sp == "external": L.append("\t\t\t\\addlinespace[2pt]")
        L.append("\t\t\t\\multicolumn{5}{@{}l}{\\textit{" + tt + "}} \\\\")
        for k in ("grud", "grud_fc", "cwlstm"): L.append(drow(NAME[k], P[sp][k], mark_main))
        for m in MET:
            if not H3[sp]["d_" + m + "_p"] < 0.001: WARN(f"H3c {sp} {m}: p={H3[sp]['d_'+m+'_p']:.4g} >= 0.001 -> table note must define the mark used")
        L.append(drow("GRU-D-FC vs.\\ GRU-D\\tnote{a}", H3[sp], mark_raw))
    X = "($\\times10^{3}$)"
    return ("\\begin{table}[!htbp]\n\t\\centering\n\t\\begin{threeparttable}\n"
            "\t\t\\caption{Paired patient-level bootstrap differences}\n\t\t\\label{tab:paired}\n\t\t\\widetabfont\n"
            "\t\t\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}lcccc@{}}\n\t\t\t\\toprule\n"
            "\t\t\tCompared with & $\\Delta$AUPRC & $\\Delta$AUROC " + X + " & $\\Delta$Brier " + X + " & $\\Delta$ECE " + X + " \\\\\n\t\t\t\\midrule\n"
            + "\n".join(L) + "\n\t\t\t\\bottomrule\n\t\t\\end{tabular*}\n\t\t\\begin{tablenotes}[flushleft]\\footnotesize\n"
            "\t\t\t\\item Differences are GR-GRU-D minus the compared model, with patient-level bootstrap 95\\% confidence intervals ($B=5{,}000$); positive $\\Delta$AUPRC and $\\Delta$AUROC and negative $\\Delta$Brier and $\\Delta$ECE favour GR-GRU-D. "
            "$^{*}$ Bonferroni-adjusted $p<0.01$ (three comparisons per metric); $^{\\dagger}$ adjusted $p<0.05$; $^{\\ddagger}$ unadjusted $p<0.001$.\n"
            "\t\t\t\\item[a] GRU-D-FC minus GRU-D; exploratory, outside the Bonferroni family.\n"
            "\t\t\\end{tablenotes}\n\t\\end{threeparttable}\n\\end{table}")

def recalib_table():
    def mrow(name, vals):
        return ("\t\t\t" + name + " & " + " & ".join(k2(v[0]) for v in vals) + " \\\\\n"
                "\t\t\t & " + " & ".join("(" + k2(v[1]) + ", " + k2(v[2]) + ")" for v in vals) + " \\\\")
    def bv(sp, src):
        if src == "grud": m = M[sp]["grud"]; return (m["brier"], m["brier_ci_lo"], m["brier_ci_hi"]), ece_of(sp, "grud")
        if src == "grgrud_markov": m = M[sp]["grgrud_markov"]; return (m["brier"], m["brier_ci_lo"], m["brier_ci_hi"]), ece_of(sp, "grgrud_markov")
        if src == "grud_platt":
            m = M[sp]["grud_platt"]; c = H4[sp]["raw"]
            return (m["brier"], m["brier_ci_lo"], m["brier_ci_hi"]), (c["ece_other"], c["ece_other_ci_lo"], c["ece_other_ci_hi"])
        if src == "grgrud_markov_platt":
            m = PL[sp]; c = H4[sp]["both"]
            if abs(m["brier"] - c["brier_base"]) > 1e-12: WARN(f"{sp}: GR-GRU-D+Platt Brier differs between metrics ({m['brier']}) and compare ({c['brier_base']})")
            return (m["brier"], m["brier_ci_lo"], m["brier_ci_hi"]), (c["ece_base"], c["ece_base_ci_lo"], c["ece_base_ci_hi"])
    rows = []
    for name, src in (("GRU-D", "grud"), ("GR-GRU-D", "grgrud_markov"), ("GRU-D + Platt\\tnote{a}", "grud_platt"), ("GR-GRU-D + Platt\\tnote{a}", "grgrud_markov_platt")):
        bi, ei = bv("internal", src); be, ee = bv("external", src); rows.append(mrow(name, [bi, ei, be, ee]))
    def d2(label, ci, ce, mk):
        a = "\t\t\t" + label + " & " + " & ".join("$" + ks2(c["d_" + m]) + "$" + mk(c["d_" + m + "_p"]) for c in (ci, ce) for m in ("brier", "ece")) + " \\\\"
        b = "\t\t\t & " + " & ".join("($" + f"{c['d_'+m+'_ci_lo']*1e3:.2f}" + "$, $" + f"{c['d_'+m+'_ci_hi']*1e3:.2f}" + "$)" for c in (ci, ce) for m in ("brier", "ece")) + " \\\\"
        return a + "\n" + b
    rows.append("\t\t\t\\addlinespace[2pt]\n\t\t\t\\multicolumn{5}{@{}l}{\\textit{Paired differences (reference model: GR-GRU-D)}} \\\\")
    rows.append(d2("vs.\\ GRU-D\\tnote{b}", P["internal"]["grud"], P["external"]["grud"], mark_main))
    rows.append(d2("vs.\\ GRU-D + Platt\\tnote{c}", H4["internal"]["raw"], H4["external"]["raw"], mark_raw))
    rows.append(d2("Both + Platt\\tnote{c}", H4["internal"]["both"], H4["external"]["both"], mark_raw))
    return ("\\begin{table}[!htbp]\n\t\\centering\n\t\\begin{threeparttable}\n"
            "\t\t\\caption{Brier score and ECE before and after Platt scaling}\n\t\t\\label{tab:recalib}\n"
            "\t\t\\cistabfont\n\t\t\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}lcccc@{}}\n\t\t\t\\toprule\n"
            "\t\t\t & \\multicolumn{2}{c}{Internal test set} & \\multicolumn{2}{c}{External test set} \\\\\n\t\t\t\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
            "\t\t\tModel & Brier & ECE & Brier & ECE \\\\\n\t\t\t\\midrule\n" + "\n".join(rows) + "\n\t\t\t\\bottomrule\n\t\t\\end{tabular*}\n"
            "\t\t\\begin{tablenotes}[flushleft]\\footnotesize\n"
            "\t\t\t\\item Seed means with patient-level bootstrap 95\\% confidence intervals; all values $\\times10^{3}$. AUPRC and AUROC are omitted because Platt scaling, a monotone transformation, leaves them unchanged (Section~\\ref{sec:recalib}).\n"
            "\t\t\t\\item[a] Fitted on each seed model's early-stopping holdout.\n"
            "\t\t\t\\item[b] As in Table~\\ref{tab:paired}.\n"
            "\t\t\t\\item[c] Unadjusted single comparisons ($^{\\ddagger}$ $p<0.001$" + ("; $^{\\S}$ $p<0.05$" if "\\S}" in "\n".join(rows) else "") + "). Both + Platt: Platt-recalibrated GR-GRU-D minus Platt-recalibrated GRU-D.\n"
            "\t\t\\end{tablenotes}\n\t\\end{threeparttable}\n\\end{table}")

TABLES = {
    "tab:main_int": lambda: main_table("internal", "tab:main_int", "Internal validation on the MIMIC-IV held-out test set"),
    "tab:main_ext": lambda: main_table("external", "tab:main_ext", "External validation on eICU-CRD"),
    "tab:paired": paired_table,
    "tab:recalib": recalib_table,
}
def find_env(s, lab):
    ms = [x for x in re.finditer(r"\\begin\{table\}.*?\\end\{table\}", s, re.S) if "\\label{%s}" % lab in x.group(0)]
    if len(ms) != 1: sys.exit(f"{lab}: found {len(ms)} table environments")
    return ms[0]
if __name__ == "__main__":
    ap = argparse.ArgumentParser(parents=[_ap0]); ap.add_argument("--tex", default="grgrud_main_1016.tex")
    ap.add_argument("--write", action="store_true"); ap.add_argument("--print", action="store_true")
    a = ap.parse_args()
    if a.print:
        for lab, fn in TABLES.items(): print(f"% ---- {lab}\n" + fn() + "\n")
        sys.exit(0)
    s = open(a.tex, encoding="utf-8").read(); n_diff = 0
    for lab, fn in TABLES.items():
        new = fn(); old = find_env(s, lab).group(0)
        if new == old: print(f"[same]    {lab}")
        else:
            n_diff += 1; print(f"[differs] {lab}")
            for l in difflib.unified_diff(old.split("\n"), new.split("\n"), "tex", "json", lineterm="", n=0): print("   ", l[:200])
    if a.write and n_diff:
        shutil.copy(a.tex, a.tex + ".bak")
        for lab, fn in TABLES.items():
            m = find_env(s, lab); s = s[:m.start()] + fn() + s[m.end():]
        open(a.tex, "w", encoding="utf-8").write(s); print(f"[written] {a.tex} (backup {a.tex}.bak)")
    elif n_diff: print("check only; run with --write to replace the tables")

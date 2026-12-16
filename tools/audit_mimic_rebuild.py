#!/usr/bin/env python3
"""
tools/audit_mimic_rebuild.py — v2.1 F2/F3 server acceptance check.

Compares the MIMIC-IV modelling parquet rebuilt with the confirmed itemid map
(--new) against the previous build (--old):

  MUST be identical  : row count, stay count, and every column that is not a
                       measurement column (stay_id, grid, labels, masks, statics,
                       ids, u__*), after sorting by (stay_id, grid).
  MAY differ         : vs_* and lb_* columns only. Per channel the report gives
                       the observation rate, mean / 1% / 50% / 99% of the value
                       (before -> after) and the share of value cells changed.

Writes a markdown report (default: audit_mimic_rebuild.md next to --new) and
exits 1 if any MUST-be-identical check fails.

  python tools/audit_mimic_rebuild.py --old model_data_mimic4_prefix.parquet \
      --new model_data_mimic4.parquet
Reference (v1 build): 5,601,429 rows, 72,917 stays, timepoint positive rate 0.020861.
"""
from __future__ import annotations

import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

MEAS_RE = re.compile(r"^(vs|lb)_(.+)_(last|obs|missing)$")
KEY = ["stay_id", "grid"]
LABEL_COL = "y_death_nextgrid"


def _channels(cols):
    out = {}
    for c in cols:
        m = MEAS_RE.match(c)
        if m:
            out.setdefault(f"{m.group(1)}_{m.group(2)}", set()).add(m.group(3))
    return out


def _stats(v: pd.Series) -> dict:
    x = pd.to_numeric(v, errors="coerce").to_numpy(np.float64)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"mean": np.nan, "p01": np.nan, "p50": np.nan, "p99": np.nan}
    q = np.quantile(x, [0.01, 0.5, 0.99])
    return {"mean": float(x.mean()), "p01": float(q[0]), "p50": float(q[1]), "p99": float(q[2])}


def audit(old: pd.DataFrame, new: pd.DataFrame):
    """Returns (failures: list[str], lines: list[str] markdown)."""
    fails, L = [], []
    old = old.sort_values(KEY, kind="stable").reset_index(drop=True)
    new = new.sort_values(KEY, kind="stable").reset_index(drop=True)
    n_old, n_new = len(old), len(new)
    s_old, s_new = old["stay_id"].nunique(), new["stay_id"].nunique()
    L += ["# MIMIC-IV rebuild audit (v2.1 F2/F3)", "",
          "| check | old | new | ok |", "|---|---|---|---|",
          f"| rows | {n_old:,} | {n_new:,} | {'yes' if n_old == n_new else '**NO**'} |",
          f"| stays | {s_old:,} | {s_new:,} | {'yes' if s_old == s_new else '**NO**'} |"]
    if n_old != n_new:
        fails.append(f"row count {n_old} != {n_new}")
    if s_old != s_new:
        fails.append(f"stay count {s_old} != {s_new}")
    if LABEL_COL in old and LABEL_COL in new:
        L.append(f"| timepoint positive rate | {old[LABEL_COL].mean():.6f} | {new[LABEL_COL].mean():.6f} | — |")

    fixed_old = [c for c in old.columns if not MEAS_RE.match(c)]
    fixed_new = [c for c in new.columns if not MEAS_RE.match(c)]
    if set(fixed_old) != set(fixed_new):
        fails.append(f"non-measurement columns differ: only old={sorted(set(fixed_old) - set(fixed_new))} "
                     f"only new={sorted(set(fixed_new) - set(fixed_old))}")
    if n_old == n_new:
        for c in sorted(set(fixed_old) & set(fixed_new)):
            a, b = old[c], new[c]
            same = (a.isna() & b.isna()) | (a == b)
            if not bool(same.all()):
                fails.append(f"column {c}: {int((~same).sum()):,} cells differ")
    L += ["", f"Non-measurement columns compared: {len(set(fixed_old) & set(fixed_new))} "
              f"({'all identical' if not fails else 'see failures'})", ""]

    ch_old, ch_new = _channels(old.columns), _channels(new.columns)
    L += ["## Measurement channels (old -> new)", "",
          "| channel | obs rate | mean | 1% | 50% | 99% | value cells changed |",
          "|---|---|---|---|---|---|---|"]
    for ch in sorted(set(ch_old) | set(ch_new)):
        if ch not in ch_old or ch not in ch_new:
            L.append(f"| {ch} | only in {'new' if ch in ch_new else 'old'} | | | | | |")
            continue
        lv = f"{ch}_last"
        ov = f"{ch}_obs"
        ro = old[ov].mean() if ov in old else old[lv].notna().mean()
        rn = new[ov].mean() if ov in new else new[lv].notna().mean()
        so, sn = _stats(old[lv]), _stats(new[lv])
        if n_old == n_new:
            a, b = pd.to_numeric(old[lv], errors="coerce"), pd.to_numeric(new[lv], errors="coerce")
            changed = float((~((a.isna() & b.isna()) | (a == b))).mean())
            chg = f"{changed:.4f}"
        else:
            chg = "n/a"
        f = lambda k: f"{so[k]:.4g} -> {sn[k]:.4g}"
        L.append(f"| {ch} | {ro:.4f} -> {rn:.4f} | {f('mean')} | {f('p01')} | {f('p50')} | {f('p99')} | {chg} |")
    L += ["", "## Result", ""]
    L += [f"- FAIL: {x}" for x in fails] if fails else ["- OK: cohort, labels and masks identical; only vs_*/lb_* changed"]
    return fails, L


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--out", default=None, help="markdown report (default: audit_mimic_rebuild.md next to --new)")
    a = ap.parse_args(argv)
    fails, L = audit(pd.read_parquet(a.old), pd.read_parquet(a.new))
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.new)), "audit_mimic_rebuild.md")
    with open(out, "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"[saved] {out}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

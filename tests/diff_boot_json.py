#!/usr/bin/env python3
"""diff_boot_json.py A.json B.json — max |A-B| over every numeric field (recursively), slope/intercept listed separately.
Use to compare a result produced by the old lbfgs bootstrap with the fast_boot rerun of the same job."""
import json, math, sys
def walk(a, b, path, out):
    if isinstance(a, dict):
        for k in a:
            if k in b: walk(a[k], b[k], path + "/" + k, out)
    elif isinstance(a, list):
        for i, (x, y) in enumerate(zip(a, b)): walk(x, y, f"{path}[{i}]", out)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        d = 0.0 if (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)) else abs(a - b)
        out.append((d, path))
    elif a != b: out.append((float("inf"), f"{path}  {a!r} != {b!r}"))
A, B = (json.load(open(p)) for p in sys.argv[1:3]); out = []; walk(A, B, "", out)
cal = [x for x in out if any(k in x[1] for k in ("slope", "intercept", "bootstrap_impl", "family", "method", "_source", "merged_from"))]
rest = [x for x in out if x not in cal]
rest.sort(reverse=True); cal.sort(reverse=True)
print(f"{len(out)} fields; reported metrics (all but slope/intercept): max |diff| = {rest[0][0]:.2e}  at {rest[0][1]}")
for d, p in rest[:6]: print(f"   {d:.2e}  {p}")
sl = [x for x in cal if "slope" in x[1] or "intercept" in x[1]]
if sl: print(f"slope/intercept: max |diff| = {sl[0][0]:.2e}  (expected ~1e-4..1e-3: old lbfgs tol=1e-4 vs exact MLE)")
print("PASS" if rest[0][0] < 1e-12 else "CHECK — reported metric differs beyond 1e-12")

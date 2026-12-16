#!/usr/bin/env bash
# tests/check_split_sklearn_versions.sh — v2.1 F1 acceptance check.
# The patient-level split (prepare_external_fold.grouped_stratified_split) must
# not depend on the scikit-learn version. Installs scikit-learn 1.7.1 (pinned in
# requirements.txt; its StratifiedGroupKFold(shuffle=True) is buggy) and the
# latest release into two throw-away --target dirs, draws the holdout for seeds
# 1123 / 123 / 321 on the same toy cohort (5,000 patients, 1-3 stays each) and
# requires identical sha256 hashes of the holdout stay ids.
#   usage (code root):  bash tests/check_split_sklearn_versions.sh [workdir]
# Needs network access for pip; uses the current `python` (numpy/scipy/pandas
# from that environment, scikit-learn from the target dirs).
set -euo pipefail
CODE="$(cd "$(dirname "$0")/.." && pwd)"
W="${1:-$(mktemp -d "${TMPDIR:-/tmp}/sk_split_check.XXXXXX")}"; mkdir -p "$W"
cd "$CODE"

# pip resolves sklearn's runtime deps into each target dir; the compiled numeric
# stack (numpy/scipy) is then removed again so both runs share the current env's
# numpy/scipy/pandas and differ ONLY in scikit-learn (+ its pure-python deps).
install_sk() {  # $1 dir $2 requirement
  [ -d "$1/sklearn" ] && return 0
  python -m pip install -q --target "$1" "$2"
  rm -rf "$1"/numpy "$1"/numpy-* "$1"/numpy.libs "$1"/scipy "$1"/scipy-* "$1"/scipy.libs "$1"/bin
}
install_sk "$W/sk171" "scikit-learn==1.7.1"
install_sk "$W/sklatest" "scikit-learn"

hash_split() {  # $1 target dir
  PYTHONPATH="$1:$CODE:$CODE/tests" python - <<'PY'
import hashlib, numpy as np, sklearn
import prepare_external_fold as pef
from test_v2_invariants import _toy_stay_df
sd, s2s = _toy_stay_df(5000, seed=0)
for seed, frac in ((1123, 0.15), (123, 0.2), (321, 0.2)):
    _, ho = pef.grouped_stratified_split(sd, s2s, frac, seed)
    bal = pef.strata_balance(sd, {"keep": np.setdiff1d(sd[pef.STAY_COL], ho), "holdout": ho}, tol=1.0)
    h = hashlib.sha256(np.sort(ho).astype("<i8").tobytes()).hexdigest()
    print(f"seed={seed} n_holdout={len(ho)} max_diff={bal['max_abs_share_diff']:.5f} sha256={h}")
print(f"# sklearn {sklearn.__version__}")
PY
}

hash_split "$W/sk171" | tee "$W/sk171.txt"
hash_split "$W/sklatest" | tee "$W/sklatest.txt"
if diff <(grep -v '^#' "$W/sk171.txt") <(grep -v '^#' "$W/sklatest.txt") >/dev/null; then
  echo "[split-version-check] OK — identical holdouts for $(tail -1 "$W/sk171.txt" | cut -c3-) and $(tail -1 "$W/sklatest.txt" | cut -c3-)"
else
  echo "[split-version-check] FAIL — holdouts differ between sklearn versions" >&2
  diff "$W/sk171.txt" "$W/sklatest.txt" >&2 || true
  exit 1
fi

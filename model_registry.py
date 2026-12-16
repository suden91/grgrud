"""
model_registry.py - single source of truth for the model keys.

Every script that maps a key to code (export_timepoint_predictions.py,
export_holdout_predictions.py, run_pipeline.sh via `python model_registry.py`)
goes through this table, so a key can never silently mean two things.

  key            script            role (paper name)
  grud           grud.py           GRU-D baseline
  grud_fc        grud_fc.py        GRU-D-FC: GRU-D + deterministic forecast head
  grgrud_markov  grgrud_markov.py  GR-GRU-D, PROPOSED (Markov transition p(z_t | z_{t-1}))
  cwlstm         cwlstm.py         CW-LSTM baseline
  grgrud_static  grgrud_static.py  static-prior arm (OPTIONAL, not run, not in paper)

The `_markov` suffix of the proposed model's key names its transition prior
p(z_t | z_{t-1}) (paper Sec. 3.1, Eq. (3)); it is the paper's GR-GRU-D.

The default comparison set is DEFAULT_ARMS below: the proposed model and the
three reported comparators, i.e. the paper's confirmatory Bonferroni family of
three comparisons per metric (COMPARATORS). See README.md.
"""
from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass

PROPOSED = "grgrud_markov"   # = run_pipeline.sh PROPOSED default


@dataclass(frozen=True)
class Arm:
    key: str
    module: str          # python module (= script file without .py)
    label: str           # display label for tables / figures
    hpo: bool            # has its own HPO study


ARMS = {
    "grud":          Arm("grud", "grud", "GRU-D", True),
    "grud_fc":       Arm("grud_fc", "grud_fc", "GRU-D-FC", True),
    "grgrud_markov": Arm("grgrud_markov", "grgrud_markov", "GR-GRU-D", True),
    "cwlstm":        Arm("cwlstm", "cwlstm", "CW-LSTM", True),
    "grgrud_static": Arm("grgrud_static", "grgrud_static", "Static-prior", True),
}

DEFAULT_ARMS = ("grud", "grud_fc", "grgrud_markov", "cwlstm")
COMPARATORS = tuple(k for k in DEFAULT_ARMS if k != PROPOSED)   # Bonferroni family (x3, paper Sec. 4.2)

# Post-hoc recalibrated variants are derived keys: <arm>_platt, <arm>_ts.
RECALIB_SUFFIXES = ("platt", "ts")


def label(key: str) -> str:
    for suf in RECALIB_SUFFIXES:
        if key.endswith("_" + suf) and key[: -len(suf) - 1] in ARMS:
            base = key[: -len(suf) - 1]
            return f"{ARMS[base].label} + {'Platt' if suf == 'platt' else 'TS'}"
    return ARMS[key].label if key in ARMS else key


def get_hooks(key: str):
    """key -> (module, model_class, enforce_cfg_fn, pre_train_fn)."""
    if key not in ARMS:
        raise ValueError(f"unknown model key {key!r}; known: {sorted(ARMS)}")
    m = importlib.import_module(ARMS[key].module)
    return m, m.MODEL_CLASS, m.enforce_cfg, m.PRE_TRAIN_FN


if __name__ == "__main__":
    # Shell helper:  python model_registry.py script <key>  -> prints "<module>.py"
    #                python model_registry.py check          -> imports every arm
    if len(sys.argv) >= 3 and sys.argv[1] == "script":
        print(ARMS[sys.argv[2]].module + ".py")
    elif len(sys.argv) >= 2 and sys.argv[1] == "default_arms":
        print(" ".join(DEFAULT_ARMS))
    elif len(sys.argv) >= 2 and sys.argv[1] == "check":
        for k in ARMS:
            mod, cls, enf, pre = get_hooks(k)
            print(f"  {k:14s} -> {mod.__name__}.{cls.__name__}  pre_train={'yes' if pre else 'no'}")
    else:
        print(__doc__)

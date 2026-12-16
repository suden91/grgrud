"""
model_base.py
=============
Shared infrastructure for GR-GRU-D and the GRU-D / Channel-LSTM baselines.

Includes:
  - CFG dataclass
  - Utility functions (set_seed, read_any, standardization, OHE, …)
  - _FuseModelBase (encoder-state + statics fuse head, no text, no x-skip)
  - V12 data loading, training, evaluation, and fold runners
  - Shared argparse builder + run_main_v12 entry point
"""

import os
import re
import json
import logging
import random
import argparse
import copy
import datetime
import gc
import importlib.util
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any, Callable

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence

from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

try:
    import optuna
    from optuna.trial import TrialState
    optuna.logging.set_verbosity(optuna.logging.WARNING)
except ImportError:
    optuna = None
    TrialState = None


# =========================================================================
# Config
# =========================================================================
@dataclass
class CFG:
    # --- folds ---
    folds_dir: str = "artifacts/folds_modeldata_plus_text_deltah"
    out_dir: str = "artifacts/result"

    # --- data ---
    batch_size: int = 256
    num_workers: int = 0
    pin_memory: bool = False
    prefetch_factor: int = 2
    use_bucketing: bool = True
    max_tokens: int = 0        # 0 disables token-budget batching
    max_batch_size: int = 0    # 0 means unlimited, capped internally

    # --- training ---
    device: str = "cuda:0" if torch.cuda.is_available() else "cpu"
    seed: int = 123
    epochs: int = 80
    patience: int = 3
    lr: float = 1e-3
    weight_decay: float = 1e-7
    grad_clip: float = 1.0
    amp: bool = True

    # --- model dims ---
    z_dim: int = 48
    enc_hidden: int = 160
    trans_hidden: int = 64
    dec_hidden: int = 128
    combiner_layers: int = 2
    dropout: float = 0.0

    # --- fuse head ---
    fuse_hidden: int = 128
    fuse_layers: int = 2

    # --- loss ---
    lambda_death: float = 1.0   # every enforce pins this value
    beta_kl: float = 1.0
    kl_warmup_epochs: int = 0

    # --- static feature routing ---
    # The static vector enters ONLY the final classifier head.

    # --- scaling ---
    scale_s_num: bool = True

    # --- statics ---
    static_cat_cols: Tuple[str, ...] = (
        "gender", "race", "insurance", "language", "marital_status", "anchor_year_group",
    )
    static_num_cols: Tuple[str, ...] = ("age",)   # v2.2: age at ICU admission (was anchor_age)

    # --- labels ---
    y_col_default: str = "y_death_nextgrid"

    # --- reconstruction targets (decoder) ---
    # GR-GRU-D's enforce_cfg pins this value (recon_bases=()); recon_indices is
    # injected from the data bundle.
    recon_bases: Tuple[str, ...] = ()

    # --- feature exclusion ---
    exclude_cols: Tuple[str, ...] = ("race", "language", "anchor_year_group", "insurance")
    exclude_regex: Tuple[str, ...] = ()

    # --- Optuna ---
    n_trials: int = 0         # 0 = no tuning, use default cfg
    n_trials_total: int = 0   # 0 = use per-process n_trials
    optuna_seed: int = 123
    study_storage: Optional[str] = None
    study_name: Optional[str] = None
    hpo_only: bool = False
    # v2.2: HPO trial selection metric. "bce" = validation BCE (minimise; v2.1 protocol).
    # "auprc" = validation AUPRC of the BCE-early-stopped model (maximise) — the paper's
    # primary metric. Early stopping / checkpointing stay on validation BCE either way.
    hpo_select: str = "auprc"
    recon_exclude_u: bool = False    # v2.2: all 17 channels incl. u__hours_since_admit are recon targets (anchor); 16-target diag in diag_recon/
    recon_only_u: bool = False      # diagnostic: reconstruct ONLY the u__ (elapsed-time) channel
    eval_best: bool = False
    # File-based counterpart of --eval_best: load params from an
    # optuna_best_params.json-style file instead of an Optuna study DB.
    params_json: Optional[str] = None
    # Opt-in per-seed layout: final model -> <out_dir>/final_model/seed_<seed>/,
    # summary -> <out_dir>/summary_seed_<seed>.json (multi-seed stages).
    final_seed_subdir: bool = False
    bootstrap_n: int = 0
    bootstrap_jobs: int = -1   # -1 = all cores, 1 = serial
    amp_dtype: str = "auto"

    # --- final early-stop holdout resplit ---
    # Final model training uses a fresh stratified train/early-stop split of the
    # FULL dev set (fold 0 train+val) instead of reusing fold 0's val.parquet.
    # This breaks the information coupling between HPO hyperparameter selection
    # and final early stopping. Seed is FIXED here — no seed search is performed.
    final_holdout_seed: int = 321
    # None → reuse the original fold-0 val fraction automatically (≈0.2 in paper).
    final_holdout_frac: Optional[float] = None

    # --- HPO epoch-level pruning (Optuna) ---
    # When True, report validation BCE to Optuna every epoch and prune hopeless
    # trials mid-training via MedianPruner. HPO always minimises validation BCE,
    # so per-epoch pruning is direction-consistent.
    hpo_prune: bool = False
    hpo_prune_startup_trials: int = 4   # MedianPruner n_startup_trials
    hpo_prune_warmup_epochs: int = 2    # no pruning before this (per-fold) epoch
    hpo_prune_interval_epochs: int = 1  # report/check cadence in epochs

    # --- v2: GRU-D input-decay guard (see GRUDCell / InputDecayFrozenError) ---
    input_decay_guard: bool = True


# =========================================================================
# Utility functions
# =========================================================================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_smoke_batch(B, T, Do, Ds, *, seed=0, mask_thresh=0.25):
    """Random-tensor batch for the CPU smoke tests, shared across models."""
    torch.manual_seed(seed)
    o = torch.randn(B, T, Do)
    om = (torch.rand(B, T, Do) > mask_thresh).float()
    s = torch.randn(B, Ds)
    y = (torch.rand(B, T) > 0.5).float()
    ones = torch.ones(B, T)
    return {
        "o": o, "o_mask": om, "s": s, "y": y,
        "y_mask": ones, "time_mask": ones, "seq_mask": ones,
    }


def read_any(path: str) -> pd.DataFrame:
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    if path.endswith(".csv"):
        return pd.read_csv(path)
    raise ValueError(f"Unsupported file type: {path}")


def _dedup(xs: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in xs:
        x = str(x)
        if x not in seen:
            out.append(x)
            seen.add(x)
    return out


def list_fold_dirs(base_dir: str) -> List[str]:
    subs = []
    for name in os.listdir(base_dir):
        if name.startswith("fold_") and os.path.isdir(os.path.join(base_dir, name)):
            subs.append(os.path.join(base_dir, name))
    subs.sort(key=lambda p: int(os.path.basename(p).split("_")[1]))
    if not subs:
        raise FileNotFoundError(f"No fold_* dirs found under: {base_dir}")
    return subs


def pick_first_existing(df: pd.DataFrame, candidates: Tuple[str, ...]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def apply_excludes(cols: List[str], cfg: CFG) -> List[str]:
    cols = [str(c) for c in (cols or []) if c is not None]
    ex = set(map(str, cfg.exclude_cols or ()))
    regs = [re.compile(p) for p in (cfg.exclude_regex or ()) if p]
    out = []
    for c in cols:
        if c in ex:
            continue
        if regs and any(r.search(c) for r in regs):
            continue
        out.append(c)
    return out


def assert_disjoint(*named_lists: Tuple[str, List[str]]):
    all_seen: Dict[str, str] = {}
    for name, cols in named_lists:
        for c in cols:
            if c in all_seen:
                raise RuntimeError(f"[COL OVERLAP] '{c}' in '{all_seen[c]}' and '{name}'")
            all_seen[c] = name


def ensure_numeric(df: pd.DataFrame, col: str, fill: float = 0.0, dtype=np.float32):
    if col not in df.columns:
        df[col] = fill
    s = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    df[col] = s.fillna(fill).astype(dtype)


def ensure_int01(df: pd.DataFrame, col: str, default: int = 1):
    if col not in df.columns:
        df[col] = default
    s = pd.to_numeric(df[col], errors="coerce").fillna(default)
    df[col] = (s > 0.5).astype(np.int8)


def sorted_unique_stays(df: pd.DataFrame, stay_col: str = "stay_id") -> np.ndarray:
    s = df[stay_col].dropna().astype(np.int64).unique()
    return np.array(sorted(s.tolist()), dtype=np.int64)


def clone_cfg(cfg):
    return copy.deepcopy(cfg)


# =========================================================================
# Length-bucketed batch sampler
# =========================================================================
class BucketBatchSampler(Sampler):
    """Group similar-length stays into the same batch to reduce padding waste.

    For shuffled loaders, batches are rebuilt each epoch from a seeded random
    order and sorted only within mega-buckets. This keeps padding efficient
    without permanently excluding the same tail of long stays when drop_last is
    enabled.
    """

    def __init__(
        self,
        lengths,
        batch_size,
        shuffle=True,
        drop_last=False,
        seed=0,
        bucket_multiplier=50,
        max_tokens=0,
        max_batch_size=0,
    ):
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.bucket_multiplier = max(1, int(bucket_multiplier))
        self.max_tokens = int(max_tokens)
        self.max_batch_size = int(max_batch_size)
        self._epoch = 0

        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.lengths.ndim != 1:
            raise ValueError(f"lengths must be 1D, got shape={self.lengths.shape}")
        self.N = len(self.lengths)
        if self.max_tokens > 0:
            order = np.argsort(self.lengths, kind="mergesort")
            self._len_estimate = len(self._build_batches(order))

    def _build_batches(self, order):
        batches = []
        mega = self.batch_size * self.bucket_multiplier
        for i in range(0, len(order), mega):
            window = order[i:i + mega]
            window = window[np.argsort(self.lengths[window], kind="mergesort")]
            if self.max_tokens <= 0:
                for j in range(0, len(window), self.batch_size):
                    b = window[j:j + self.batch_size].tolist()
                    if self.drop_last and len(b) < self.batch_size:
                        continue
                    batches.append(b)
                continue

            cap = self.max_batch_size if self.max_batch_size > 0 else (self.batch_size * 64)
            current = []
            for idx in window:
                idx = int(idx)
                L = int(self.lengths[idx])
                would_exceed = (len(current) + 1) * L > self.max_tokens
                if current and (would_exceed or len(current) >= cap):
                    batches.append(current)
                    current = []
                current.append(idx)
                if len(current) >= cap:
                    batches.append(current)
                    current = []
            if current:
                batches.append(current)
        return batches

    def __iter__(self):
        if self.shuffle:
            rng = np.random.RandomState(self.seed + self._epoch)
            order = rng.permutation(self.N)
            batches = self._build_batches(order)
            rng.shuffle(batches)
            self._epoch += 1
        else:
            order = np.argsort(self.lengths, kind="mergesort")
            batches = self._build_batches(order)
        yield from batches

    def __len__(self):
        if self.max_tokens > 0:
            # Deterministic estimate; shuffled mega-windows can vary slightly by epoch.
            return self._len_estimate
        if self.drop_last:
            return self.N // self.batch_size
        return (self.N + self.batch_size - 1) // self.batch_size


def _loader_kwargs(cfg: CFG, collate_fn):
    kwargs = dict(
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        collate_fn=collate_fn,
    )
    if cfg.num_workers and cfg.num_workers > 0:
        kwargs["prefetch_factor"] = cfg.prefetch_factor
        kwargs["persistent_workers"] = False
    return kwargs


# =========================================================================
# Static OHE + Standardization
# =========================================================================
def add_static_ohe_by_stay(
    df_tr: pd.DataFrame, df_va: pd.DataFrame, df_te: pd.DataFrame,
    stay_col: str, static_cat_cols: List[str],
) -> Tuple[Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], List[str]]:
    if not static_cat_cols:
        return (df_tr, df_va, df_te), []

    tr0 = df_tr.sort_values([stay_col]).groupby(stay_col, as_index=False).first()
    tr_ohe = tr0[[stay_col] + static_cat_cols].copy()
    for c in static_cat_cols:
        tr_ohe[c] = tr_ohe[c].astype("string").fillna("__NA__")

    dummies = pd.get_dummies(tr_ohe[static_cat_cols], prefix=static_cat_cols,
                             prefix_sep="=", dtype=np.int8)
    ohe_cols = dummies.columns.tolist()

    def _merge(df: pd.DataFrame) -> pd.DataFrame:
        d0 = df.sort_values([stay_col]).groupby(stay_col, as_index=False).first()
        part = d0[[stay_col] + static_cat_cols].copy()
        for c in static_cat_cols:
            part[c] = part[c].astype("string").fillna("__NA__")
        dum = pd.get_dummies(part[static_cat_cols], prefix=static_cat_cols,
                             prefix_sep="=", dtype=np.int8)
        for c in ohe_cols:
            if c not in dum.columns:
                dum[c] = 0
        dum = dum[ohe_cols]
        mp = pd.concat([part[[stay_col]], dum], axis=1)
        out = df.merge(mp, on=stay_col, how="left", validate="m:1")
        for c in ohe_cols:
            out[c] = out[c].fillna(0).astype(np.int8)
        return out

    return (_merge(df_tr), _merge(df_va), _merge(df_te)), ohe_cols


def compute_standardizer(
    df: pd.DataFrame, cols: List[str], mask_cols: Optional[List[str]] = None
) -> Tuple[np.ndarray, np.ndarray]:
    arr = df[cols].apply(pd.to_numeric, errors="coerce").replace(
        [np.inf, -np.inf], np.nan).to_numpy(np.float64)
    if mask_cols is not None:
        masks = df[mask_cols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy() > 0.5
        arr = np.where(masks, arr, np.nan)
    means = np.nanmean(arr, axis=0)
    stds = np.nanstd(arr, axis=0)
    means = np.where(np.isfinite(means), means, 0.0)
    stds = np.where(np.isfinite(stds) & (stds >= 1e-6), stds, 1.0)
    return means.astype(np.float32), stds.astype(np.float32)


def apply_standardizer(
    df: pd.DataFrame, cols: List[str], mean: np.ndarray, std: np.ndarray,
    mask_cols: Optional[List[str]] = None,
):
    arr = df[cols].apply(pd.to_numeric, errors="coerce").replace(
        [np.inf, -np.inf], np.nan).to_numpy(np.float64)
    mean64 = mean.astype(np.float64)
    std64 = np.where(std >= 1e-6, std, 1.0).astype(np.float64)
    nan_mask = ~np.isfinite(arr)
    arr = np.where(nan_mask, mean64, arr)
    arr = (arr - mean64) / std64
    if mask_cols is not None:
        masks = df[mask_cols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy() > 0.5
        arr = np.where(masks, arr, 0.0)
    df[cols] = arr.astype(np.float32)


# =========================================================================
# _FuseModelBase — encoder-state + statics prediction head (no text, no x-skip)
# =========================================================================
class _FuseModelBase(nn.Module):
    """Shared fuse head infrastructure.

    Subclasses must:
      1. Call super().__init__()
      2. Call self._init_fuse(base_feat_dim, cfg)
      3. Provide forward() and forward_logits()
    """

    def _init_fuse(self, base_feat_dim: int, cfg: CFG):
        fuse_in = int(base_feat_dim)
        hid = int(cfg.fuse_hidden)
        L = max(1, int(cfg.fuse_layers))
        layers: List[nn.Module] = []
        if L <= 1:
            layers.append(nn.Linear(fuse_in, 1))
        else:
            layers += [nn.Linear(fuse_in, hid), nn.ReLU(), nn.Dropout(cfg.dropout)]
            for _ in range(L - 2):
                layers += [nn.Linear(hid, hid), nn.ReLU(), nn.Dropout(cfg.dropout)]
            layers.append(nn.Linear(hid, 1))
        self.fuse_head = nn.Sequential(*layers)

    def _fuse_forward(self, fuse_inp):
        return self.fuse_head(fuse_inp).squeeze(-1)

    def _assemble_logits(self, h_all, batch):
        """Concatenate head-routed statics and fuse."""
        s = batch["s"]
        if s.size(-1) > 0:
            B, T, _ = h_all.shape
            s_rep = s.unsqueeze(1).expand(B, T, s.size(-1))
            feat = torch.cat([h_all, s_rep], dim=-1)
        else:
            feat = h_all
        return self._fuse_forward(feat)

    def forward(self, batch, bce_loss_fn, sample_latent: bool = False):
        """Shared per-step BCE loss for the BCE-loop baselines (GRU-D, Channel-LSTM)."""
        logits, _, _ = self.forward_logits(batch, sample_latent=sample_latent)
        y = batch["y"]
        y_valid = (batch["seq_mask"] * batch["time_mask"] * batch["y_mask"]).float()
        death = (bce_loss_fn(logits, y) * y_valid).sum() / y_valid.sum().clamp_min(1.0)
        total = float(self.cfg.lambda_death) * death
        return {
            "loss": total,
            "death": death.detach(),
            "logits": logits,
            "y_valid": y_valid,
        }


# =========================================================================
# Evaluation
# =========================================================================
def compute_calibration_metrics(y_true, y_prob):
    """Compute the Brier score."""
    empty = {"brier": float("nan")}
    try:
        y = np.asarray(y_true, dtype=float).reshape(-1)
        p = np.asarray(y_prob, dtype=float).reshape(-1)
        if y.shape[0] != p.shape[0]:
            return empty

        finite = np.isfinite(y) & np.isfinite(p)
        y = y[finite]
        p = p[finite]
        y_bin = (y >= 0.5).astype(int)
        if y_bin.size == 0 or np.unique(y_bin).size < 2:
            return empty

        return {"brier": float(brier_score_loss(y_bin, p))}
    except Exception:
        logging.warning("Brier score computation failed; returning empty metrics.", exc_info=True)
        return empty


# =========================================================================
# Argparser + cfg_from_args
# =========================================================================
def build_common_argparser(cfg_cls=CFG, description=""):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--folds_dir", type=str, default=cfg_cls.folds_dir)
    parser.add_argument("--out_dir", type=str, default=cfg_cls.out_dir)
    parser.add_argument("--device", type=str, default=cfg_cls.device)
    parser.add_argument("--seed", type=int, default=cfg_cls.seed)
    parser.add_argument("--epochs", type=int, default=cfg_cls.epochs)
    parser.add_argument("--patience", type=int, default=cfg_cls.patience)
    parser.add_argument("--batch_size", type=int, default=cfg_cls.batch_size)
    parser.add_argument("--max_tokens", type=int, default=cfg_cls.max_tokens)
    parser.add_argument("--max_batch_size", type=int, default=cfg_cls.max_batch_size)
    parser.add_argument("--use_bucketing", action="store_true", default=cfg_cls.use_bucketing)
    parser.add_argument("--no_bucketing", action="store_false", dest="use_bucketing")
    parser.add_argument("--lr", type=float, default=cfg_cls.lr)
    parser.add_argument("--weight_decay", type=float, default=cfg_cls.weight_decay)
    parser.add_argument("--dropout", type=float, default=cfg_cls.dropout)
    parser.add_argument("--grad_clip", type=float, default=cfg_cls.grad_clip)
    parser.add_argument("--lambda_death", type=float, default=cfg_cls.lambda_death)
    parser.add_argument("--beta_kl", type=float, default=cfg_cls.beta_kl)
    parser.add_argument("--kl_warmup_epochs", type=int, default=cfg_cls.kl_warmup_epochs)
    parser.add_argument("--fuse_hidden", type=int, default=cfg_cls.fuse_hidden)
    parser.add_argument("--fuse_layers", type=int, default=cfg_cls.fuse_layers)
    parser.add_argument("--exclude_cols", type=str, default=",".join(cfg_cls.exclude_cols))
    parser.add_argument("--exclude_regex", type=str, default=",".join(cfg_cls.exclude_regex))
    parser.add_argument("--n_trials", type=int, default=cfg_cls.n_trials,
                        help="Optuna trials per fold (0=no tuning)")
    parser.add_argument("--n_trials_total", type=int, default=cfg_cls.n_trials_total,
                        help="Global completed-trial cap for shared Optuna studies (0=disabled).")
    parser.add_argument("--optuna_seed", type=int, default=cfg_cls.optuna_seed)
    parser.add_argument("--study_storage", type=str, default=cfg_cls.study_storage,
                        help="Optional Optuna storage URL for shared/parallel studies.")
    parser.add_argument("--study_name", type=str, default=cfg_cls.study_name,
                        help="Optional Optuna study name; defaults to fold-specific name.")
    parser.add_argument("--hpo_only", action="store_true", default=cfg_cls.hpo_only,
                        help="Only run shared-study internal-CV HPO trials, then return.")
    parser.add_argument("--recon_only_u", action="store_true", default=False,
                        help="diagnostic: reconstruction/forecast target = the u__ (elapsed-time) channel only")
    parser.add_argument("--recon_include_u", action="store_true", default=False,
                        help="include the u__ (elapsed-time) channel in the reconstruction/forecast targets (17 channels)")
    parser.add_argument("--hpo_select", choices=("bce", "auprc"), default=cfg_cls.hpo_select,
                        help="HPO trial selection metric: bce (min, default) or auprc (max; "
                             "epoch-level pruning is disabled because it reports BCE).")
    parser.add_argument("--eval_best", action="store_true", default=cfg_cls.eval_best,
                        help="Load best params from an existing shared study and run final evaluation once.")
    parser.add_argument("--params_json", type=str, default=cfg_cls.params_json,
                        help="Path to an optuna_best_params.json-style file; load "
                             "it, apply via the model's apply_trial_params, and "
                             "run the final training/evaluation WITHOUT HPO — the "
                             "file-based counterpart of --eval_best (no Optuna DB "
                             "needed). Mutually exclusive with --eval_best and "
                             "--n_trials > 0.")
    parser.add_argument("--final_seed_subdir", action="store_true",
                        default=cfg_cls.final_seed_subdir,
                        help="Opt-in multi-seed layout: save the final model under "
                             "<out_dir>/final_model/seed_<seed>/ and the summary as "
                             "<out_dir>/summary_seed_<seed>.json, so repeated "
                             "--seed runs of one arm never overwrite each other. "
                             "Default off (single-seed layout unchanged).")
    parser.add_argument("--bootstrap_jobs", type=int, default=cfg_cls.bootstrap_jobs,
                        help="CPU cores for bootstrap CI computation (-1=all, 1=serial)")
    parser.add_argument("--amp_dtype", type=str, default=cfg_cls.amp_dtype,
                        choices=("auto", "fp16", "bf16"))
    parser.add_argument("--final_holdout_seed", type=int,
                        default=cfg_cls.final_holdout_seed,
                        help="Fixed seed for the final-model early-stop resplit "
                             "(stratified train/early-stop split of full dev set).")
    parser.add_argument("--final_holdout_frac", type=float,
                        default=cfg_cls.final_holdout_frac,
                        help="Early-stop holdout fraction for the final resplit. "
                             "Omit to reuse the original fold-0 val fraction.")
    parser.add_argument("--hpo_prune", action="store_true", default=cfg_cls.hpo_prune,
                        help="During HPO, report per-epoch val BCE to Optuna to "
                             "prune hopeless trials early (MedianPruner). Active "
                             "only for minimise studies.")
    parser.add_argument("--hpo_prune_startup_trials", type=int,
                        default=cfg_cls.hpo_prune_startup_trials,
                        help="MedianPruner n_startup_trials "
                             "(no trial is pruned until this many have completed).")
    parser.add_argument("--hpo_prune_warmup_epochs", type=int,
                        default=cfg_cls.hpo_prune_warmup_epochs,
                        help="Within each trial (fold), do not prune before this epoch.")
    parser.add_argument("--hpo_prune_interval_epochs", type=int,
                        default=cfg_cls.hpo_prune_interval_epochs,
                        help="Pruning report/check interval (epochs, default 1).")
    return parser


def cfg_from_args(args):
    """Build CFG from parsed argparse namespace."""
    exclude_cols = tuple(
        c for c in (args.exclude_cols.split(",") if args.exclude_cols else []) if c
    )
    exclude_regex = tuple(
        c for c in (args.exclude_regex.split(",") if args.exclude_regex else []) if c
    )
    return CFG(
        folds_dir=args.folds_dir, out_dir=args.out_dir,
        device=args.device, seed=args.seed,
        epochs=args.epochs, patience=args.patience,
        batch_size=args.batch_size,
        max_tokens=args.max_tokens,
        max_batch_size=args.max_batch_size,
        use_bucketing=args.use_bucketing,
        lr=args.lr, weight_decay=args.weight_decay,
        dropout=args.dropout, grad_clip=args.grad_clip,
        lambda_death=args.lambda_death,
        beta_kl=args.beta_kl, kl_warmup_epochs=args.kl_warmup_epochs,
        fuse_hidden=args.fuse_hidden, fuse_layers=args.fuse_layers,
        exclude_cols=exclude_cols, exclude_regex=exclude_regex,
        n_trials=args.n_trials, n_trials_total=args.n_trials_total,
        optuna_seed=args.optuna_seed,
        study_storage=args.study_storage,
        study_name=args.study_name,
        hpo_only=args.hpo_only,
        hpo_select=args.hpo_select,
        recon_exclude_u=False,
        recon_only_u=args.recon_only_u,
        eval_best=args.eval_best,
        params_json=args.params_json,
        final_seed_subdir=args.final_seed_subdir,
        bootstrap_jobs=args.bootstrap_jobs,
        amp_dtype=args.amp_dtype,
        final_holdout_seed=args.final_holdout_seed,
        final_holdout_frac=args.final_holdout_frac,
        hpo_prune=args.hpo_prune,
        hpo_prune_startup_trials=args.hpo_prune_startup_trials,
        hpo_prune_warmup_epochs=args.hpo_prune_warmup_epochs,
        hpo_prune_interval_epochs=args.hpo_prune_interval_epochs,
    )


# =========================================================================
# V12 Data Pipeline — unified observation tensor
# =========================================================================
# In v12 the old x/u split is removed.  Every temporal clinical variable
# (vitals, labs — values AND their observation masks) lives in a single
# tensor pair (o, o_mask).  The decoder reconstructs configured observation
# channels with a standard Gaussian objective.
# There is no separate intervention tensor; statics (s) are unchanged.
# =========================================================================

_BATCH_KEYS_V12 = (
    "o", "o_mask", "s",
    "y", "y_mask", "time_mask", "seq_mask",
)


def batch_to_device_v12(batch: dict, device, keys=_BATCH_KEYS_V12) -> dict:
    for k in keys:
        if k in batch:
            batch[k] = batch[k].to(device, non_blocking=True)
    return batch


class ArrayStoreV12:
    """Pre-materialised numpy arrays — unified observation tensor (v12).

    Stores:
      arr_o   (N, Do)   — all temporal clinical observation values
      arr_om  (N, Do)   — per-channel observation masks (1=observed, 0=missing)
      arr_y, arr_ym, arr_tm — labels & masks
      stay_to_static     — per-stay static vector
    """

    def __init__(
        self, df: pd.DataFrame,
        o_cols: List[str], o_mask_cols: List[str],
        static_cols: List[str],
        y_col: str, y_mask_col: str, time_mask_col: str,
        stay_col: str = "stay_id", time_col: str = "grid",
    ):
        assert stay_col in df.columns, f"Missing stay_col={stay_col}"
        assert time_col in df.columns, f"Missing time_col={time_col}"
        assert len(o_cols) == len(o_mask_cols), (
            f"o_cols ({len(o_cols)}) and o_mask_cols ({len(o_mask_cols)}) must match 1:1"
        )

        df = df.sort_values([stay_col, time_col]).reset_index(drop=True)

        self.arr_stay = df[stay_col].to_numpy(np.int64, copy=False)
        self.arr_time = df[time_col].to_numpy(np.int64, copy=False)

        self.arr_o = np.ascontiguousarray(
            df[o_cols].to_numpy(np.float32)) if o_cols else np.zeros((len(df), 0), np.float32)
        self.arr_om = np.ascontiguousarray(
            df[o_mask_cols].to_numpy(np.float32)) if o_mask_cols else np.ones_like(self.arr_o, dtype=np.float32)

        arr_s_row = np.ascontiguousarray(
            df[static_cols].to_numpy(np.float32)) if static_cols else np.zeros((len(df), 0), np.float32)

        self.arr_y = np.ascontiguousarray(df[y_col].to_numpy(np.float32))
        self.arr_ym = np.ascontiguousarray(df[y_mask_col].to_numpy(np.float32))
        self.arr_tm = np.ascontiguousarray(df[time_mask_col].to_numpy(np.float32))

        self.stay_to_idx: Dict[int, np.ndarray] = {}
        self.stay_to_static: Dict[int, np.ndarray] = {}
        self.stay_to_label: Dict[int, int] = {}

        uniq, idx, cnt = np.unique(self.arr_stay, return_index=True, return_counts=True)
        for sid, st, c in zip(uniq, idx, cnt):
            sid_i, st_i, c_i = int(sid), int(st), int(c)
            row_idx = np.arange(st_i, st_i + c_i, dtype=np.int64)
            self.stay_to_idx[sid_i] = row_idx
            self.stay_to_static[sid_i] = (
                arr_s_row[st_i].copy() if arr_s_row.shape[1] else np.zeros((0,), np.float32)
            )
            y, ym, tm = self.arr_y[row_idx], self.arr_ym[row_idx] > 0.5, self.arr_tm[row_idx] > 0.5
            m = ym & tm & np.isfinite(y)
            self.stay_to_label[sid_i] = int(y[m].max() >= 0.5) if m.any() else 0

        del arr_s_row


class StayDatasetV12(Dataset):
    """Returns the FULL sequence for each stay — v12 unified observations."""

    def __init__(self, store: ArrayStoreV12, stay_ids: np.ndarray):
        self.S = store
        self.stay_ids = stay_ids.astype(np.int64)
        self.lengths = np.asarray(
            [len(self.S.stay_to_idx[int(sid)]) for sid in self.stay_ids],
            dtype=np.int64,
        )

    def __len__(self):
        return len(self.stay_ids)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        sid = int(self.stay_ids[i])
        idx = self.S.stay_to_idx[sid]
        o_np = np.ascontiguousarray(self.S.arr_o[idx])
        om_np = np.ascontiguousarray(self.S.arr_om[idx])

        return {
            "o": torch.from_numpy(o_np),
            "o_mask": torch.from_numpy(om_np),
            "s": torch.from_numpy(self.S.stay_to_static[sid]),
            "y": torch.from_numpy(self.S.arr_y[idx]),
            "y_mask": torch.from_numpy(self.S.arr_ym[idx]),
            "time_mask": torch.from_numpy(self.S.arr_tm[idx]),
            "length": torch.tensor(len(idx), dtype=torch.long),
            "stay_id": torch.tensor(sid, dtype=torch.long),
        }


def collate_pad_v12(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Pad variable-length sequences — v12 layout (o, o_mask)."""
    B = len(batch)
    lengths = torch.stack([b["length"] for b in batch]).long()
    T = int(lengths.max().item())
    out: Dict[str, torch.Tensor] = {}

    for k in ["o", "o_mask", "y", "y_mask", "time_mask"]:
        out[k] = pad_sequence([b[k] for b in batch], batch_first=True)

    out["s"] = torch.stack([b["s"] for b in batch], dim=0)

    ar = torch.arange(T).unsqueeze(0).expand(B, T)
    out["seq_mask"] = (ar < lengths.unsqueeze(1)).float()
    out["lengths"] = lengths
    out["stay_id"] = torch.stack([b["stay_id"] for b in batch])
    return out


def make_loader_v12(cfg: CFG, ds: Dataset, shuffle: bool, drop_last: bool):
    kwargs = _loader_kwargs(cfg, collate_pad_v12)
    if getattr(cfg, "use_bucketing", False):
        lengths = getattr(ds, "lengths", None)
        if lengths is None:
            raise AttributeError("Dataset must expose `lengths` for bucketed loading.")
        batch_sampler = BucketBatchSampler(
            lengths=lengths,
            batch_size=cfg.batch_size,
            shuffle=shuffle,
            drop_last=drop_last,
            seed=int(getattr(cfg, "seed", 0)),
            max_tokens=int(cfg.max_tokens),
            max_batch_size=int(cfg.max_batch_size),
        )
        return DataLoader(ds, batch_sampler=batch_sampler, **kwargs)
    return DataLoader(
        ds, batch_size=cfg.batch_size, shuffle=shuffle, drop_last=drop_last, **kwargs
    )


# ─── load_fold_bundle_v12 ────────────────────────────────────────────────

def _obs_rate_from_mask(df: pd.DataFrame, col: str) -> float:
    s = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return float(np.clip(s.mean(), 1e-6, 1.0))


def _find_mask_col(base: str, df: pd.DataFrame) -> str:
    """Find or auto-generate a 0/1 observation mask column for `base`."""
    # Pattern 1: vs_hr_last → vs_hr_obs
    if base.endswith("_last"):
        cand = base.replace("_last", "_obs")
        if cand in df.columns:
            return cand
    # Pattern 2: mask_<base>
    cand = f"mask_{base}"
    if cand in df.columns:
        return cand
    # Pattern 3: <base>_obs (direct)
    cand = f"{base}_obs"
    if cand in df.columns:
        return cand
    # Fallback: auto-generate
    return f"_auto_mask_{base}"


def load_fold_bundle_v12(cfg: CFG, fold_dir: str, *, load_external_test: bool = True,
                         test_split: str = "external"):
    """Load fold data with the unified observation tensor (V12 pipeline).

    v2: `test_split` selects which held-out set becomes store_te/stays_te:
      "external" -> paths.external_test (eICU-CRD; v1 behaviour)
      "internal" -> paths.internal_test (MIMIC-IV internal test, patient-disjoint)
    Standardisation / static one-hot encoding are always fitted on fold train, so
    the two test stores are transformed identically. When load_external_test is
    False, store_te aliases the validation split (HPO trials), as in v1.
    The bundle also carries `stay_groups` (stay_id -> subject_id Series) when the
    layout provides groups/stay_subject.parquet, else None.

    Returns a bundle dict with:
      o_cols, o_mask_cols  — all temporal observation channels (1:1 pairs)
      recon_obs_rate       — per-channel observation rate (train split)
      static_cols          — demographics
      store_tr/va/te       — ArrayStoreV12 instances
    """
    meta_base_dir = fold_dir
    meta_path = os.path.join(fold_dir, "meta.json")
    new_external_layout = False
    if not os.path.exists(meta_path):
        maybe_root = os.path.dirname(os.path.dirname(fold_dir))
        maybe_meta = os.path.join(maybe_root, "meta.json")
        if os.path.basename(os.path.dirname(fold_dir)) == "cv" and os.path.exists(maybe_meta):
            meta_path = maybe_meta
            meta_base_dir = maybe_root
            new_external_layout = True
        else:
            raise FileNotFoundError(f"Missing meta.json in {fold_dir}")
    with open(meta_path, "r") as f:
        meta = json.load(f)
    cols = meta.get("cols", {})

    # ── Load dataframes ──
    if "paths" in meta:
        p = meta["paths"]
        if new_external_layout and "folds" in p:
            fold_name = os.path.basename(fold_dir)
            fold_paths = p.get("folds", {}).get(fold_name)
            if fold_paths is None:
                raise FileNotFoundError(f"Missing path metadata for {fold_name}")
            tr_path = os.path.join(meta_base_dir, fold_paths.get("train", os.path.join("cv", fold_name, "train.parquet")))
            va_path = os.path.join(meta_base_dir, fold_paths.get("val", os.path.join("cv", fold_name, "val.parquet")))
            if test_split == "internal":
                te_rel = p.get("internal_test")
                if not te_rel:
                    raise FileNotFoundError(
                        f"{meta_path}: no paths.internal_test — rebuild the folds with "
                        "prepare_external_fold.py --internal_test_mode random|temporal")
            elif test_split == "external":
                te_rel = p.get("external_test", os.path.join("external", "test.parquet"))
            else:
                raise ValueError(f"test_split must be 'external' or 'internal', got {test_split!r}")
            te_path = os.path.join(meta_base_dir, te_rel) if load_external_test else va_path
        else:
            tr_path = os.path.join(fold_dir, p.get("train", "train.parquet"))
            va_path = os.path.join(fold_dir, p.get("val", "val.parquet"))
            te_path = os.path.join(fold_dir, p.get("test", "test.parquet")) if load_external_test else va_path
    else:
        def _pick(name):
            for ext in (".parquet", ".csv"):
                fp = os.path.join(fold_dir, f"{name}{ext}")
                if os.path.exists(fp):
                    return fp
            raise FileNotFoundError(f"Cannot find {name}.parquet|csv in {fold_dir}")
        tr_path, va_path = _pick("train"), _pick("val")
        te_path = _pick("test") if load_external_test else va_path

    if test_split != "external" and not new_external_layout:
        raise ValueError("test_split='internal' requires the cv/ + meta.json external layout")
    df_tr, df_va, df_te = read_any(tr_path), read_any(va_path), read_any(te_path)

    # v2: patient groups for the final early-stop resplit (None for v1 layouts).
    stay_groups = None
    g_rel = meta.get("paths", {}).get("groups")
    if g_rel:
        g_path = os.path.join(meta_base_dir, g_rel)
        if not os.path.exists(g_path):
            # meta.json promises a patient map; silently falling back to a
            # stay-level resplit would reintroduce the v1 leakage.
            raise FileNotFoundError(f"meta.json lists groups file {g_rel!r} but {g_path} "
                                    "is missing — rebuild the folds (prepare_external_fold.py)")
        gdf = read_any(g_path)
        stay_groups = pd.Series(gdf.iloc[:, 1].to_numpy(np.int64),
                                index=gdf.iloc[:, 0].to_numpy(np.int64),
                                name=str(gdf.columns[1]))

    y_col = cols.get("y_col", cfg.y_col_default) or cfg.y_col_default
    y_mask_col = cols.get("y_mask_col", "mask_death_valid_aligned") or "mask_death_valid_aligned"
    time_mask_col = cols.get("time_mask_col", "time_mask") or "time_mask"
    time_col = pick_first_existing(df_tr, ("grid", "baseline_time"))
    stay_col = pick_first_existing(df_tr, ("stay_id", "icustay_id"))
    if time_col is None or stay_col is None:
        raise RuntimeError(f"[{fold_dir}] cannot find time/stay column")

    for df_ in (df_tr, df_va, df_te):
        ensure_int01(df_, y_mask_col, default=1)
        ensure_int01(df_, time_mask_col, default=1)

    feature_numeric_raw = _dedup(cols.get("feature_numeric", []) or [])
    feature_numeric = _dedup(apply_excludes(feature_numeric_raw, cfg))
    feature_categorical = _dedup(apply_excludes(cols.get("feature_categorical", []) or [], cfg))
    banned = set(cols.get("id_cols", [])) | {y_col, y_mask_col, time_mask_col}

    # ══════════════════════════════════════════════════════════════════════
    # o_cols: ALL temporal observation channels (vitals + labs values, plus the
    #         u__ structured time covariates)
    # ══════════════════════════════════════════════════════════════════════
    # Gather all vs_*, lb_* and u__* value columns (exclude masks, indicators)
    obs_value_candidates = [
        c for c in feature_numeric
        if (c.startswith("vs_") or c.startswith("lb_") or c.startswith("u__"))
        and c in df_tr.columns
        and c not in banned
        and not c.startswith("mask_")
        and not c.endswith("_obs")
        and not c.endswith("_missing")
    ]
    obs_value_candidates = _dedup(apply_excludes(obs_value_candidates, cfg))

    # Build 1:1 mask columns
    o_cols: List[str] = []
    o_mask_cols: List[str] = []
    for base in obs_value_candidates:
        mcol = _find_mask_col(base, df_tr)

        # Ensure mask and value columns exist in all splits
        for df_ in (df_tr, df_va, df_te):
            if mcol in df_.columns:
                ensure_int01(df_, mcol, default=0)
            else:
                # Auto-generate: observed where non-null and finite
                raw = pd.to_numeric(df_[base], errors="coerce").replace(
                    [np.inf, -np.inf], np.nan)
                df_[mcol] = raw.notna().astype(np.int8)
            # Clean value column
            s = pd.to_numeric(df_[base], errors="coerce").replace(
                [np.inf, -np.inf], np.nan)
            df_[base] = s.fillna(0.0).astype(np.float32)

        o_cols.append(base)
        o_mask_cols.append(mcol)

    if not o_cols:
        raise RuntimeError(f"[{fold_dir}] no observation columns found for v12.")

    # ── static_cols — unchanged ──
    static_num = apply_excludes(
        [c for c in cfg.static_num_cols if c in feature_numeric and c in df_tr.columns], cfg)
    static_cat = apply_excludes(
        [c for c in cfg.static_cat_cols if c in feature_categorical and c in df_tr.columns], cfg)
    (df_tr, df_va, df_te), static_ohe_cols = add_static_ohe_by_stay(
        df_tr, df_va, df_te, stay_col, static_cat)
    static_cols = apply_excludes(_dedup(static_num + static_ohe_cols), cfg)

    # ── Disjointness check ──
    assert_disjoint(
        ("o_cols", o_cols), ("o_mask_cols", o_mask_cols),
        ("static_cols", static_cols),
    )

    # ── Ensure numeric ──
    for df_ in (df_tr, df_va, df_te):
        for c in static_cols:
            ensure_numeric(df_, c, fill=0.0, dtype=np.float32)
        ensure_numeric(df_, y_col, fill=0.0, dtype=np.float32)
        ensure_int01(df_, y_mask_col, default=1)
        ensure_int01(df_, time_mask_col, default=1)

    # ── Observation rates and channel weights for ALL o_cols (train split) ──
    recon_obs_rates = [_obs_rate_from_mask(df_tr, mc) for mc in o_mask_cols]
    # recon target subset (generative decoder only)
    recon_bases_cfg = list(getattr(cfg, "recon_bases", ()) or ())
    recon_indices: List[int] = []
    recon_cols: List[str] = []
    for base in recon_bases_cfg:
        if base in o_cols:
            recon_indices.append(o_cols.index(base))
            recon_cols.append(base)
    if not recon_indices:
        # fallback: reconstruct all observation channels if recon_bases empty / no match.
        # v2.2: the structured time covariate (u__hours_since_admit) is deterministic
        # and is excluded from the reconstruction / forecast targets.
        if getattr(cfg, "recon_only_u", False):
            recon_indices = [i for i, c in enumerate(o_cols) if c.startswith("u__")]
        else:
            recon_indices = [i for i, c in enumerate(o_cols)
                             if not (getattr(cfg, "recon_exclude_u", True) and c.startswith("u__"))]
        recon_cols = [o_cols[i] for i in recon_indices]
    recon_obs_rate_subset = [recon_obs_rates[i] for i in recon_indices]
    print(
        f"[recon] decoder targets ({len(recon_cols)}/{len(o_cols)}): "
        f"{recon_cols}"
    )

    # ── Standardization (train-fit, apply to all) ──
    scaler = {}

    # Observation values: standardize using masked mean/std
    if getattr(cfg, "scale_o", True):
        mo, so = compute_standardizer(df_tr, o_cols, mask_cols=o_mask_cols)
        for df_ in (df_tr, df_va, df_te):
            apply_standardizer(df_, o_cols, mo, so, mask_cols=o_mask_cols)
        scaler["o_mean"], scaler["o_std"] = mo.tolist(), so.tolist()

    if cfg.scale_s_num and static_num:
        ms, ss = compute_standardizer(df_tr, static_num)
        for df_ in (df_tr, df_va, df_te):
            apply_standardizer(df_, static_num, ms, ss)
        scaler["snum_mean"], scaler["snum_std"] = ms.tolist(), ss.tolist()

    # ── Build stores ──
    def _make_store(df_):
        return ArrayStoreV12(
            df_, o_cols, o_mask_cols, static_cols,
            y_col, y_mask_col, time_mask_col,
            stay_col=stay_col, time_col=time_col,
        )

    store_tr, store_va, store_te = _make_store(df_tr), _make_store(df_va), _make_store(df_te)

    return dict(
        meta=meta, y_col=y_col, y_mask_col=y_mask_col, time_mask_col=time_mask_col,
        stay_col=stay_col, time_col=time_col,
        # ── v12 unified observations ──
        o_cols=o_cols, o_mask_cols=o_mask_cols,
        recon_obs_rate=recon_obs_rate_subset,
        recon_cols=recon_cols,
        recon_indices=recon_indices,
        # ── unchanged ──
        static_cols=static_cols,
        scaler=scaler,
        store_tr=store_tr, store_va=store_va, store_te=store_te,
        stays_tr=sorted_unique_stays(df_tr, stay_col),
        stays_va=sorted_unique_stays(df_va, stay_col),
        stays_te=sorted_unique_stays(df_te, stay_col),
        # ── raw (standardized) dev-split frames for the final early-stop resplit ──
        # df_tr/df_va are already train-fit standardized here, so concatenating
        # them yields a consistent full-dev frame for stratified_holdout_split().
        df_tr=df_tr, df_va=df_va,
        # ── v2 ──
        stay_groups=stay_groups,
        test_split=(test_split if load_external_test else "val"),
        test_path=te_path,
    )


def stratified_holdout_split(
    df_dev: pd.DataFrame, *, seed: int, frac: float,
    stay_col: str = "stay_id", time_col: str = "grid",
    y_col: str = "y_death_nextgrid",
    y_mask_col: str = "mask_death_valid_aligned",
    time_mask_col: str = "time_mask",
    groups: Optional[pd.Series] = None,
    strata_tol: Optional[float] = None,
    balance_out: Optional[dict] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stratified single train / early-stop split (PATIENT level when `groups`
    is given — v2 default via the fold layout's groups/stay_subject.parquet;
    stay level otherwise, which is the v1 behaviour).

    Reproduces the exact composite stratification used by
    prepare_external_fold.py (`y_stay` × LOS-median bin) so the final-model
    early-stop holdout is drawn on the same basis as the CV folds. 24h-mortality
    positives are rare, so stratification (never plain random) is mandatory.

    Args:
      df_dev : full dev-set frame (fold 0 train + val concatenated).
      seed   : FIXED split seed (no seed search — that would reintroduce bias).
      frac   : fraction of stays assigned to the early-stop holdout group.
      strata_tol : max |stratum-share diff| for the patient-level resplit
               (None -> prepare_external_fold.STRATA_TOL); exceeding it raises.
      balance_out : optional dict, filled with the resplit's strata balance.

    Returns:
      (train_stays, es_stays) as np.int64 arrays.
    """
    from sklearn.model_selection import train_test_split
    # Reuse prepare_external_fold's strata builder / column constants verbatim to
    # guarantee an identical stratification basis. Its module-level constants
    # (Y_COL, Y_MASK_COL, TIME_MASK_COL, STAY_COL, TIME_COL) match the defaults
    # produced by load_fold_bundle_v12, so we align them before delegating.
    import prepare_external_fold as pef

    df = df_dev.rename(columns={
        stay_col: pef.STAY_COL, time_col: pef.TIME_COL,
        y_col: pef.Y_COL, y_mask_col: pef.Y_MASK_COL,
        time_mask_col: pef.TIME_MASK_COL,
    })
    stay_df, _los_median = pef._build_stay_strata_median(df)
    if groups is not None:
        # v2: patient-disjoint, stratified train / early-stop resplit (same
        # primitive and same y_stay x LOS-median strata as the fold builder).
        tr, es = pef.grouped_stratified_split(stay_df, groups, float(frac), int(seed))
        # Same rule as every other split (same tolerance rule): over tolerance -> fail.
        # This runs before training starts, so failing here is cheap.
        tol = float(pef.STRATA_TOL if strata_tol is None else strata_tol)
        bal = pef.strata_balance(stay_df, {"train": tr, "early_stop": es}, tol=tol)
        print(f"[final resplit] strata max |share diff| = {bal['max_abs_share_diff']:.4f} (tol {tol})")
        if balance_out is not None:
            balance_out.update(bal, tol=tol)
        return tr, es
    stay_ids = stay_df[pef.STAY_COL].to_numpy(np.int64)
    strat_labels = stay_df["strat_key"].to_numpy()

    train_stays, es_stays = train_test_split(
        stay_ids, test_size=float(frac),
        stratify=strat_labels, random_state=int(seed), shuffle=True,
    )
    return (np.sort(train_stays).astype(np.int64),
            np.sort(es_stays).astype(np.int64))


# =========================================================================
# V12 shared sequence helpers, models, evaluation, and training runners
# =========================================================================
@torch.no_grad()
def compute_delta_from_mask(mask: torch.Tensor) -> torch.Tensor:
    """Compute GRU-D elapsed-time deltas from a binary observation mask.

    delta[:, t] = t - t0, where t0 is the last observed step strictly before t
    (0 if the channel was never observed). Vectorised over T via a running
    cummax of observed indices; exact match of the per-step recurrence for
    0/1 masks.
    """
    B, T, D = mask.shape
    obs = mask > 0.5
    # (index+1) of the most recent observation at or before t; 0 if none yet.
    ar1 = torch.arange(1, T + 1, device=mask.device, dtype=mask.dtype).view(1, T, 1)
    last_obs = torch.cummax(obs.to(mask.dtype) * ar1, dim=1).values
    # Shift right: observations strictly BEFORE t.
    prev_last = F.pad(last_obs[:, :-1, :], (0, 0, 1, 0))
    ar0 = torch.arange(T, device=mask.device, dtype=mask.dtype).view(1, T, 1)
    return ar0 - (prev_last - 1.0).clamp_min(0.0)


@torch.no_grad()
def compute_last_observed(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Carry forward the last observed value for each channel.

    Vectorised over T: gather each step's most recent observed index
    (cummax trick); zeros before the first observation. Exact match of the
    per-step recurrence for 0/1 masks.
    """
    B, T, D = x.shape
    obs = mask > 0.5
    ar1 = torch.arange(1, T + 1, device=x.device, dtype=x.dtype).view(1, T, 1)
    last_obs = torch.cummax(obs.to(x.dtype) * ar1, dim=1).values
    idx = (last_obs.long() - 1).clamp_min(0)
    return x.gather(1, idx) * (last_obs > 0).to(x.dtype)


# U(lo, hi) init range for GRU-D input-decay weights (per channel, delta in grid
# hours). Strictly positive so relu(W*delta + b) > 0 whenever delta > 0. With
# W in [0.01, 0.10] a value missing for 24 h starts with gamma_x in [0.09, 0.79].
INPUT_DECAY_W_INIT = (0.01, 0.10)


class InputDecayFrozenError(AssertionError):
    """Raised when the GRU-D input-decay parameters did not move during the first
    training epoch (the v1 failure mode). Subclasses AssertionError on purpose:
    the HPO loop converts RuntimeError into a pruned trial, which would hide the
    problem; an AssertionError propagates and stops the run."""


def find_grud_cell(model: nn.Module):
    """Return the (single) GRUDCell inside `model`, or None (e.g. CW-LSTM)."""
    cells = [m for m in model.modules() if isinstance(m, GRUDCell)]
    if not cells:
        return None
    if len(cells) > 1:
        raise RuntimeError(f"expected at most one GRUDCell, found {len(cells)}")
    return cells[0]


def input_decay_snapshot(model: nn.Module):
    cell = find_grud_cell(model)
    if cell is None:
        return None
    return (cell.W_gamma_x.detach().clone(), cell.b_gamma_x.detach().clone())


def check_input_decay_moved(model: nn.Module, snapshot, tag: str = ""):
    """After epoch 1: at least one input-decay parameter must have changed.
    (Channels that are always observed — e.g. u__hours_since_admit — legitimately
    receive no gradient, so the check is 'any element moved', not 'all'.)"""
    if snapshot is None:
        return
    cell = find_grud_cell(model)
    w0, b0 = snapshot
    moved = (not torch.equal(cell.W_gamma_x.detach(), w0.to(cell.W_gamma_x.device))) or \
            (not torch.equal(cell.b_gamma_x.detach(), b0.to(cell.b_gamma_x.device)))
    if not moved:
        raise InputDecayFrozenError(
            f"[{tag}] GRU-D input-decay parameters (W_gamma_x, b_gamma_x) did not "
            "change during epoch 1 — their gradient is zero (v1 bug pattern). "
            "Refusing to continue. Check GRUDCell initialisation."
        )
    print(f"[{tag}] input-decay guard OK (W_gamma_x/b_gamma_x updated in epoch 1)")


def input_decay_stats(model: nn.Module) -> Optional[dict]:
    """Summary statistics of the learned input decay, recorded in summary.json."""
    cell = find_grud_cell(model)
    if cell is None:
        return None
    w = cell.W_gamma_x.detach().float().cpu()
    b = cell.b_gamma_x.detach().float().cpu()
    # gamma_x at delta = 1, 6, 24 grid hours, per channel (median across channels)
    out = {
        "W_gamma_x": {"min": float(w.min()), "median": float(w.median()), "max": float(w.max()),
                      "n_exact_zero": int((w == 0).sum())},
        "b_gamma_x": {"min": float(b.min()), "median": float(b.median()), "max": float(b.max()),
                      "n_exact_zero": int((b == 0).sum())},
        "init_range": list(INPUT_DECAY_W_INIT),
    }
    for d in (1, 6, 24):
        g = torch.exp(-torch.relu(w * d + b))
        out[f"gamma_x_median_at_delta_{d}h"] = float(g.median())
    return out


class GRUDCell(nn.Module):
    """Generalized GRU-D cell. forward returns both (h_t, x_hat)."""

    def __init__(self, input_dim: int, hidden_size: int):
        super().__init__()
        self.Dx = int(input_dim)
        self.H = int(hidden_size)

        # Input-decay parameters of gamma_x = exp(-relu(W_gamma_x * delta + b_gamma_x)).
        # v1 BUG (fixed in v2): both were initialised to exactly 0. Then the relu
        # argument is 0 for every (stay, t, channel), relu'(0) = 0 in PyTorch, the
        # gradient is identically 0, and the parameters never move (verified: all
        # 25 released v1 GRU-D-cell checkpoints had W_gamma_x == b_gamma_x == 0,
        # i.e. gamma_x == 1 => pure LOCF imputation, x_mean never used).
        # v2: W_gamma_x is drawn from U(INPUT_DECAY_W_INIT) (strictly positive), so
        # for delta > 0 the relu is in its linear region from step 0 and the
        # parameters receive gradient. b_gamma_x stays at 0. See
        # tests/test_v2_invariants.py::test_input_decay_receives_gradient.
        self.W_gamma_x = nn.Parameter(torch.empty(self.Dx))
        nn.init.uniform_(self.W_gamma_x, *INPUT_DECAY_W_INIT)
        self.b_gamma_x = nn.Parameter(torch.zeros(self.Dx))

        self.W_gamma_h = nn.Linear(self.Dx, self.H)
        self.b_gamma_h = nn.Parameter(torch.zeros(self.H))

        self.register_buffer("x_mean", torch.zeros(self.Dx))

        self.W_rz = nn.Linear(self.Dx, 2 * self.H, bias=False)
        self.U_rz = nn.Linear(self.H, 2 * self.H, bias=False)
        self.V_rz = nn.Linear(self.Dx, 2 * self.H, bias=False)
        self.b_rz = nn.Parameter(torch.zeros(2 * self.H))

        self.W_n = nn.Linear(self.Dx, self.H, bias=False)
        self.U_n = nn.Linear(self.H, self.H, bias=False)
        self.V_n = nn.Linear(self.Dx, self.H, bias=False)
        self.b_n = nn.Parameter(torch.zeros(self.H))

    def set_empirical_mean(self, mean: torch.Tensor):
        """Set the empirical feature mean used in GRU-D imputation."""
        self.x_mean.copy_(mean.detach().float())

    def forward(self, x_t, m_t, delta_t, x_last, h_prev):
        gamma_x = torch.exp(-F.relu(self.W_gamma_x * delta_t + self.b_gamma_x))
        x_hat = m_t * x_t + (1.0 - m_t) * (
            gamma_x * x_last + (1.0 - gamma_x) * self.x_mean
        )

        gamma_h = torch.exp(-F.relu(self.W_gamma_h(delta_t) + self.b_gamma_h))
        h_hat = gamma_h * h_prev

        rz = self.W_rz(x_hat) + self.U_rz(h_hat) + self.V_rz(m_t) + self.b_rz
        r_t, z_t = torch.sigmoid(rz).chunk(2, dim=-1)

        n_t = torch.tanh(
            self.W_n(x_hat) + self.U_n(r_t * h_hat) + self.V_n(m_t) + self.b_n
        )

        h_t = (1.0 - z_t) * h_hat + z_t * n_t
        return h_t, x_hat

    def forward_sequence(self, x_all, m_all, delta_all, x_last_all, h0=None):
        """Run the full GRU-D recurrence over (B, T, Dx) inputs at once.

        Mathematically identical to calling forward() per timestep (up to GEMM
        summation order). All h-independent work — decay terms, imputation, and
        the input-side gate projections — is batched over the whole sequence as
        a few large GEMMs (the same restructuring cuDNN applies to its RNNs), so
        the per-step loop is reduced to the two recurrent GEMMs plus a handful
        of fused pointwise kernels.

        Returns h_all of shape (B, T, H).
        """
        B, T, _ = x_all.shape

        # ── time-batched decay + imputation (no h dependence) ──
        gamma_x = torch.exp(-F.relu(self.W_gamma_x * delta_all + self.b_gamma_x))
        x_hat = m_all * x_all + (1.0 - m_all) * (
            gamma_x * x_last_all + (1.0 - gamma_x) * self.x_mean
        )
        gamma_h = torch.exp(-F.relu(self.W_gamma_h(delta_all) + self.b_gamma_h))

        # ── time-batched input-side gate projections ──
        x_rz = F.linear(x_hat, self.W_rz.weight) + F.linear(m_all, self.V_rz.weight) + self.b_rz
        x_n = F.linear(x_hat, self.W_n.weight) + F.linear(m_all, self.V_n.weight) + self.b_n

        # Run the whole recurrence in ONE dtype: the autocast dtype when AMP is
        # active (exactly what cuDNN RNNs do under AMP), else the input dtype.
        # Under autocast the precomputed tensors come out mixed fp32/bf16 (fp32
        # bias/buffer adds promote), and a mixed-dtype loop pays per-step
        # promotions plus uncached casts before every addmm — and torch.lerp
        # (not an autocast-managed op) raises on mixed operand dtypes.
        dev = x_all.device.type
        if torch.is_autocast_enabled(dev):
            cdt = torch.get_autocast_dtype(dev)
        else:
            cdt = x_rz.dtype

        # Time-major + contiguous so each per-step slice is a contiguous (B, ·)
        # block that addmm can consume without an extra copy.
        gamma_h = gamma_h.to(cdt).transpose(0, 1).contiguous()
        x_rz = x_rz.to(cdt).transpose(0, 1).contiguous()
        x_n = x_n.to(cdt).transpose(0, 1).contiguous()

        # Cast the recurrent weights once, outside the loop (autocast's weight
        # cache only covers leaf parameters, not .t() views).
        U_rz_t = self.U_rz.weight.t().to(cdt)
        U_n_t = self.U_n.weight.t().to(cdt)

        H = self.H
        if h0 is None:
            h = torch.zeros((B, H), device=x_all.device, dtype=cdt)
        else:
            h = h0.to(cdt)
        hs = []
        for t in range(T):
            h_hat = gamma_h[t] * h
            gates = torch.sigmoid(torch.addmm(x_rz[t], h_hat, U_rz_t))
            r_t, z_t = gates[:, :H], gates[:, H:]
            n_t = torch.tanh(torch.addmm(x_n[t], r_t * h_hat, U_n_t))
            # (1 - z) * h_hat + z * n  as a single fused kernel; safe again
            # because every operand shares cdt.
            h = torch.lerp(h_hat, n_t, z_t)
            hs.append(h)
        return torch.stack(hs, dim=1)


@torch.no_grad()
def eval_metrics_v12(model, loader, device):
    """Evaluate PR-AUC and ROC-AUC for V12 per-timestep predictions."""
    model.eval()
    ys, ps = [], []
    for batch in loader:
        batch_to_device_v12(batch, device)
        logits, _, _ = model.forward_logits(batch, sample_latent=False)
        prob = torch.sigmoid(logits)
        m = (batch["seq_mask"] * batch["time_mask"] * batch["y_mask"]) > 0.5
        if m.any():
            ys.append(batch["y"][m].detach().cpu().numpy())
            ps.append(prob[m].detach().cpu().numpy())
    if not ys:
        return {"pr_auc": float("nan"), "roc_auc": float("nan")}
    y_all = np.concatenate(ys)
    p_all = np.concatenate(ps)
    pr = float(average_precision_score(y_all, p_all))
    try:
        roc = float(roc_auc_score(y_all, p_all))
    except ValueError:
        roc = float("nan")
    return {"pr_auc": pr, "roc_auc": roc}


@torch.no_grad()
def collect_predictions_v12(model, loader, device):
    """Collect labels, probabilities, and stay IDs for stay-level bootstrap CI."""
    model.eval()
    ys, ps, stays = [], [], []
    for batch in loader:
        batch_to_device_v12(batch, device)
        logits, _, _ = model.forward_logits(batch, sample_latent=False)
        prob = torch.sigmoid(logits)
        m = (batch["seq_mask"] * batch["time_mask"] * batch["y_mask"]) > 0.5

        B, T = prob.shape
        stay_ids = batch["stay_id"].to(m.device).unsqueeze(1).expand(B, T)

        if m.any():
            ys.append(batch["y"][m].detach().cpu().numpy())
            ps.append(prob[m].detach().cpu().numpy())
            stays.append(stay_ids[m].detach().cpu().numpy())
    if not ys:
        return np.array([]), np.array([]), np.array([])
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(stays)


def _bootstrap_chunk(seeds, y_true, y_prob, stay_indices, n_stays):
    pr, roc, brier = [], [], []
    for s in seeds:
        rng = np.random.RandomState(int(s))
        sampled_stay_idx = rng.randint(0, n_stays, size=n_stays)
        sampled_obs_idx = np.concatenate(stay_indices[sampled_stay_idx])
        y_b, p_b = y_true[sampled_obs_idx], y_prob[sampled_obs_idx]
        if y_b.sum() == 0 or y_b.sum() == len(y_b):
            continue
        pr.append(float(average_precision_score(y_b, p_b)))
        try:
            roc.append(float(roc_auc_score(y_b, p_b)))
        except ValueError:
            pass
        calib_m = compute_calibration_metrics(y_b, p_b)
        if np.isfinite(calib_m["brier"]):
            brier.append(float(calib_m["brier"]))
    return pr, roc, brier


def bootstrap_ci_stay_level(y_true, y_prob, stay_ids, n_boot=1000, seed=42, n_jobs=-1):
    """Compute metric 95% CIs using cluster bootstrap by stay."""
    import time
    from joblib import Parallel, delayed

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    unique_stays = np.unique(stay_ids)
    n_stays = len(unique_stays)
    stay_indices = np.array(
        [np.where(stay_ids == sid)[0] for sid in unique_stays], dtype=object
    )

    child_seeds = np.random.SeedSequence(seed).generate_state(n_boot)
    n_cores = os.cpu_count() or 1
    n_jobs_eff = n_cores if n_jobs < 0 else max(1, n_jobs)
    if n_jobs_eff == 1 or n_boot < 256:
        chunks = [child_seeds]
        n_jobs_eff = 1
    else:
        tasks_target = max(1, n_jobs_eff * 8)
        chunks = np.array_split(child_seeds, min(tasks_target, n_boot))

    print(f"[bootstrap] start: n_boot={n_boot} n_jobs={n_jobs_eff}/{n_cores} "
          f"n_stays={n_stays} tasks={len(chunks)}", flush=True)
    t0 = time.time()
    results = Parallel(n_jobs=n_jobs_eff, prefer="processes", verbose=10)(
        delayed(_bootstrap_chunk)(c, y_true, y_prob, stay_indices, n_stays)
        for c in chunks
    )

    pr_aucs, roc_aucs, briers = [], [], []
    for result in results:
        pr_aucs.extend(result[0])
        roc_aucs.extend(result[1])
        briers.extend(result[2])

    print(f"[bootstrap] done in {time.time()-t0:.1f}s | "
          f"valid: pr={len(pr_aucs)} roc={len(roc_aucs)} brier={len(briers)}", flush=True)

    return {
        "pr_auc_ci_lo": float(np.percentile(pr_aucs, 2.5)) if pr_aucs else float("nan"),
        "pr_auc_ci_hi": float(np.percentile(pr_aucs, 97.5)) if pr_aucs else float("nan"),
        "roc_auc_ci_lo": float(np.percentile(roc_aucs, 2.5)) if roc_aucs else float("nan"),
        "roc_auc_ci_hi": float(np.percentile(roc_aucs, 97.5)) if roc_aucs else float("nan"),
        "brier_ci_lo": float(np.percentile(briers, 2.5)) if briers else float("nan"),
        "brier_ci_hi": float(np.percentile(briers, 97.5)) if briers else float("nan"),
    }


def compute_train_means_v12(store, stays_train) -> dict:
    """Return masked o mean and static mean for V12 training stays."""
    train_set = set(int(s) for s in stays_train)
    idx_list, s_list = [], []
    for sid in train_set:
        idx = store.stay_to_idx.get(sid)
        if idx is not None:
            idx_list.append(idx)
            s_list.append(store.stay_to_static[sid])
    if idx_list:
        all_idx = np.concatenate(idx_list)
    else:
        all_idx = np.array([], dtype=np.int64)

    if all_idx.size > 0 and store.arr_o.shape[1] > 0:
        o_vals = store.arr_o[all_idx]
        o_mask = store.arr_om[all_idx]
        o_masked = np.where(o_mask > 0.5, o_vals, np.nan)
        with np.errstate(all="ignore"):
            o_mean = np.nanmean(o_masked, axis=0)
        o_mean = np.where(np.isfinite(o_mean), o_mean, 0.0).astype(np.float32)
    else:
        o_mean = np.zeros(store.arr_o.shape[1], dtype=np.float32)

    if s_list and s_list[0].size > 0:
        s_arr = np.stack(s_list, axis=0)
        with np.errstate(all="ignore"):
            s_mean = np.nanmean(s_arr, axis=0).astype(np.float32)
        s_mean = np.where(np.isfinite(s_mean), s_mean, 0.0).astype(np.float32)
    else:
        s_dim = len(next(iter(store.stay_to_static.values()))) if store.stay_to_static else 0
        s_mean = np.zeros(s_dim, dtype=np.float32)

    return {"o": o_mean, "s": s_mean}


_SAFE_TYPES = (int, float, str, bool, type(None), tuple, list)


def cfg_to_full_dict(cfg) -> dict:
    """Serialize dataclass and dynamic CFG attributes to a primitive dict."""
    out = {}
    for k, v in vars(cfg).items():
        if k.startswith("_"):
            continue
        if isinstance(v, _SAFE_TYPES):
            out[k] = v
    return out


def cfg_from_full_dict(d) -> CFG:
    """Reconstruct CFG, preserving dynamic attributes outside dataclass fields."""
    cfg = CFG(**{k: v for k, v in d.items() if k in CFG.__dataclass_fields__})
    for k, v in d.items():
        if k not in CFG.__dataclass_fields__ and not k.startswith("_"):
            setattr(cfg, k, v)
    return cfg


class TeeLogger:
    """Duplicate stdout/stderr to a log file until close()."""

    def __init__(self, log_path: str):
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        self._file = open(log_path, "w", buffering=1, encoding="utf-8")
        self._stdout = sys.stdout
        self._stderr = sys.stderr
        sys.stdout = self
        sys.stderr = self

    def write(self, msg):
        self._stdout.write(msg)
        self._file.write(msg)

    def flush(self):
        self._stdout.flush()
        self._file.flush()

    def close(self):
        sys.stdout = self._stdout
        sys.stderr = self._stderr
        self._file.close()


def run_cli_with_logging(cfg, run_fn):
    """Shared model-CLI wrapper: install TeeLogger -> run_fn() -> print
    [EXECUTION COMMAND] -> close."""
    # Timestamp the log so repeated runs into the same out_dir don't overwrite
    # each other's train_log.
    _ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    _tee = TeeLogger(os.path.join(cfg.out_dir, f"train_log_{_ts}.txt"))
    try:
        run_fn()
    finally:
        print("\n" + "=" * 60)
        print("  [EXECUTION COMMAND]")
        print(f"  python {' '.join(sys.argv)}")
        print("=" * 60 + "\n")
        _tee.close()


def get_param(params: dict, name: str, fn, default):
    """Read and cast a trial parameter, falling back to the current default."""
    return fn(params[name]) if name in params else default


def _resolve_amp_dtype(cfg, device) -> torch.dtype:
    """Resolve CUDA autocast dtype from CFG while preserving fp16 defaults."""
    if "cuda" not in str(device):
        return torch.float32
    if cfg.amp_dtype == "fp16":
        return torch.float16
    if cfg.amp_dtype == "bf16":
        return torch.bfloat16
    # "auto": prefer native bf16 on CC>=8.0 GPUs (e.g. A30). bf16 needs no loss
    # scaling, so it avoids NaN divergence from fp16 forward overflow entirely.
    # Decide from is_bf16_supported alone (so a unit test can validate this
    # function via monkeypatch).
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


_ES_MIN_DELTA = 1e-4  # minimum improvement to count as early-stopping progress


def _val_bce(num, den):
    """Validation BCE: divide by the valid-label count, guarding a zero denom."""
    return num / max(1.0, den)


def _setup_amp(cfg, device):
    amp_dtype = _resolve_amp_dtype(cfg, device)
    amp_on = bool(cfg.amp and "cuda" in str(device))
    # bf16 needs no loss scaling, so enable GradScaler only for fp16.
    use_scaler = amp_on and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    # Log the selected precision once at train start (source is the CLI value:
    # auto/bf16/fp16).
    dtype_name = str(amp_dtype).rsplit(".", 1)[-1]
    print(f"[amp] dtype={dtype_name} ({cfg.amp_dtype}) | enabled={amp_on} | scaler={use_scaler}")
    return amp_dtype, amp_on, use_scaler, scaler


class NonFiniteLossError(RuntimeError):
    """Train loss diverged to NaN/Inf. Handled as a trial prune during HPO."""


def _is_finite_loss(loss) -> bool:
    """Whether the batch loss is finite (not NaN/Inf). NaN guard shared by both trainers."""
    return bool(torch.isfinite(loss).all())


def _clipped_grad_norm(model, grad_clip):
    """Clip gradients (when enabled) and return the pre-clip global grad norm.

    The returned norm is the divergence sentinel for the no-scaler (bf16/fp32)
    path: GradScaler skips optimizer steps whose grads contain inf/NaN, but the
    bf16 path has no scaler, so without this check a single overflowing
    backward turns clip_grad_norm_'s rescale into NaN weights (and poisons the
    AdamW state irrecoverably)."""
    if grad_clip and float(grad_clip) > 0:
        return torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
    grads = [p.grad.detach() for p in model.parameters() if p.grad is not None]
    if not grads:
        return torch.zeros(())
    return torch.linalg.vector_norm(
        torch.stack([torch.linalg.vector_norm(g) for g in grads]))


def _guard_train_epoch_finite(tag, ep, nan_batches, total_batches, agg_loss):
    """Check for NaN divergence at epoch end. Raise NonFiniteLossError (handled
    as a prune during HPO) if more than half the batches are non-finite or the
    aggregate loss is non-finite."""
    if total_batches > 0 and nan_batches > 0.5 * total_batches:
        raise NonFiniteLossError(
            f"[{tag}] non-finite train loss at epoch {ep} "
            f"({nan_batches}/{total_batches} non-finite batches)"
        )
    if not np.isfinite(agg_loss):
        raise NonFiniteLossError(
            f"[{tag}] non-finite train loss at epoch {ep} (aggregate={agg_loss})"
        )


def _guard_val_finite(tag, ep, va_bce):
    """Raise NonFiniteLossError if the validation BCE is non-finite."""
    if not np.isfinite(va_bce):
        raise NonFiniteLossError(
            f"[{tag}] non-finite val BCE at epoch {ep} (val_bce={va_bce})"
        )


def _guard_best_saved(tag, best_epoch, best_val):
    """Raise if no improved checkpoint was ever saved during training. Prevents
    loading regardless of whether a stale file exists (avoids a misload crash)."""
    if best_epoch < 0 or not np.isfinite(best_val):
        raise NonFiniteLossError(
            f"[{tag}] no finite best checkpoint saved "
            f"(best_epoch={best_epoch}, best_val={best_val})"
        )


# Per-fold offset so that intra-trial epoch `step`s never collide across folds
# within a single trial (fold 0 → 0.., fold 1 → 100000.., …). For the 1-split
# HPO regime step_base is always 0, so step == epoch.
_FOLD_STEP_STRIDE = 100000


def _maybe_report_and_prune(cfg, ep, val_metric):
    """Epoch-level Optuna pruning hook, threaded via cfg.

    The shared trainers (train_on_split_v12_bce / _composite) receive their
    Optuna trial through cfg attributes set by _run_cv_for_params, so the
    per-model train_fn wrappers need NO signature change. This reports the
    validation BCE (a MINIMISE quantity) at a globally monotone step and raises
    optuna.TrialPruned when the study's pruner decides the trial is hopeless.

    No-op when no trial is attached (final refit / non-Optuna default CV) or when
    pruning is disabled (cfg._optuna_prune is False, e.g. maximise studies).
    """
    trial = getattr(cfg, "_optuna_trial", None)
    if trial is None or not getattr(cfg, "_optuna_prune", False):
        return

    # Running minimum within the fold (must include pre-warmup epochs too).
    running_best = min(
        float(getattr(cfg, "_optuna_running_best", float("inf"))),
        float(val_metric),
    )
    cfg._optuna_running_best = running_best

    warmup = int(getattr(cfg, "hpo_prune_warmup_epochs", 0))
    interval = max(1, int(getattr(cfg, "hpo_prune_interval_epochs", 1)))
    if ep < warmup or (ep % interval != 0):
        return

    step_base = int(getattr(cfg, "_optuna_step_base", 0))
    trial.report(running_best, step_base + int(ep))          # running_best, not raw val_metric
    if trial.should_prune():
        raise optuna.TrialPruned(
            f"pruned at epoch {ep} "
            f"(running_best={running_best:.4f}, epoch_bce={float(val_metric):.4f})"
        )


def _prune_or_reraise(exc: BaseException, trial):
    """Convert a CV-fold training failure into an HPO trial prune.

    - CUDA OOM ("out of memory") is an environment issue, so re-raise it as-is
      (not the parameters' fault).
    - When a trial is given (=during HPO), convert NonFiniteLossError /
      RuntimeError (e.g. load shape mismatch) into optuna.TrialPruned.
    - When trial is None (=final refit), do not swallow divergence silently;
      re-raise it as-is.
    """
    if "out of memory" in str(exc).lower():
        raise exc
    if trial is None:
        raise exc
    print(f"[prune] trial pruned due to training failure: {exc}")
    raise optuna.TrialPruned(str(exc)) from exc


def train_on_split_v12_bce(
    cfg, store_tr, stays_train, store_va, stays_val,
    Do, Ds, out_dir, tag, device, *, model_class,
    max_epochs=None,
    post_init_fn=None,
    extra_init_log_fn=None,
):
    """Shared V12 BCE loop for GRU-D and Channel-wise LSTM baselines."""
    ds_tr = StayDatasetV12(store_tr, stays_train)
    ds_va = StayDatasetV12(store_va, stays_val)
    ld_tr = make_loader_v12(cfg, ds_tr, shuffle=True, drop_last=False)
    ld_va = make_loader_v12(cfg, ds_va, shuffle=False, drop_last=False)

    model = model_class(Do=Do, Ds=Ds, cfg=cfg).to(device)
    if post_init_fn is not None:
        post_init_fn(model, store_tr, stays_train, device, cfg)
    decay_snap = (input_decay_snapshot(model)
                  if bool(getattr(cfg, "input_decay_guard", True)) else None)

    bce_train_fn = nn.BCEWithLogitsLoss(reduction="none")
    bce_raw_fn = nn.BCEWithLogitsLoss(reduction="none")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    amp_dtype, amp_on, use_scaler, scaler = _setup_amp(cfg, device)

    os.makedirs(out_dir, exist_ok=True)
    best_path = os.path.join(out_dir, f"{tag}_best.pt")
    if os.path.exists(best_path):
        os.remove(best_path)   # prevent misload from a prior run / earlier trial
    best_val = float("inf")
    best_epoch = -1
    bad = 0
    max_ep = int(max_epochs) if (max_epochs and int(max_epochs) > 0) else int(cfg.epochs)

    extra_log = extra_init_log_fn(cfg) if extra_init_log_fn is not None else ""
    extra_log = f" | {extra_log}" if extra_log else ""
    print(
        f"[{tag}] max_ep={max_ep} | "
        f"patience={int(cfg.patience)}{extra_log}"
    )

    for ep in range(1, max_ep + 1):
        model.train()
        tr_loss_t = torch.zeros((), device=device, dtype=torch.float64)
        tr_n = 0
        nan_batches = 0
        total_batches = 0
        for batch in ld_tr:
            batch_to_device_v12(batch, device)
            opt.zero_grad(set_to_none=True)
            total_batches += 1
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_on):
                out = model.forward(batch, bce_loss_fn=bce_train_fn, sample_latent=False)
                loss = out["loss"]
            if not _is_finite_loss(loss):
                # Skip non-finite batches before backward (avoid grad contamination).
                opt.zero_grad(set_to_none=True)
                nan_batches += 1
                continue
            if use_scaler:
                scaler.scale(loss).backward()
                if cfg.grad_clip and cfg.grad_clip > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.grad_clip))
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                grad_norm = _clipped_grad_norm(model, cfg.grad_clip)
                if not torch.isfinite(grad_norm):
                    # Finite loss but inf/NaN grads (bf16 backward overflow /
                    # sharp loss surface): skip the step, exactly as GradScaler
                    # does on the fp16 path. Counted into the >50% epoch guard.
                    opt.zero_grad(set_to_none=True)
                    nan_batches += 1
                    continue
                opt.step()
            tr_loss_t += loss.detach().double()
            tr_n += 1
        tr_loss = (tr_loss_t.item() / max(1, tr_n))
        _guard_train_epoch_finite(tag, ep, nan_batches, total_batches, tr_loss)
        if ep == 1:
            check_input_decay_moved(model, decay_snap, tag)

        model.eval()
        va_raw_num_t = torch.zeros((), device=device, dtype=torch.float64)
        va_raw_den_t = torch.zeros((), device=device, dtype=torch.float64)
        with torch.no_grad():
            for batch in ld_va:
                batch_to_device_v12(batch, device)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_on):
                    logits, _, _ = model.forward_logits(batch, sample_latent=False)
                    y = batch["y"]
                    m_bool = ((batch["seq_mask"] * batch["time_mask"] * batch["y_mask"]) > 0.5)
                    if m_bool.any():
                        bce_raw = bce_raw_fn(logits[m_bool], y[m_bool])
                        va_raw_num_t += bce_raw.sum().detach().double()
                        va_raw_den_t += m_bool.sum().detach().double()

        va_raw_num = va_raw_num_t.item()
        va_raw_den = va_raw_den_t.item()
        va_bce = _val_bce(va_raw_num, va_raw_den)
        _guard_val_finite(tag, ep, va_bce)
        print(
            f"[{tag}] Ep {ep:03d} | train_bce={tr_loss:.4f} | val_bce={va_bce:.4f} "
            f"| best_val={best_val:.4f}"
        )

        # Epoch-level HPO pruning (no-op outside Optuna trials). Raises
        # optuna.TrialPruned to abort hopeless trials before checkpoint I/O.
        _maybe_report_and_prune(cfg, ep, va_bce)

        if va_bce < best_val - _ES_MIN_DELTA:
            best_val, best_epoch, bad = float(va_bce), int(ep), 0
            torch.save({
                "model": model.state_dict(),
                "cfg": cfg_to_full_dict(cfg),
                "best_epoch": best_epoch, "best_val_bce": best_val,
            }, best_path)
        else:
            bad += 1
            if bad >= int(cfg.patience):
                break

    # If best was never saved, raise instead of loading, regardless of whether a
    # stale file exists (stale was already removed by deleting best_path first).
    _guard_best_saved(tag, best_epoch, best_val)
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model"], strict=True)
    val_m = eval_metrics_v12(model, ld_va, device=device)

    return dict(
        best_path=best_path, best_epoch=int(ckpt["best_epoch"]),
        best_val_total=float(ckpt["best_val_bce"]),
        val_pr_auc=float(val_m["pr_auc"]),
        val_roc_auc=float(val_m["roc_auc"]),
    )


def train_on_split_v12_composite(
    cfg, store_tr, stays_train, store_va, stays_val,
    Do, Ds, out_dir, tag, device, *, model_class,
    max_epochs=None,
    post_init_fn=None,
    extra_ckpt_fn=None,
):
    """Shared V12 composite-loss loop for GR-GRU-D-style joint models.

    Training minimises the full composite objective (label BCE + reconstruction
    + beta*KL) so that reconstruction and KL still shape the latent dynamics.
    Model selection, however, is always driven by the validation BCE: early
    stopping, the checkpointed ``best_metric``, and the returned
    ``best_val_total`` all track val BCE — matching the GRU-D / Channel-LSTM
    (BCE-loop) convention. ``best_val_loss`` additionally records the composite
    validation loss for reference.
    """
    es_threshold = _ES_MIN_DELTA
    es_label = "bce"
    ds_tr = StayDatasetV12(store_tr, stays_train)
    ds_va = StayDatasetV12(store_va, stays_val)
    ld_tr = make_loader_v12(cfg, ds_tr, shuffle=True, drop_last=False)
    ld_va = make_loader_v12(cfg, ds_va, shuffle=False, drop_last=False)

    model = model_class(Do=Do, Ds=Ds, cfg=cfg).to(device)
    if post_init_fn is not None:
        post_init_fn(model, store_tr, stays_train, device, cfg)
    decay_snap = (input_decay_snapshot(model)
                  if bool(getattr(cfg, "input_decay_guard", True)) else None)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    amp_dtype, amp_on, use_scaler, scaler = _setup_amp(cfg, device)

    os.makedirs(out_dir, exist_ok=True)
    best_path = os.path.join(out_dir, f"{tag}_best.pt")
    if os.path.exists(best_path):
        os.remove(best_path)   # prevent misload from a prior run / earlier trial
    best_metric = float("inf")
    best_epoch = -1
    bad = 0
    max_ep = int(max_epochs) if (max_epochs and int(max_epochs) > 0) else int(cfg.epochs)
    monitor_start_epoch = (
        int(cfg.kl_warmup_epochs) + 1
        if int(getattr(cfg, "kl_warmup_epochs", 0)) > 0
        else 1
    )
    monitor_start_epoch = min(monitor_start_epoch, max_ep)

    print(
        f"[{tag}] monitor_from={monitor_start_epoch} | "
        f"max_ep={max_ep} | patience={int(cfg.patience)} | "
        f"early_stop={es_label}"
    )

    # va_total/va_obs/va_kl are reference-only (composite val loss for logging and
    # the checkpoint's best_val_loss). They are refreshed on full-validation epochs
    # only; NaN until the first one.
    va_total = va_obs = va_kl = float("nan")
    for ep in range(1, max_ep + 1):
        beta_now = (
            float(cfg.beta_kl) * min(1.0, ep / float(cfg.kl_warmup_epochs))
            if cfg.kl_warmup_epochs and cfg.kl_warmup_epochs > 0
            else float(cfg.beta_kl)
        )
        cfg.beta_kl_current = beta_now

        model.train()
        tr_total_t = torch.zeros((), device=device, dtype=torch.float64)
        tr_obs_t = torch.zeros((), device=device, dtype=torch.float64)
        tr_label_t = torch.zeros((), device=device, dtype=torch.float64)
        tr_kl_t = torch.zeros((), device=device, dtype=torch.float64)
        tr_n = 0
        nan_batches = 0
        total_batches = 0
        for batch in ld_tr:
            batch_to_device_v12(batch, device)
            opt.zero_grad(set_to_none=True)
            total_batches += 1
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_on):
                out = model(batch, sample_latent=True)
                loss = out["loss"]
            if not _is_finite_loss(loss):
                # Skip non-finite batches before backward (avoid grad contamination).
                opt.zero_grad(set_to_none=True)
                nan_batches += 1
                continue
            if use_scaler:
                scaler.scale(loss).backward()
                if cfg.grad_clip and cfg.grad_clip > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.grad_clip))
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                grad_norm = _clipped_grad_norm(model, cfg.grad_clip)
                if not torch.isfinite(grad_norm):
                    # Finite loss but inf/NaN grads (bf16 backward overflow /
                    # sharp loss surface): skip the step, exactly as GradScaler
                    # does on the fp16 path. Counted into the >50% epoch guard.
                    opt.zero_grad(set_to_none=True)
                    nan_batches += 1
                    continue
                opt.step()
            tr_total_t += loss.detach().double()
            tr_obs_t += out["obs_nll"].detach().double()
            tr_label_t += out["label_nll"].detach().double()
            tr_kl_t += out["kl"].detach().double()
            tr_n += 1
        _denom_tr = max(1, tr_n)
        tr_total = tr_total_t.item() / _denom_tr
        tr_obs = tr_obs_t.item() / _denom_tr
        tr_label = tr_label_t.item() / _denom_tr
        tr_kl = tr_kl_t.item() / _denom_tr
        _guard_train_epoch_finite(tag, ep, nan_batches, total_batches, tr_total)
        if ep == 1:
            check_input_decay_moved(model, decay_snap, tag)

        model.eval()
        # Every epoch: cheap val BCE via forward_logits (this alone drives early
        # stop / checkpoint selection). No recon/KL forward here.
        va_raw_num_t = torch.zeros((), device=device, dtype=torch.float64)
        va_raw_den_t = torch.zeros((), device=device, dtype=torch.float64)
        with torch.no_grad():
            for batch in ld_va:
                batch_to_device_v12(batch, device)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_on):
                    logits, _, _ = model.forward_logits(batch, sample_latent=False)
                y_valid = (
                    batch["seq_mask"] * batch["time_mask"] * batch["y_mask"]
                ).float()
                # Cast logits out of the autocast fp16 realm so the raw BCE
                # matches the fp32 precision the BCE-loop trainers use.
                raw_bce = F.binary_cross_entropy_with_logits(
                    logits.float(), batch["y"], reduction="none"
                )
                va_raw_num_t += (raw_bce * y_valid).sum().detach().double()
                va_raw_den_t += y_valid.sum().detach().double()
        va_bce = _val_bce(va_raw_num_t.item(), va_raw_den_t.item())
        _guard_val_finite(tag, ep, va_bce)
        current_metric = float(va_bce)

        # Epoch-level HPO pruning (no-op outside Optuna trials). Placed before the
        # optional full composite val forward so pruned epochs skip that cost too.
        _maybe_report_and_prune(cfg, ep, va_bce)

        # Full composite forward (recon/KL) only when we log it or checkpoint.
        is_new_best = (ep >= monitor_start_epoch) and (
            current_metric < best_metric - es_threshold
        )
        run_full_val = (ep % 5 == 0) or (ep == 1) or is_new_best
        if run_full_val:
            va_loss_t = torch.zeros((), device=device, dtype=torch.float64)
            va_obs_t = torch.zeros((), device=device, dtype=torch.float64)
            va_kl_t = torch.zeros((), device=device, dtype=torch.float64)
            va_n = 0
            with torch.no_grad():
                for batch in ld_va:
                    batch_to_device_v12(batch, device)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_on):
                        out = model(batch, sample_latent=False)
                    va_loss_t += out["loss"].detach().double()
                    va_obs_t += out["obs_nll"].detach().double()
                    va_kl_t += out["kl"].detach().double()
                    va_n += 1
            _denom_va = max(1, va_n)
            va_total = va_loss_t.item() / _denom_va
            va_obs = va_obs_t.item() / _denom_va
            va_kl = va_kl_t.item() / _denom_va

        if run_full_val:
            print(
                f"[{tag}] Ep {ep:03d} | "
                f"train={tr_total:.4f} (obs={tr_obs:.4f} lab={tr_label:.4f} kl={tr_kl:.4f}) | "
                f"val={va_total:.4f} (obs={va_obs:.4f} kl={va_kl:.4f}) | "
                f"val_bce={va_bce:.4f} | best_{es_label}={best_metric:.4f} | "
                f"beta={beta_now:.3f}"
            )
        else:
            print(
                f"[{tag}] Ep {ep:03d} | "
                f"train={tr_total:.4f} (obs={tr_obs:.4f} lab={tr_label:.4f} kl={tr_kl:.4f}) | "
                f"val_bce={va_bce:.4f} | best_{es_label}={best_metric:.4f} | "
                f"beta={beta_now:.3f}"
            )

        if ep < monitor_start_epoch:
            bad = 0
        elif current_metric < best_metric - es_threshold:
            best_metric = current_metric
            best_epoch = int(ep)
            bad = 0
            extra_ckpt = extra_ckpt_fn(cfg) if extra_ckpt_fn is not None else {}
            torch.save(
                {
                    "model": model.state_dict(),
                    "cfg": cfg_to_full_dict(cfg),
                    "best_epoch": best_epoch,
                    "best_metric": best_metric,
                    "early_stop_metric": "bce",
                    "best_val_loss": float(va_total),
                    "best_val_bce": float(va_bce),
                    # Reference-only KL/obs logging (fresh here: is_new_best
                    # forces the full composite val forward). Lets summaries
                    # report the best checkpoint's timepoint-averaged val KL
                    # (posterior-collapse comparison across composite arms).
                    "best_val_kl": float(va_kl),
                    "best_val_obs": float(va_obs),
                    **extra_ckpt,
                },
                best_path,
            )
        else:
            bad += 1
            if bad >= int(cfg.patience):
                break

    if not os.path.exists(best_path):
        # "save the last epoch if there was no improvement" fallback — allowed
        # only in the normal case where the loss is finite. If non-finite, forbid
        # the fallback save too and raise (avoid stale/misload).
        # (va_bce/tr_total are already guaranteed finite by _guard_*_finite in the
        #  loop, but defend the fallback save value once more.)
        fallback_metric = float(best_metric if np.isfinite(best_metric) else va_bce)
        if not (np.isfinite(fallback_metric) and np.isfinite(va_bce)):
            raise NonFiniteLossError(
                f"[{tag}] no finite best checkpoint saved; refusing non-finite "
                f"fallback (metric={fallback_metric}, val_bce={va_bce})"
            )
        print(f"[{tag}] WARNING: no improving checkpoint; saving final-epoch model as fallback.")
        extra_ckpt = extra_ckpt_fn(cfg) if extra_ckpt_fn is not None else {}
        torch.save(
            {
                "model": model.state_dict(),
                "cfg": cfg_to_full_dict(cfg),
                "best_epoch": int(best_epoch if best_epoch > 0 else max_ep),
                "best_metric": fallback_metric,
                "early_stop_metric": "bce",
                "best_val_loss": float(va_total),
                "best_val_bce": float(va_bce),
                "best_val_kl": float(va_kl),
                "best_val_obs": float(va_obs),
                **extra_ckpt,
            },
            best_path,
        )
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model"], strict=True)
    val_m = eval_metrics_v12(model, ld_va, device=device)

    return dict(
        best_path=best_path,
        best_epoch=int(ckpt["best_epoch"]),
        best_val_total=float(ckpt.get("best_metric", ckpt["best_val_loss"])),
        best_val_loss=float(ckpt.get("best_val_loss", float("nan"))),
        best_val_bce=float(ckpt.get("best_val_bce", float("nan"))),
        best_val_kl=float(ckpt.get("best_val_kl", float("nan"))),
        best_val_obs=float(ckpt.get("best_val_obs", float("nan"))),
        val_pr_auc=float(val_m["pr_auc"]),
        val_roc_auc=float(val_m["roc_auc"]),
    )


def _external_cv_layout_info(folds_dir: str) -> Optional[dict]:
    """Return metadata for the internal-CV/external-test layout, if present."""
    meta_path = os.path.join(folds_dir, "meta.json")
    if not os.path.exists(meta_path):
        return None
    with open(meta_path, "r") as f:
        meta = json.load(f)
    paths = meta.get("paths", {})
    if "cv" not in meta or "external_test" not in paths:
        return None

    cv_dir = os.path.join(folds_dir, paths.get("cv_dir", "cv"))
    external_test_path = os.path.join(folds_dir, paths.get("external_test", "external/test.parquet"))
    if not os.path.isdir(cv_dir) or not os.path.exists(external_test_path):
        return None

    fold_meta = paths.get("folds", {})
    if fold_meta:
        fold_names = sorted(
            fold_meta.keys(),
            key=lambda name: (
                0, int(str(name).split("_")[1])
            ) if str(name).startswith("fold_") else (1, str(name)),
        )
        fold_dirs = [os.path.join(cv_dir, name) for name in fold_names]
    else:
        fold_dirs = list_fold_dirs(cv_dir)

    it_rel = paths.get("internal_test")
    internal_test_path = os.path.join(folds_dir, it_rel) if it_rel else None
    if internal_test_path is not None and not os.path.exists(internal_test_path):
        internal_test_path = None

    return {
        "meta": meta,
        "meta_path": meta_path,
        "cv_dir": cv_dir,
        "external_test_path": external_test_path,
        "internal_test_path": internal_test_path,   # v2 (None for v1 layouts)
        "fold_dirs": fold_dirs,
    }


def _finite_mean_std(vals) -> Tuple[float, float]:
    arr = np.asarray([float(v) for v in vals if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(np.mean(arr)), float(np.std(arr))


def _binary_prediction_metrics(y_true, y_prob, stay_ids=None) -> dict:
    y = np.asarray(y_true, dtype=float).reshape(-1)
    p = np.asarray(y_prob, dtype=float).reshape(-1)
    finite = np.isfinite(y) & np.isfinite(p)
    y = y[finite]
    p = p[finite]
    y_bin = (y >= 0.5).astype(int)
    out = {
        "n_obs": int(y_bin.size),
        "n_stays": int(len(np.unique(np.asarray(stay_ids)[finite]))) if stay_ids is not None and y_bin.size else 0,
        "event_rate": float(np.mean(y_bin)) if y_bin.size else float("nan"),
        "pr_auc": float("nan"),
        "roc_auc": float("nan"),
    }
    if y_bin.size and np.unique(y_bin).size >= 2:
        out["pr_auc"] = float(average_precision_score(y_bin, p))
        try:
            out["roc_auc"] = float(roc_auc_score(y_bin, p))
        except ValueError:
            out["roc_auc"] = float("nan")
    calib = compute_calibration_metrics(y_bin, p)
    out.update({
        "brier": float(calib["brier"]),
    })
    return out


# =========================================================================
# Centralised HPO search space (designed for an n_trials=80 budget)
# =========================================================================
# Common Optuna ranges shared by every model. Coarse grids keep the shared
# subspace small enough for an 80-trial TPE budget to cover meaningfully.
SHARED_HPO_RANGES = {
    "lr":          dict(low=3e-4, high=3e-3, log=True),   # v2.2: widened (two models sat at the old lower bound)
    "enc_hidden":  dict(low=256, high=768, step=32),   # 17 values
    "fuse_hidden": dict(low=128, high=1024, step=32),  # v2.2: widened (CW-LSTM at 768, GRU-D-FC at 256)
}

# Preliminary sweeps had every model converge into a low-regularisation band
# (2.8e-8~6.7e-7), so weight_decay is fixed rather than searched.
SHARED_HPO_FIXED = {
    "weight_decay": 1e-7,
}


def suggest_shared_params(trial):
    """Suggest all shared hyperparameters from SHARED_HPO_RANGES at once."""
    r = SHARED_HPO_RANGES
    return {
        "lr":          trial.suggest_float("lr", **r["lr"]),
        "enc_hidden":  trial.suggest_int("enc_hidden", **r["enc_hidden"]),
        "fuse_hidden": trial.suggest_int("fuse_hidden", **r["fuse_hidden"]),
    }


def _enforce_fixed(cfg, name, value,  default=None):
    """Inject a cfg value fixed for this model, warning once if the user passed a
    different value.

    enforce is called every fold in the HPO fold loop, so warn only once per
    (name, old) pair (dedup via the function attribute _warned).
    """
    old = getattr(cfg, name, None)
    if old is not None and old != value and old != default:
        key = (name, old)
        if key not in _enforce_fixed._warned:
            _enforce_fixed._warned.add(key)
            print(f"[WARN] --{name}={old} is ignored; this model fixes it to {value}")
    setattr(cfg, name, value)


_enforce_fixed._warned = set()


def apply_shared_fixed(cfg):
    """Inject shared fixed values excluded from the search. Called from each
    model's enforce_cfg."""
    for k, v in SHARED_HPO_FIXED.items():
        _enforce_fixed(cfg, k, v)


def check_boundary_hits(study):
    """Return the list of hits where best_trial params sit at a search-range
    boundary (within +/-1 step)."""
    hits = []
    bt = study.best_trial
    for name, dist in bt.distributions.items():
        if not hasattr(dist, "low"):
            continue
        v = bt.params[name]
        step = getattr(dist, "step", None) or 0
        if v <= dist.low + step or v >= dist.high - step:
            hits.append({"param": name, "value": v,
                         "low": dist.low, "high": dist.high})
    return hits


def _evaluate_test_store(model, store, stays, cfg) -> dict:
    """AUROC / AUPRC / Brier (+ optional stay-level bootstrap CI) on one held-out
    store. Shared by the external (eICU) and internal (MIMIC) test blocks so both
    are computed by exactly the same code."""
    ds = StayDatasetV12(store, stays)
    ld = make_loader_v12(cfg, ds, shuffle=False, drop_last=False)
    m = eval_metrics_v12(model, ld, device=cfg.device)
    y_true, y_prob, stay_ids = collect_predictions_v12(model, ld, device=cfg.device)
    calib = compute_calibration_metrics(y_true, y_prob)
    n_boot = int(cfg.bootstrap_n)
    if n_boot > 0 and len(y_true) > 0:
        ci = bootstrap_ci_stay_level(y_true, y_prob, stay_ids, n_boot=n_boot,
                                     n_jobs=int(cfg.bootstrap_jobs))
    else:
        ci = {k: float("nan") for k in (
            "pr_auc_ci_lo", "pr_auc_ci_hi",
            "roc_auc_ci_lo", "roc_auc_ci_hi",
            "brier_ci_lo", "brier_ci_hi",
        )}
    return {
        "stays": int(len(stays)),
        "pr_auc": float(m["pr_auc"]),
        "roc_auc": float(m["roc_auc"]),
        "brier": float(calib["brier"]),
        "prevalence": float(np.mean(y_true)) if len(y_true) else float("nan"),
        **ci,
    }


def run_external_validation_v12(
    cfg, *, train_fn, model_class,
    enforce_cfg_fn=None,
    suggest_params_fn=None, apply_params_fn=None,
    pre_train_fn=None, extra_summary_fn=None,
    results_title="INTERNAL CV HPO + EXTERNAL TEST",
):
    """Run internal K-fold HPO on dev folds, then evaluate one frozen model externally."""
    set_seed(cfg.seed)
    # Fail-fast: stratified_holdout_split imports prepare_external_fold only after
    # all HPO is done. Verify the module resolves up front so a missing dependency
    # crashes immediately with a clear message rather than hours into the run.
    if importlib.util.find_spec("prepare_external_fold") is None:
        raise RuntimeError(
            "Required module 'prepare_external_fold' not found on the import path. "
            "It is needed by stratified_holdout_split for the final early-stop "
            "holdout; install/locate it before running external validation."
        )
    os.makedirs(cfg.out_dir, exist_ok=True)

    layout = _external_cv_layout_info(cfg.folds_dir)
    if layout is None:
        raise FileNotFoundError(f"No internal-CV external-test layout found under: {cfg.folds_dir}")
    cv_fold_dirs = layout["fold_dirs"]
    if not cv_fold_dirs:
        raise FileNotFoundError(f"No cv/fold_* dirs found under: {cfg.folds_dir}")

    hpo_only = bool(cfg.hpo_only)
    eval_best = bool(cfg.eval_best)
    params_json_path = getattr(cfg, "params_json", None)
    if hpo_only and eval_best:
        raise ValueError("--hpo_only and --eval_best are mutually exclusive.")
    if params_json_path:
        # File-based counterpart of --eval_best: consume optuna_best_params.json
        # directly (no Optuna DB), then run the final training only.
        _validate_params_json_flags(cfg)
        if apply_params_fn is None:
            raise ValueError("--params_json requires apply_params_fn to apply the loaded params.")
    if eval_best and optuna is None:
        raise ValueError("--eval_best requires Optuna to be installed.")
    if eval_best and apply_params_fn is None:
        raise ValueError("--eval_best requires apply_params_fn to apply study.best_trial params.")
    if eval_best and not cfg.study_storage:
        raise ValueError("--eval_best requires --study_storage pointing to an existing Optuna study.")
    if eval_best and not cfg.study_name:
        raise ValueError("--eval_best requires --study_name identifying the existing Optuna study.")

    use_optuna = (
        optuna is not None
        and apply_params_fn is not None
        and (
            eval_best
            or (
                suggest_params_fn is not None
                and int(cfg.n_trials) > 0
            )
        )
    )
    if hpo_only and not (
        optuna is not None
        and suggest_params_fn is not None
        and apply_params_fn is not None
        and int(cfg.n_trials) > 0
    ):
        raise ValueError("--hpo_only requires Optuna HPO setup and --n_trials > 0.")

    # HPO trial selection metric (v2.2: --hpo_select). Early stopping is always val BCE.
    sel_metric = str(getattr(cfg, "hpo_select", "bce") or "bce").lower()
    if sel_metric not in ("bce", "auprc"):
        raise ValueError(f"--hpo_select must be bce or auprc, got {sel_metric!r}")
    sel_direction = "minimize" if sel_metric == "bce" else "maximize"

    def _pick_selected_metric(res: dict) -> float:
        if sel_metric == "auprc":
            return float(res["val_pr_auc"])
        if "best_val_bce" in res:
            return float(res["best_val_bce"])
        return float(res["best_val_total"])

    # ── HPO folds ────────────────────────────────────────────────────────
    # Use all prepared folds (a single stratified holdout). The final refit
    # below always rebuilds the full dev set independently.
    folds_for_hpo = list(cv_fold_dirs)
    # Validation BCE minimises, so epoch-level pruning is direction-consistent.
    prune_enabled = bool(getattr(cfg, "hpo_prune", False))
    if prune_enabled and sel_direction != "minimize":
        # The pruning hook reports the running-best val BCE (a minimise quantity);
        # it is not a valid intermediate value for a maximise study.
        print(f"[hpo] epoch-level pruning DISABLED: --hpo_select {sel_metric} is a maximise objective")
        prune_enabled = False

    def _run_cv_for_params(params: dict, label: str, trial=None) -> dict:
        fold_rows = []
        for fold_pos, fold_dir in enumerate(folds_for_hpo):
            fold_id = int(os.path.basename(fold_dir).split("_")[1])
            cfg_fold = clone_cfg(cfg)
            if params and apply_params_fn is not None:
                apply_params_fn(cfg_fold, params)
            if enforce_cfg_fn is not None:
                enforce_cfg_fn(cfg_fold)
            # Thread the Optuna trial to the (unmodified) shared trainer via cfg
            # attributes so per-model train_fn wrappers need no signature change.
            # Attached AFTER clone_cfg so the Trial object is never deepcopied.
            # cfg_to_full_dict skips '_'-prefixed keys, so checkpoints stay clean.
            cfg_fold._optuna_trial = trial if prune_enabled else None
            cfg_fold._optuna_prune = bool(prune_enabled and trial is not None)
            cfg_fold._optuna_step_base = fold_pos * _FOLD_STEP_STRIDE

            max_ep = None  # always train HPO folds for the full epoch budget
            out_trial_fold = os.path.join(cfg.out_dir, "internal_cv", label, f"fold_{fold_id}")
            bundle = None
            try:
                bundle = load_fold_bundle_v12(cfg_fold, fold_dir, load_external_test=False)
                if pre_train_fn is not None:
                    pre_train_fn(cfg_fold, bundle)
                Do, Ds = len(bundle["o_cols"]), len(bundle["static_cols"])
                try:
                    res = train_fn(
                        cfg=cfg_fold,
                        store_tr=bundle["store_tr"], stays_train=bundle["stays_tr"],
                        store_va=bundle["store_va"], stays_val=bundle["stays_va"],
                        Do=Do, Ds=Ds,
                        out_dir=out_trial_fold, tag="cv", device=cfg_fold.device,
                        model_class=model_class,
                        max_epochs=max_ep,
                    )
                except (NonFiniteLossError, RuntimeError) as e:
                    # During HPO, treat a diverged/load-failed trial as a prune
                    # instead of a crash. OOM propagates as-is, and the final
                    # refit (trial=None) propagates as-is too.
                    # (optuna.TrialPruned bypasses this except and propagates up.)
                    _prune_or_reraise(e, trial)
                val_selected = _pick_selected_metric(res)
                fold_row = {
                    "fold_id": int(fold_id),
                    "train_stays": int(len(bundle["stays_tr"])),
                    "val_stays": int(len(bundle["stays_va"])),
                    "val_roc_auc": float(res.get("val_roc_auc", float("nan"))),
                    "val_pr_auc": float(res.get("val_pr_auc", float("nan"))),
                    "best_epoch": int(res["best_epoch"]),
                    "best_val_total": float(res.get("best_val_total", float("nan"))),
                    "best_val_bce": float(res.get("best_val_bce", float("nan"))),
                    "val_selected": float(val_selected),
                }
                fold_rows.append(fold_row)
                partial_mean, _ = _finite_mean_std([r["val_roc_auc"] for r in fold_rows])
                partial_sel, _ = _finite_mean_std([r["val_selected"] for r in fold_rows])
                print(
                    f"[CV {label}][fold_{fold_id}] val_AUROC={fold_row['val_roc_auc']:.4f} "
                    f"val_AUPRC={fold_row['val_pr_auc']:.4f} partial_mean_AUROC={partial_mean:.4f} "
                    f"partial_SEL[{sel_metric.upper()}]={partial_sel:.4f}"
                )
            finally:
                # Release GPU/host memory even when the trial is pruned mid-fold
                # (optuna.TrialPruned propagates straight through this finally).
                del bundle
                gc.collect()
                if "cuda" in str(cfg.device):
                    torch.cuda.empty_cache()

        mean_roc, std_roc = _finite_mean_std([r["val_roc_auc"] for r in fold_rows])
        mean_pr, std_pr = _finite_mean_std([r["val_pr_auc"] for r in fold_rows])
        mean_sel, std_sel = _finite_mean_std([r["val_selected"] for r in fold_rows])
        return {
            "folds": fold_rows,
            "mean_val_roc_auc": float(mean_roc),
            "std_val_roc_auc": float(std_roc),
            "mean_val_pr_auc": float(mean_pr),
            "std_val_pr_auc": float(std_pr),
            "mean_val_selected": float(mean_sel),
            "std_val_selected": float(std_sel),
        }

    best_params: dict = {}
    best_cv_report: dict
    study_report = None
    boundary_hits: list = []

    if params_json_path:
        # Skip HPO and the default-cfg CV entirely: apply the file's params and
        # go straight to the final refit (same downstream path as --eval_best).
        # Models apply only the keys their apply_trial_params knows, so no
        # per-model branching is needed here.
        with open(params_json_path, "r") as f:
            best_params = dict(json.load(f))
        print(f"[params_json] loaded params from {params_json_path}: "
              + " | ".join(f"{k}={v}" for k, v in best_params.items()))
        best_cv_report = {
            "folds": [],
            "mean_val_roc_auc": float("nan"), "std_val_roc_auc": float("nan"),
            "mean_val_pr_auc": float("nan"), "std_val_pr_auc": float("nan"),
            "mean_val_selected": float("nan"), "std_val_selected": float("nan"),
        }
        study_report = {
            "source": "params_json",
            "params_json": os.path.abspath(params_json_path),
        }
    elif use_optuna:
        sampler = optuna.samplers.TPESampler(seed=int(cfg.optuna_seed), multivariate=True)
        storage = cfg.study_storage
        study_name = cfg.study_name or "internal_cv_hpo"
        # Pruner: MedianPruner for epoch-level pruning when the study minimises
        # (val BCE). n_warmup_steps=0 — the intra-trial epoch warmup is enforced
        # per-fold in _maybe_report_and_prune (fold-relative epochs), which is
        # more intuitive than an absolute global step threshold. Otherwise NoOp.
        if prune_enabled:
            pruner = optuna.pruners.MedianPruner(
                n_startup_trials=int(cfg.hpo_prune_startup_trials),
                n_warmup_steps=0,
            )
            print(
                "[hpo] epoch-level pruning ON (MedianPruner, "
                f"startup_trials={int(cfg.hpo_prune_startup_trials)}, "
                f"warmup_epochs={int(cfg.hpo_prune_warmup_epochs)}, "
                f"interval={int(cfg.hpo_prune_interval_epochs)})"
            )
        else:
            pruner = optuna.pruners.NopPruner()
        if eval_best:
            study = optuna.load_study(
                study_name=cfg.study_name,
                storage=cfg.study_storage,
            )
        elif storage:
            study = optuna.create_study(
                study_name=study_name,
                direction=sel_direction,
                sampler=sampler,
                pruner=pruner,
                storage=storage,
                load_if_exists=True,
            )
        else:
            study = optuna.create_study(
                study_name="internal_cv_hpo",
                direction=sel_direction,
                sampler=sampler,
                pruner=pruner,
            )

        def objective(trial):
            params = suggest_params_fn(trial)
            report = _run_cv_for_params(params, f"trial_{trial.number:04d}", trial=trial)
            trial.set_user_attr("cv_folds", report["folds"])
            trial.set_user_attr("mean_val_roc_auc", report["mean_val_roc_auc"])
            trial.set_user_attr("std_val_roc_auc", report["std_val_roc_auc"])
            trial.set_user_attr("mean_val_pr_auc", report["mean_val_pr_auc"])
            trial.set_user_attr("std_val_pr_auc", report["std_val_pr_auc"])
            trial.set_user_attr("mean_val_selected", report["mean_val_selected"])
            trial.set_user_attr("std_val_selected", report["std_val_selected"])
            params_str = " | ".join(f"{k}={v}" for k, v in params.items())
            print(
                f"[TRIAL {trial.number:03d}/{cfg.n_trials}] "
                f"mean_val_AUROC={report['mean_val_roc_auc']:.4f} "
                f"+/- {report['std_val_roc_auc']:.4f} "
                f"SEL[{sel_metric.upper()}]={report['mean_val_selected']:.4f} "
                f"+/- {report['std_val_selected']:.4f} | {params_str}"
            )
            if not np.isfinite(report["mean_val_selected"]):
                return float("inf") if sel_direction == "minimize" else -1.0
            return float(report["mean_val_selected"])

        if not eval_best:
            n_trials_total = int(cfg.n_trials_total or 0)
            if storage and n_trials_total > 0:
                callbacks = [
                    optuna.study.MaxTrialsCallback(
                        int(n_trials_total),
                        states=(TrialState.COMPLETE,),
                    )
                ]
                complete_trials = sum(1 for t in study.trials if t.state == TrialState.COMPLETE)
                if complete_trials < n_trials_total:
                    study.optimize(objective, n_trials=10 ** 9, callbacks=callbacks)
            else:
                # v2: --n_trials is the study's TOTAL budget (COMPLETE + PRUNED
                # trials). On a resumed sqlite study (load_if_exists) only the
                # remainder is run, so a crash + re-run cannot inflate one arm's
                # budget. Crashed trials (FAIL, or left RUNNING) do not count.
                n_done = sum(1 for t in study.trials
                             if t.state in (TrialState.COMPLETE, TrialState.PRUNED))
                n_left = max(0, int(cfg.n_trials) - n_done)
                if n_done:
                    print(f"[hpo] resuming study: {n_done} finished trial(s) found, "
                          f"running {n_left} more (budget {int(cfg.n_trials)})")
                if n_left > 0:
                    study.optimize(objective, n_trials=n_left)
        n_complete = sum(1 for t in study.trials if t.state == TrialState.COMPLETE)
        n_pruned = sum(1 for t in study.trials if t.state == TrialState.PRUNED)
        n_failed = sum(1 for t in study.trials if t.state == TrialState.FAIL)
        print(f"trials: complete={n_complete} pruned={n_pruned} failed={n_failed}")
        try:
            best_trial = study.best_trial
        except ValueError as exc:
            raise ValueError("Optuna study has no completed best_trial to evaluate.") from exc
        best_params = dict(best_trial.params)
        boundary_hits = check_boundary_hits(study)
        for hit in boundary_hits:
            print(
                f"[WARN] HPO boundary hit: {hit} — "
                "consider widening this parameter's range and re-searching"
            )
        best_cv_report = {
            "folds": best_trial.user_attrs.get("cv_folds", []),
            "mean_val_roc_auc": float(best_trial.user_attrs.get("mean_val_roc_auc", study.best_value)),
            "std_val_roc_auc": float(best_trial.user_attrs.get("std_val_roc_auc", float("nan"))),
            "mean_val_pr_auc": float(best_trial.user_attrs.get("mean_val_pr_auc", float("nan"))),
            "std_val_pr_auc": float(best_trial.user_attrs.get("std_val_pr_auc", float("nan"))),
            "mean_val_selected": float(best_trial.user_attrs.get("mean_val_selected", study.best_value)),
            "std_val_selected": float(best_trial.user_attrs.get("std_val_selected", float("nan"))),
        }
        n_pruned_trials = sum(1 for t in study.trials if t.state == TrialState.PRUNED)
        study_report = {
            "n_trials": int(len(study.trials)),
            "n_pruned": int(n_pruned_trials),
            "cv_folds_used": int(len(folds_for_hpo)),
            "epoch_pruning": bool(prune_enabled),
            "best_trial_number": int(best_trial.number),
            "hpo_selection": sel_metric,
            "selection_direction": sel_direction,
            "best_value_mean_val_selected": float(study.best_value),
            "best_trial_mean_val_roc_auc": float(best_cv_report["mean_val_roc_auc"]),
            "trials": [
                {
                    "number": int(t.number),
                    "value": float(t.value) if t.value is not None and np.isfinite(t.value) else None,
                    "state": str(t.state),
                    "params": dict(t.params),
                    "mean_val_roc_auc": t.user_attrs.get("mean_val_roc_auc"),
                    "std_val_roc_auc": t.user_attrs.get("std_val_roc_auc"),
                    "mean_val_pr_auc": t.user_attrs.get("mean_val_pr_auc"),
                    "std_val_pr_auc": t.user_attrs.get("std_val_pr_auc"),
                    "mean_val_selected": t.user_attrs.get("mean_val_selected"),
                    "std_val_selected": t.user_attrs.get("std_val_selected"),
                }
                for t in study.trials
            ],
        }
        # v2: write the frozen best params as soon as HPO ends (v1 wrote them only
        # on the --eval_best path), so they can be inspected/recorded before any
        # final training and used by --params_json (grud_matched).
        if not eval_best:
            with open(os.path.join(cfg.out_dir, "optuna_best_params.json"), "w") as f:
                json.dump(best_params, f, indent=2)
        if hpo_only:
            print(
                f"[hpo_only] study has {len(study.trials)} trials, "
                f"best={study.best_value:.4f} (trial {best_trial.number}); "
                "skipping final refit/external eval"
            )
            return {
                "mode": "internal_cv_hpo_only",
                "hpo_boundary_hits": boundary_hits,
                "cv_hpo": {
                    "hpo_selection": sel_metric,
                    "selection_direction": sel_direction,
                    "cv_folds_prepared": int(len(cv_fold_dirs)),
                    "cv_folds_used": int(len(folds_for_hpo)),
                    "epoch_pruning": bool(prune_enabled),
                    "best_params": best_params,
                    "mean_val_selected": float(best_cv_report.get("mean_val_selected", float("nan"))),
                    "std_val_selected": float(best_cv_report.get("std_val_selected", float("nan"))),
                    "mean_val_roc_auc": float(best_cv_report.get("mean_val_roc_auc", float("nan"))),
                    "std_val_roc_auc": float(best_cv_report.get("std_val_roc_auc", float("nan"))),
                    "folds": best_cv_report.get("folds", []),
                    "study": study_report,
                },
            }
        with open(os.path.join(cfg.out_dir, "optuna_best_params.json"), "w") as f:
            json.dump(best_params, f, indent=2)
    else:
        best_cv_report = _run_cv_for_params({}, "default")

    cfg_final = clone_cfg(cfg)
    if best_params and apply_params_fn is not None:
        apply_params_fn(cfg_final, best_params)
    if enforce_cfg_fn is not None:
        enforce_cfg_fn(cfg_final)

    final_fold_dir = cv_fold_dirs[0]
    final_bundle = load_fold_bundle_v12(cfg_final, final_fold_dir, load_external_test=True)
    # NOTE: pre_train_fn is deliberately NOT called here. It is invoked below,
    # AFTER the early-stop resplit, against a bundle whose store_tr/stays_tr
    # point at the new training set — so any store-dependent setup sees the
    # data actually trained on (see resplit block).

    Do, Ds = (
        len(final_bundle["o_cols"]),
        len(final_bundle["static_cols"]),
    )

    # ── Final early-stop holdout: fresh stratified resplit of the FULL dev set ──
    # Instead of reusing fold 0's val split (which HPO already selected on), we
    # rebuild a single store over fold 0 train+val and draw a NEW stratified
    # train / early-stop partition with a FIXED seed. train and early-stop share
    # the same unified store and differ only by their stay-id lists.
    df_dev = pd.concat(
        [final_bundle["df_tr"], final_bundle["df_va"]], ignore_index=True
    )
    store_dev = ArrayStoreV12(
        df_dev,
        o_cols=final_bundle["o_cols"], o_mask_cols=final_bundle["o_mask_cols"],
        static_cols=final_bundle["static_cols"],
        y_col=final_bundle["y_col"], y_mask_col=final_bundle["y_mask_col"],
        time_mask_col=final_bundle["time_mask_col"],
        stay_col=final_bundle["stay_col"], time_col=final_bundle["time_col"],
    )
    n_tr0, n_va0 = len(final_bundle["stays_tr"]), len(final_bundle["stays_va"])
    frac_used = (
        cfg_final.final_holdout_frac
        if cfg_final.final_holdout_frac is not None
        else n_va0 / max(1, (n_tr0 + n_va0))
    )
    resplit_balance: dict = {}
    new_train_stays, new_es_stays = stratified_holdout_split(
        df_dev, seed=cfg_final.final_holdout_seed, frac=frac_used,
        stay_col=final_bundle["stay_col"], time_col=final_bundle["time_col"],
        y_col=final_bundle["y_col"], y_mask_col=final_bundle["y_mask_col"],
        time_mask_col=final_bundle["time_mask_col"],
        groups=final_bundle.get("stay_groups"),
        strata_tol=final_bundle["meta"].get("cv", {}).get("strata_tol"),
        balance_out=resplit_balance,
    )
    print(
        f"[final resplit] unit={'patient' if final_bundle.get('stay_groups') is not None else 'stay'} "
        f"full_dev={n_tr0 + n_va0} stays -> "
        f"train={len(new_train_stays)} / early_stop={len(new_es_stays)} "
        f"(seed={cfg_final.final_holdout_seed}, frac={frac_used:.4f})"
    )

    # Point the bundle's train/early-stop views at the resplit before any
    # pre-train setup, so store_tr/stays_tr describe the set we actually train
    # on (store_te/stays_te are untouched — external eval is unaffected).
    final_bundle["store_tr"], final_bundle["stays_tr"] = store_dev, new_train_stays
    final_bundle["store_va"], final_bundle["stays_va"] = store_dev, new_es_stays
    # Now run pre_train_fn against the resplit bundle. For GR-GRU-D this
    # injects recon meta into cfg (store-independent); the GRU-D empirical mean is
    # computed separately by post_init_fn INSIDE train_fn, which receives
    # store_tr=store_dev / stays_train=new_train_stays below — so both paths now
    # key off the new training set.
    if pre_train_fn is not None:
        pre_train_fn(cfg_final, final_bundle)

    # Per-seed layout (opt-in, multi-seed stages): the final model goes under
    # final_model/seed_<s>/ INSIDE the arm's out_dir instead of passing a
    # per-seed --out_dir. Rationale: out_dir stays the arm root, so the Optuna
    # study DB (read-only here) and optuna_best_params.json keep their single
    # per-arm location, and repeated --seed runs differ only in the final-model
    # subdir and the summary filename.
    if bool(getattr(cfg, "final_seed_subdir", False)):
        final_out = os.path.join(cfg.out_dir, "final_model", f"seed_{int(cfg_final.seed)}")
    else:
        final_out = os.path.join(cfg.out_dir, "final_model")
    # Re-seed IMMEDIATELY before the final training. The entry-point set_seed
    # alone left the final RNG state dependent on how much randomness was
    # consumed before this point (study loading, HPO trials, resplit), so the
    # same --seed could produce different final initialisations. INTENTIONAL
    # reproducibility change (may alter previously observed single-seed
    # results): same seed = same init/loader order from here on.
    set_seed(cfg_final.seed)
    final_res = train_fn(
        cfg=cfg_final,
        store_tr=final_bundle["store_tr"], stays_train=final_bundle["stays_tr"],
        store_va=final_bundle["store_va"], stays_val=final_bundle["stays_va"],
        Do=Do, Ds=Ds,
        out_dir=final_out, tag="final", device=cfg_final.device,
        model_class=model_class,
    )

    ckpt = torch.load(final_res["best_path"], map_location=cfg.device)
    cfg_loaded = cfg_from_full_dict(ckpt["cfg"])
    if enforce_cfg_fn is not None:
        enforce_cfg_fn(cfg_loaded)
    if pre_train_fn is not None:
        pre_train_fn(cfg_loaded, final_bundle)

    model = model_class(Do=Do, Ds=Ds, cfg=cfg_loaded).to(cfg.device)
    model.load_state_dict(ckpt["model"], strict=True)

    # ── External test (eICU-CRD) ──
    ext_block = _evaluate_test_store(model, final_bundle["store_te"], final_bundle["stays_te"], cfg)
    test_m = {"pr_auc": ext_block["pr_auc"], "roc_auc": ext_block["roc_auc"]}
    test_calib = {"brier": ext_block["brier"]}
    boot_ci = {k: v for k, v in ext_block.items() if k.endswith(("_ci_lo", "_ci_hi"))}

    # ── v2: Internal test (MIMIC-IV, patient-disjoint, never used for selection) ──
    int_block = None
    if layout.get("internal_test_path"):
        it_bundle = load_fold_bundle_v12(cfg_final, final_fold_dir, load_external_test=True,
                                         test_split="internal")
        if (list(it_bundle["o_cols"]) != list(final_bundle["o_cols"])
                or list(it_bundle["static_cols"]) != list(final_bundle["static_cols"])):
            raise RuntimeError("internal-test bundle columns differ from the external bundle")
        int_block = _evaluate_test_store(model, it_bundle["store_te"], it_bundle["stays_te"], cfg)
        del it_bundle
        gc.collect()

    extra_summary = (
        extra_summary_fn(cfg_loaded, final_bundle, final_res)
        if extra_summary_fn is not None
        else {}
    )
    full_dev_stays = sorted(set(map(int, final_bundle["stays_tr"])) | set(map(int, final_bundle["stays_va"])))
    summary = {
        "mode": "internal_cv_hpo_external_validation",
        # Training seed of THIS final model (multi-seed runs vary only this;
        # split/bootstrap seeds are fixed elsewhere and recorded below).
        "seed": int(cfg_final.seed),
        "hpo_boundary_hits": boundary_hits,
        "layout_meta": layout["meta"].get("cv", {}),
        "paths": {
            "folds_dir": cfg.folds_dir,
            "external_test": os.path.relpath(layout["external_test_path"], cfg.folds_dir).replace("\\", "/"),
            "internal_test": (os.path.relpath(layout["internal_test_path"], cfg.folds_dir).replace("\\", "/")
                              if layout.get("internal_test_path") else None),
            "final_model": final_res["best_path"],
        },
        "cv_hpo": {
            "hpo_selection": sel_metric,
            "selection_direction": sel_direction,
            "cv_folds_prepared": int(len(cv_fold_dirs)),
            "cv_folds_used": int(len(folds_for_hpo)),
            "epoch_pruning": bool(prune_enabled),
            "best_params": best_params if best_params else None,
            "mean_val_selected": float(best_cv_report.get("mean_val_selected", float("nan"))),
            "std_val_selected": float(best_cv_report.get("std_val_selected", float("nan"))),
            "mean_val_roc_auc": float(best_cv_report.get("mean_val_roc_auc", float("nan"))),
            "std_val_roc_auc": float(best_cv_report.get("std_val_roc_auc", float("nan"))),
            "folds": best_cv_report.get("folds", []),
            "study": study_report,
        },
        "final_training": {
            # Counts reflect the NEW stratified resplit actually used for the
            # final model (not fold 0's original train/val split).
            "train_stays": int(len(new_train_stays)),
            "early_stop_val_stays": int(len(new_es_stays)),
            "full_dev_stays": int(len(full_dev_stays)),
            "early_stop_holdout": f"resplit(seed={cfg_final.final_holdout_seed}, frac={frac_used:.4f})",
            "split_unit": "patient" if final_bundle.get("stay_groups") is not None else "stay",
            "final_holdout_seed": int(cfg_final.final_holdout_seed),
            "final_holdout_frac": float(frac_used),
            "strata_balance": resplit_balance or None,   # v2 (None for stay-level resplit)
            "best_epoch": int(final_res["best_epoch"]),
            "val_pr_auc": float(final_res["val_pr_auc"]),
            "val_roc_auc": float(final_res["val_roc_auc"]),
        },
        "external_test": ext_block,
        "internal_test": int_block,                 # v2 (None if no internal test)
        "input_decay": input_decay_stats(model),    # v2 (None for CW-LSTM)
        "dims": {"Do": Do, "Ds": Ds},
        "o_cols": list(final_bundle["o_cols"]),
        **extra_summary,
    }

    summary_name = (
        f"summary_seed_{int(cfg_final.seed)}.json"
        if bool(getattr(cfg, "final_seed_subdir", False))
        else "summary.json"
    )
    with open(os.path.join(cfg.out_dir, summary_name), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print(f"  RESULTS - {results_title}")
    print("=" * 70)
    print(
        f"  Internal CV val AUROC: "
        f"{summary['cv_hpo']['mean_val_roc_auc']:.4f} +/- "
        f"{summary['cv_hpo']['std_val_roc_auc']:.4f}"
    )
    print(
        f"  External AUPRC={test_m['pr_auc']:.4f} "
        f"({boot_ci['pr_auc_ci_lo']:.4f}-{boot_ci['pr_auc_ci_hi']:.4f}) | "
        f"AUROC={test_m['roc_auc']:.4f} "
        f"({boot_ci['roc_auc_ci_lo']:.4f}-{boot_ci['roc_auc_ci_hi']:.4f})"
    )
    print(
        f"  Brier={test_calib['brier']:.4f} "
        f"({boot_ci['brier_ci_lo']:.4f}-{boot_ci['brier_ci_hi']:.4f})"
    )
    if int_block is not None:
        print(
            f"  Internal AUPRC={int_block['pr_auc']:.4f} | AUROC={int_block['roc_auc']:.4f} "
            f"| Brier={int_block['brier']:.4f} (stays={int_block['stays']})"
        )
    print("=" * 70)

    del model
    if "cuda" in str(cfg.device):
        torch.cuda.empty_cache()
    return summary


def _validate_params_json_flags(cfg):
    """Fail fast on contradictory --params_json flag combinations. Called both
    from run_main_v12 (before any layout/data work, so the CLI error is
    immediate) and from run_external_validation_v12 (kept self-contained)."""
    pj = getattr(cfg, "params_json", None)
    if not pj:
        return
    if bool(cfg.eval_best):
        raise ValueError("--params_json and --eval_best are mutually exclusive.")
    if bool(cfg.hpo_only):
        raise ValueError("--params_json and --hpo_only are mutually exclusive.")
    if int(cfg.n_trials) > 0:
        raise ValueError("--params_json is mutually exclusive with --n_trials > 0 (no HPO is run).")
    if not os.path.exists(pj):
        raise FileNotFoundError(f"--params_json file not found: {pj}")


def run_main_v12(
    cfg, *, train_fn, model_class,
    enforce_cfg_fn=None,
    suggest_params_fn=None, apply_params_fn=None,
    pre_train_fn=None, extra_summary_fn=None,
    results_title="V12 Hold Out",
):
    _validate_params_json_flags(cfg)
    if _external_cv_layout_info(cfg.folds_dir) is None:
        raise FileNotFoundError(
            f"external-validation layout (meta.json + cv/ + external/test) is required: {cfg.folds_dir}"
        )
    return run_external_validation_v12(
        cfg, train_fn=train_fn, model_class=model_class,
        enforce_cfg_fn=enforce_cfg_fn, suggest_params_fn=suggest_params_fn,
        apply_params_fn=apply_params_fn,
        pre_train_fn=pre_train_fn,
        extra_summary_fn=extra_summary_fn,
        results_title=results_title,
    )


# Public API — the names model files (grgrud*, grud*, cwlstm, …) import
# from model_base. Kept explicit so `from model_base import *` does not leak
# third-party imports (np, torch, F, …).
__all__ = [
    # config
    "CFG",
    "cfg_from_args",
    "cfg_from_full_dict",
    "cfg_to_full_dict",
    "clone_cfg",
    # data loading / batching
    "ArrayStoreV12",
    "StayDatasetV12",
    "BucketBatchSampler",
    "batch_to_device_v12",
    "collate_pad_v12",
    "make_loader_v12",
    "load_fold_bundle_v12",
    "list_fold_dirs",
    "sorted_unique_stays",
    "assert_disjoint",
    "stratified_holdout_split",
    # preprocessing helpers
    "read_any",
    "pick_first_existing",
    "ensure_int01",
    "ensure_numeric",
    "apply_excludes",
    "add_static_ohe_by_stay",
    "compute_standardizer",
    "apply_standardizer",
    "compute_train_means_v12",
    # models / building blocks
    "GRUDCell",
    "INPUT_DECAY_W_INIT",
    "InputDecayFrozenError",
    "find_grud_cell",
    "input_decay_snapshot",
    "check_input_decay_moved",
    "input_decay_stats",
    "_FuseModelBase",
    # sequence helpers
    "compute_delta_from_mask",
    "compute_last_observed",
    # evaluation / metrics
    "eval_metrics_v12",
    "collect_predictions_v12",
    "compute_calibration_metrics",
    "bootstrap_ci_stay_level",
    # HPO search space
    "SHARED_HPO_RANGES",
    "SHARED_HPO_FIXED",
    "suggest_shared_params",
    "apply_shared_fixed",
    "_enforce_fixed",
    "check_boundary_hits",
    # training / runners
    "NonFiniteLossError",
    "train_on_split_v12_bce",
    "train_on_split_v12_composite",
    "run_external_validation_v12",
    "_external_cv_layout_info",
    "run_main_v12",
    # CLI / misc utilities
    "build_common_argparser",
    "run_cli_with_logging",
    "TeeLogger",
    "get_param",
    "set_seed",
    "make_smoke_batch",
]

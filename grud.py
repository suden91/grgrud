"""
grud.py - GRU-D baseline (Che et al., Scientific Reports 2018).
v2 key: `grud` (v1 file: gru_d.py). (--params_json still works for ad-hoc
fixed-hyperparameter runs; the v1 `grud_matched` arm is not part of v2.)

v2: the shared GRUDCell now initialises the input-decay weights strictly
positive, so gamma_x is actually learned (v1: frozen at 1 => LOCF).

This file keeps only the model-specific GRU-D architecture and thin wrappers
around the shared V12 training/CV utilities in model_base.py.
"""
from __future__ import annotations

import sys
import torch
import torch.nn as nn

from model_base import (
    CFG,
    find_grud_cell,
    GRUDCell,
    _FuseModelBase,
    _enforce_fixed,
    apply_shared_fixed,
    build_common_argparser,
    cfg_from_args,
    compute_delta_from_mask,
    compute_last_observed,
    compute_train_means_v12,
    get_param,
    make_smoke_batch,
    run_cli_with_logging,
    run_main_v12,
    suggest_shared_params,
    train_on_split_v12_bce,
)


# =========================================================================
# GRU-D Model (V12 pipeline)
# =========================================================================
class GRUDModel(_FuseModelBase):
    def __init__(self, Do: int, Ds: int, cfg: CFG):
        super().__init__()
        self.cfg = cfg
        self.Do, self.Ds = Do, Ds

        self.decay_dim = Do

        hidden = int(cfg.enc_hidden)
        self.grud_cell = GRUDCell(
            input_dim=self.decay_dim, hidden_size=hidden,
        )
        self.hidden_size = hidden

        self._init_fuse(hidden + Ds, cfg)

    def _run_grud(self, x_all, m_all):
        delta = compute_delta_from_mask(m_all)
        x_last = compute_last_observed(x_all, m_all)
        # Sequence-level fast path: identical math to the per-step cell loop,
        # with all h-independent projections batched over time (cuDNN-style).
        return self.grud_cell.forward_sequence(x_all, m_all, delta, x_last)

    def forward_logits(self, batch, sample_latent=False):
        o, om = batch["o"], batch["o_mask"]
        h_all = self._run_grud(o, om)
        logits = self._assemble_logits(h_all, batch)
        return logits, o.new_tensor(0.0), o.new_tensor(0.0)

    # _assemble_logits + forward(BCE) are inherited from _FuseModelBase.


def _post_init_grud(model, store_tr, stays_train, device, cfg):
    means = compute_train_means_v12(store_tr, stays_train)
    model.grud_cell.set_empirical_mean(torch.from_numpy(means["o"]).to(device))


# ---- uniform arm API (consumed by model_registry.py) ----
MODEL_KEY = "grud"
MODEL_CLASS = GRUDModel
PRE_TRAIN_FN = None
POST_INIT_FN = _post_init_grud


# =========================================================================
# Optuna param space
# =========================================================================
def apply_trial_params(cfg, params: dict):
    cfg.lr = get_param(params, "lr", float, cfg.lr)
    cfg.enc_hidden = get_param(params, "enc_hidden", int, cfg.enc_hidden)
    cfg.fuse_hidden = get_param(params, "fuse_hidden", int, cfg.fuse_hidden)


def suggest_trial_params(trial):
    return suggest_shared_params(trial)


# =========================================================================
# Config enforcement
# =========================================================================
def enforce_cfg(cfg):
    _enforce_fixed(cfg, "scale_o", True)
    _enforce_fixed(cfg, "scale_s_num", True)
    _enforce_fixed(cfg, "amp", True)
    _enforce_fixed(cfg, "grad_clip", 1.0)
    _enforce_fixed(cfg, "lambda_death", 1.0)
    _enforce_fixed(cfg, "beta_kl", 0.0, default=1.0)
    apply_shared_fixed(cfg)


enforce_grud_cfg = enforce_cfg   # v1 name kept as an alias

# =========================================================================
# Thin wrappers around model_base V12 runners
# =========================================================================
def train_on_split(
    cfg, store_tr, stays_train, store_va, stays_val,
    Do, Ds, out_dir, tag, device,
    max_epochs=None, model_class=None,
):
    return train_on_split_v12_bce(
        cfg, store_tr, stays_train, store_va, stays_val,
        Do, Ds, out_dir, tag, device,
        model_class=model_class or GRUDModel,
        max_epochs=max_epochs,
        post_init_fn=_post_init_grud,
    )

def run_main(
    cfg, *, train_fn=None, model_class=None, enforce_cfg_fn=None,
    suggest_params_fn=None, apply_params_fn=None,
):
    return run_main_v12(
        cfg,
        train_fn=train_fn or train_on_split,
        model_class=model_class or GRUDModel,
        enforce_cfg_fn=enforce_cfg_fn,
        suggest_params_fn=suggest_params_fn,
        apply_params_fn=apply_params_fn,
        results_title="GRU-D internal single stratified holdout + external test (V12 pipeline)",
    )


def run_cpu_smoke_test():
    """CPU random-tensor smoke: shapes/finiteness with no e/edh inputs."""
    B, T, Do, Ds = 2, 5, 4, 3
    cfg = CFG()
    cfg.enc_hidden = 8
    cfg.fuse_hidden = 7
    cfg.fuse_layers = 1
    cfg.dropout = 0.0
    enforce_cfg(cfg)

    torch.manual_seed(11)
    model = GRUDModel(Do=Do, Ds=Ds, cfg=cfg)
    model.grud_cell.set_empirical_mean(torch.zeros(model.decay_dim))

    batch = make_smoke_batch(B, T, Do, Ds)

    logits, _, _ = model.forward_logits(batch)
    assert logits.shape == (B, T)
    assert torch.isfinite(logits).all()

    bce_fn = nn.BCEWithLogitsLoss(reduction="none")
    out = model.forward(batch, bce_fn)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    # v2 regression check: input decay must receive gradient (v1 bug).
    g = find_grud_cell(model).W_gamma_x.grad
    assert g is not None and float(g.abs().sum()) > 0.0, \
        "W_gamma_x received zero gradient — GRU-D input decay is frozen (v1 bug)"
    # Causality: perturbing o[:, -1] must not change earlier logits.
    b2 = dict(batch); b2["o"] = batch["o"].clone(); b2["o"][:, -1] += 1.0
    with torch.no_grad():
        l1, _, _ = model.forward_logits(batch)
        l2, _, _ = model.forward_logits(b2)
    assert torch.allclose(l1[:, :-1], l2[:, :-1], atol=1e-6)
    print("[smoke] grud CPU smoke passed")


if __name__ == "__main__":
    parser = build_common_argparser(
        description="GRU-D baseline (Che et al. 2018): V12 pipeline, observations "
                    "as decay targets, statics in the label head only, predict "
                    "from h_t."
    )
    parser.add_argument("--bootstrap_n", type=int, default=0,
                        help="Bootstrap iterations for test CI (0=disabled)")
    parser.add_argument("--smoke", action="store_true",
                        help="Run a CPU random-tensor smoke test and exit")
    args = parser.parse_args()
    if args.smoke:
        run_cpu_smoke_test()
        sys.exit(0)
    cfg = cfg_from_args(args)
    cfg.bootstrap_n = int(args.bootstrap_n)
    enforce_cfg(cfg)

    run_cli_with_logging(cfg, lambda: run_main(
        cfg,
        train_fn=train_on_split,
        model_class=GRUDModel,
        enforce_cfg_fn=enforce_cfg,
        suggest_params_fn=suggest_trial_params,
        apply_params_fn=apply_trial_params,
    ))

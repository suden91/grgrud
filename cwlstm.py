"""
cwlstm.py - Channel-wise LSTM + deep supervision baseline (CW-LSTM).
v2 key: `cwlstm` (v1 file/key: channel_lstm.py / channel_lstm).
Does not use the GRU-D cell, so it is not affected by the v1 input-decay bug;
it is still retrained in v2 because the data split changed (patient-level +
internal test).

Reference
---------
Harutyunyan, H. et al. "Multitask learning and benchmarking with clinical
time series data." Scientific Data 6, 96 (2019).
"""
from __future__ import annotations

import sys

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from model_base import (
    CFG,
    compute_last_observed,
    _FuseModelBase,
    _enforce_fixed,
    apply_shared_fixed,
    build_common_argparser,
    cfg_from_args,
    get_param,
    make_smoke_batch,
    run_cli_with_logging,
    run_main_v12,
    suggest_shared_params,
    train_on_split_v12_bce,
)


# =========================================================================
# Channel-wise LSTM encoder
# =========================================================================
class ChannelWiseLSTMEncoder(nn.Module):
    """Per-channel unidirectional LSTM bank."""

    def __init__(self, Do: int, ch_hidden: int, cfg: CFG = None):
        super().__init__()
        self.Do = int(Do)
        self.ch_hidden = int(ch_hidden)
        self.channel_checkpoint = bool(getattr(cfg, "cw_channel_checkpoint", False))
        self.channels = nn.ModuleList([
            nn.LSTM(
                input_size=2, hidden_size=ch_hidden,
                num_layers=1, batch_first=True, bidirectional=False,
            )
            for _ in range(self.Do)
        ])

    def forward(self, o: torch.Tensor, om: torch.Tensor) -> torch.Tensor:
        # o, om: (B, T, Do) -> (B, T, Do * ch_hidden)
        if self.channel_checkpoint:
            outs = []
            for start in range(0, self.Do, 4):
                end = min(start + 4, self.Do)

                def _run_chunk(o_in, om_in, start=start, end=end):
                    chunk_outs = []
                    for i in range(start, end):
                        lstm = self.channels[i]
                        x_i = torch.stack([o_in[..., i], om_in[..., i]], dim=-1)
                        p_i, _ = lstm(x_i)
                        chunk_outs.append(p_i)
                    return torch.cat(chunk_outs, dim=-1)

                outs.append(checkpoint(_run_chunk, o, om, use_reentrant=False))
            return torch.cat(outs, dim=-1)

        outs = []
        for i, lstm in enumerate(self.channels):
            x_i = torch.stack([o[..., i], om[..., i]], dim=-1)
            p_i, _ = lstm(x_i)
            outs.append(p_i)
        return torch.cat(outs, dim=-1)


# =========================================================================
# Channel-wise LSTM Model (V12 pipeline)
# =========================================================================
class ChannelWiseLSTMModel(_FuseModelBase):
    """Channel-wise LSTM + deep supervision (Harutyunyan et al. 2019)."""

    def __init__(self, Do: int, Ds: int, cfg: CFG):
        super().__init__()
        self.cfg = cfg
        self.Do, self.Ds = int(Do), int(Ds)

        ch_hidden = int(cfg.cw_ch_hidden)
        top_layers = int(cfg.cw_top_layers)
        top_hidden = int(cfg.enc_hidden)
        dropout = float(cfg.dropout)

        self.ch_hidden = ch_hidden
        self.top_layers = top_layers
        self.top_hidden = top_hidden

        self.ch_encoder = ChannelWiseLSTMEncoder(Do=self.Do, ch_hidden=ch_hidden, cfg=cfg)

        top_in = self.Do * ch_hidden
        self.top_lstm = nn.LSTM(
            input_size=top_in,
            hidden_size=top_hidden,
            num_layers=top_layers,
            dropout=(dropout if top_layers > 1 else 0.0),
            batch_first=True,
            bidirectional=False,
        )

        self._init_fuse(top_hidden + self.Ds, cfg)

    def forward_logits(self, batch, sample_latent: bool = False):
        o, om = batch["o"], batch["o_mask"]
        # v2.2: previous-value imputation as in the Harutyunyan et al. (2019)
        # benchmark (missing -> last observed value; 0 = standardised train mean
        # before the first observation), with the observation mask as the second
        # input channel. Before v2.2 missing entries entered as 0 without carry-forward.
        if bool(getattr(self.cfg, "cw_ffill", True)):
            o = compute_last_observed(o, om)
        p_all = self.ch_encoder(o, om)
        h_all, _ = self.top_lstm(p_all)
        logits = self._assemble_logits(h_all, batch)
        return logits, o.new_tensor(0.0), o.new_tensor(0.0)

    # _assemble_logits + forward(BCE) are inherited from _FuseModelBase.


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
    if getattr(cfg, "cw_ch_hidden", None) is None:
        cfg.cw_ch_hidden = 16
    if getattr(cfg, "cw_top_layers", None) is None:
        cfg.cw_top_layers = 1
    if not hasattr(cfg, "cw_channel_checkpoint"):
        cfg.cw_channel_checkpoint = False


enforce_channel_lstm_cfg = enforce_cfg   # v1 name kept as an alias

# =========================================================================
# Optuna param space
# =========================================================================
def apply_trial_params(cfg, params: dict):
    cfg.lr = get_param(params, "lr", float, cfg.lr)
    cfg.enc_hidden = get_param(params, "enc_hidden", int, cfg.enc_hidden)
    cfg.cw_ch_hidden = get_param(params, "cw_ch_hidden", int, cfg.cw_ch_hidden)
    cfg.fuse_hidden = get_param(params, "fuse_hidden", int, cfg.fuse_hidden)


def suggest_trial_params(trial):
    from model_base import SHARED_HPO_RANGES as R
    return {
        "lr":           trial.suggest_float("lr", **R["lr"]),
        "enc_hidden":   trial.suggest_int("enc_hidden", 128, 768, step=32),  # top LSTM hidden size
        "fuse_hidden":  trial.suggest_int("fuse_hidden", **R["fuse_hidden"]),
        "cw_ch_hidden": trial.suggest_int("cw_ch_hidden", 4, 32, step=2),    # per-channel hidden size
    }
# ---- uniform arm API (consumed by model_registry.py) ----
MODEL_KEY = "cwlstm"
MODEL_CLASS = ChannelWiseLSTMModel
PRE_TRAIN_FN = None
POST_INIT_FN = None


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
        model_class=model_class or ChannelWiseLSTMModel,
        max_epochs=max_epochs,
        post_init_fn=None,
        extra_init_log_fn=lambda c: (
            f"ch_h={c.cw_ch_hidden} top_h={c.enc_hidden} top_L={c.cw_top_layers}"
        ),
    )


def run_main(cfg, *, train_fn=None, model_class=None, enforce_cfg_fn=None,
             suggest_params_fn=None, apply_params_fn=None):
    return run_main_v12(
        cfg,
        train_fn=train_fn or train_on_split,
        model_class=model_class or ChannelWiseLSTMModel,
        enforce_cfg_fn=enforce_cfg_fn,
        suggest_params_fn=suggest_params_fn,
        apply_params_fn=apply_params_fn,
        extra_summary_fn=lambda c, bundle, res: {
            "arch": {
                "cw_ch_hidden": int(c.cw_ch_hidden),
                "cw_top_layers": int(c.cw_top_layers),
                "enc_hidden": int(c.enc_hidden),
            }
        },
        results_title="Channel-wise LSTM + Deep Supervision internal single stratified holdout + external test (V12 pipeline)",
    )


def run_cpu_smoke_test():
    """CPU random-tensor smoke: shapes/finiteness with no e/edh inputs."""
    B, T, Do, Ds = 2, 5, 4, 3
    cfg = CFG()
    cfg.enc_hidden = 8
    cfg.fuse_hidden = 7
    cfg.fuse_layers = 1
    cfg.dropout = 0.0
    cfg.cw_ch_hidden = 5
    cfg.cw_top_layers = 1
    enforce_cfg(cfg)

    torch.manual_seed(11)
    model = ChannelWiseLSTMModel(Do=Do, Ds=Ds, cfg=cfg)

    batch = make_smoke_batch(B, T, Do, Ds)

    logits, _, _ = model.forward_logits(batch)
    assert logits.shape == (B, T)
    assert torch.isfinite(logits).all()
    assert int(model.top_lstm.input_size) == Do * model.ch_hidden

    bce_fn = nn.BCEWithLogitsLoss(reduction="none")
    out = model.forward(batch, bce_fn)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    print("[smoke] cwlstm CPU smoke passed")


if __name__ == "__main__":
    parser = build_common_argparser(
        description="Channel-wise LSTM + deep supervision baseline "
                    "(Harutyunyan et al. 2019, Sci Data 6:96): V12 pipeline, "
                    "1 LSTM per o-channel, per-step BCE."
    )
    parser.add_argument("--bootstrap_n", type=int, default=0,
                        help="Bootstrap iterations for test CI (0=disabled)")
    parser.add_argument("--smoke", action="store_true",
                        help="Run a CPU random-tensor smoke test and exit")
    parser.add_argument("--cw_ch_hidden", type=int, default=None)
    parser.add_argument("--cw_top_layers", type=int, default=None)
    parser.add_argument("--cw_channel_checkpoint", action="store_true", default=False)
    args = parser.parse_args()
    if args.smoke:
        run_cpu_smoke_test()
        sys.exit(0)
    cfg = cfg_from_args(args)
    cfg.bootstrap_n = int(args.bootstrap_n)
    cfg.cw_ch_hidden = args.cw_ch_hidden
    cfg.cw_top_layers = args.cw_top_layers
    cfg.cw_channel_checkpoint = bool(args.cw_channel_checkpoint)
    enforce_cfg(cfg)

    run_cli_with_logging(cfg, lambda: run_main(
        cfg,
        train_fn=train_on_split,
        model_class=ChannelWiseLSTMModel,
        enforce_cfg_fn=enforce_cfg,
        suggest_params_fn=suggest_trial_params,
        apply_params_fn=apply_trial_params,
    ))

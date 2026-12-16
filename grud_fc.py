"""
grud_fc.py - GRU-D + deterministic next-step forecast head (v2 key: `grud_fc`).

Control arm for the question "is the variational latent structure needed, or
does an auxiliary predictive signal on the encoder suffice?".

  encoder   : GRU-D (identical GRUDCell to grud / grgrud*, incl. v2 input decay)
  label head: h_t + s -> p(y_t)            (identical to grud / grgrud*)
  aux head  : h_t -> N(mu_{t+1}, sigma^2_{t+1}) for the observation o_{t+1}
              (deterministic: no latent z, no posterior, no prior, no KL)

Why h_t -> o_{t+1} (and never o_t): h_t has already read o_t, so predicting o_t
would be a copy task. GR-GRU-D (grgrud_markov.py) regularises h_t through a
stochastic latent path whose state z_t is carried forward by the transition
p(z_t | z_{t-1}) and must explain the observations; the closest deterministic
analogue is h_t predicting the next observation directly.

Loss (fixed, same constants as the GR-GRU-D family; nothing is searched):
  L = alpha_o * FC_NLL + alpha_y * BCE,   alpha_y = 2.05,
  alpha_o = 1 / sum_c p_c  (injected by grgrud_core._inject_recon_meta),
  FC_NLL  = sum over (t, c) with o_{t+1,c} observed and t, t+1 both valid of the
            Gaussian NLL, divided by the number of valid source timepoints t
            (same normalisation as the GR-GRU-D reconstruction term).
The forecast targets are the same channel set the generative arms reconstruct.
HPO searches lr, enc_hidden, fuse_hidden (shared ranges) and dec_hidden (the
forecast-head width; same range as the GR-GRU-D decoder). Early stopping and
model selection use validation BCE, as for every arm.
"""
from __future__ import annotations

import math
import sys

import torch
import torch.nn as nn

from grgrud_core import _extra_summary_grgrud, _inject_recon_meta, assert_input_decay_gradient
from model_base import (
    CFG,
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
    train_on_split_v12_composite,
)

MODEL_KEY = "grud_fc"


class ForecastHead(nn.Module):
    """Gaussian p(o_{t+1} | h_t); same depth as grgrud_core.ObservationEmission."""

    def __init__(self, H: int, Dr: int, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(H, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 2 * Dr),
        )

    def forward(self, h):
        mu, logv = torch.chunk(self.net(h), 2, dim=-1)
        return mu, torch.clamp(logv, -8.0, 8.0)


class GRUDForecastModel(_FuseModelBase):
    def __init__(self, Do: int, Ds: int, cfg: CFG):
        super().__init__()
        self.cfg = cfg
        self.Do, self.Ds = Do, Ds
        H = int(cfg.enc_hidden)
        self.grud_cell = GRUDCell(input_dim=Do, hidden_size=H)
        self._init_fuse(H + Ds, cfg)
        recon_indices = list(getattr(cfg, "recon_indices", ()) or range(Do))
        self.register_buffer("fc_indices", torch.tensor(recon_indices, dtype=torch.long))
        self.forecast_head = ForecastHead(H, len(recon_indices), int(cfg.dec_hidden),
                                          float(cfg.dropout))

    def _encode(self, o, om):
        delta = compute_delta_from_mask(om)
        x_last = compute_last_observed(o, om)
        return self.grud_cell.forward_sequence(o, om, delta, x_last)

    def forward_logits(self, batch, sample_latent=False):
        o, om = batch["o"], batch["o_mask"]
        h_all = self._encode(o, om)
        return self._assemble_logits(h_all, batch), o.new_tensor(0.0), o.new_tensor(0.0)

    def forecast_nll(self, h_all, o, om, tmask):
        """Gaussian NLL of o_{t+1} given h_t over observed, valid (t, t+1) pairs."""
        if h_all.size(1) < 2:
            return o.new_tensor(0.0)
        mu, logv = self.forecast_head(h_all[:, :-1])              # predicts o_{1:T}
        tgt = o[:, 1:].index_select(-1, self.fc_indices)
        m = om[:, 1:].index_select(-1, self.fc_indices)
        pair_valid = (tmask[:, :-1] * tmask[:, 1:]).unsqueeze(-1)
        nll = 0.5 * (math.log(2.0 * math.pi) + logv
                     + (tgt - mu) ** 2 / (torch.exp(logv) + 1e-8))
        nll = nll * m * pair_valid
        return nll.sum() / (tmask[:, :-1] * tmask[:, 1:]).sum().clamp_min(1.0)

    def forward(self, batch, sample_latent=False):
        o, om, s = batch["o"], batch["o_mask"], batch["s"]
        tmask = (batch["seq_mask"] * batch["time_mask"]).float()
        h_all = self._encode(o, om)
        logits = self._assemble_logits(h_all, batch)
        y_valid = (tmask * batch["y_mask"]).float()
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, batch["y"], reduction="none")
        label_nll = (bce * y_valid).sum() / y_valid.sum().clamp_min(1.0)
        fc = self.forecast_nll(h_all, o, om, tmask)
        alpha_o = float(getattr(self.cfg, "alpha_o", 1.0))
        alpha_y = float(getattr(self.cfg, "alpha_y", 1.0))
        total = alpha_o * fc + alpha_y * label_nll
        zero = o.new_tensor(0.0)
        return {
            "loss": total,
            "obs_nll": fc.detach(),          # logged as 'obs' by the composite trainer
            "label_nll": label_nll.detach(),
            "kl": zero,
            "alpha_o": alpha_o, "alpha_y": alpha_y, "beta": 0.0,
            "logits": logits, "y_valid": y_valid,
        }


def _post_init(model, store_tr, stays_train, device, cfg):
    means = compute_train_means_v12(store_tr, stays_train)
    model.grud_cell.set_empirical_mean(torch.from_numpy(means["o"]).to(device))


def enforce_cfg(cfg):
    """Same fixed constants as the GR-GRU-D family, minus anything latent."""
    _enforce_fixed(cfg, "scale_o", True)
    _enforce_fixed(cfg, "scale_s_num", True)
    _enforce_fixed(cfg, "amp", True)
    _enforce_fixed(cfg, "grad_clip", 1.0)
    _enforce_fixed(cfg, "lambda_death", 1.0)
    _enforce_fixed(cfg, "alpha_y", 2.05)
    _enforce_fixed(cfg, "beta_kl", 0.0, default=1.0)   # no KL term exists
    _enforce_fixed(cfg, "kl_warmup_epochs", 0)
    cfg.recon_bases = ()
    apply_shared_fixed(cfg)


def apply_trial_params(cfg, params: dict):
    cfg.lr = get_param(params, "lr", float, cfg.lr)
    cfg.enc_hidden = get_param(params, "enc_hidden", int, cfg.enc_hidden)
    cfg.fuse_hidden = get_param(params, "fuse_hidden", int, cfg.fuse_hidden)
    cfg.dec_hidden = get_param(params, "dec_hidden", int, cfg.dec_hidden)


def suggest_trial_params(trial):
    params = suggest_shared_params(trial)
    params["dec_hidden"] = trial.suggest_int("dec_hidden", 8, 64, step=8)  # = grgrud range (v2.2)
    return params


def _extra_summary(cfg_loaded, bundle, res) -> dict:
    out = _extra_summary_grgrud(cfg_loaded, bundle, res)
    Do, Ds = len(bundle["o_cols"]), len(bundle["static_cols"])
    m = GRUDForecastModel(Do=Do, Ds=Ds, cfg=cfg_loaded)
    out["arch"] = {
        "variant": "GRU-D + deterministic next-step forecast head",
        "enc_hidden": int(cfg_loaded.enc_hidden),
        "fuse_hidden": int(cfg_loaded.fuse_hidden),
        "dec_hidden": int(cfg_loaded.dec_hidden),
        "n_params": int(sum(p.numel() for p in m.parameters())),
    }
    return out


def train_on_split(cfg, store_tr, stays_train, store_va, stays_val,
                   Do, Ds, out_dir, tag, device, max_epochs=None, model_class=None):
    return train_on_split_v12_composite(
        cfg, store_tr, stays_train, store_va, stays_val,
        Do, Ds, out_dir, tag, device,
        model_class=model_class or GRUDForecastModel,
        max_epochs=max_epochs, post_init_fn=_post_init,
    )


def run_main(cfg, *, train_fn=None, model_class=None, enforce_cfg_fn=None,
             suggest_params_fn=None, apply_params_fn=None):
    return run_main_v12(
        cfg,
        train_fn=train_fn or train_on_split,
        model_class=model_class or GRUDForecastModel,
        enforce_cfg_fn=enforce_cfg_fn,
        suggest_params_fn=suggest_params_fn,
        apply_params_fn=apply_params_fn,
        pre_train_fn=_inject_recon_meta,
        extra_summary_fn=_extra_summary,
        results_title="GRU-D + deterministic forecast head — internal + external test",
    )


# ---- uniform arm API (consumed by model_registry.py) ----
MODEL_CLASS = GRUDForecastModel
PRE_TRAIN_FN = _inject_recon_meta
POST_INIT_FN = _post_init


def run_cpu_smoke_test():
    B, T, Do, Ds = 2, 6, 4, 3
    cfg = CFG()
    cfg.enc_hidden, cfg.fuse_hidden, cfg.dec_hidden = 8, 7, 9
    cfg.fuse_layers, cfg.dropout = 2, 0.0
    cfg.recon_indices = tuple(range(Do))
    enforce_cfg(cfg)
    cfg.alpha_o = 0.5
    torch.manual_seed(11)
    model = GRUDForecastModel(Do=Do, Ds=Ds, cfg=cfg)
    model.grud_cell.set_empirical_mean(torch.zeros(Do))
    batch = make_smoke_batch(B, T, Do, Ds)

    logits, _, _ = model.forward_logits(batch)
    assert logits.shape == (B, T) and torch.isfinite(logits).all()
    out = model.forward(batch)
    assert torch.isfinite(out["loss"]) and float(out["obs_nll"]) > 0
    assert torch.allclose(out["loss"],
                          cfg.alpha_o * out["obs_nll"] + 2.05 * out["label_nll"], atol=1e-5)
    out["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert_input_decay_gradient(model, MODEL_KEY)

    # Alignment: the head sees h_t for t < T-1 only, so its inputs (and
    # predictions) cannot change when the LAST observation o[:, -1] changes —
    # o_{T-1} is a forecast target, never an input to its own forecast.
    captured = []
    hook = model.forecast_head.register_forward_hook(
        lambda mod, inp, outp: captured.append((inp[0].detach(), outp[0].detach())))
    b2 = dict(batch); b2["o"] = batch["o"].clone(); b2["o"][:, -1] += 1.0
    try:
        with torch.no_grad():
            model.forward(batch); model.forward(b2)
    finally:
        hook.remove()
    (h_a, mu_a), (h_b, mu_b) = captured
    assert h_a.shape[1] == T - 1
    assert torch.allclose(h_a, h_b, atol=1e-6) and torch.allclose(mu_a, mu_b, atol=1e-6), \
        "forecast head input changed with o[:, -1] — it peeks at its own target"
    with torch.no_grad():
        assert not torch.allclose(model.forward(batch)["obs_nll"], model.forward(b2)["obs_nll"]), \
            "o[:, -1] is not a forecast target (vacuous)"
    print(f"[smoke] {MODEL_KEY} CPU smoke passed")


if __name__ == "__main__":
    parser = build_common_argparser(
        description="GRU-D + deterministic next-step forecast head (no latent "
                    "variables): control arm for the GR-GRU-D family."
    )
    parser.add_argument("--bootstrap_n", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        run_cpu_smoke_test()
        sys.exit(0)
    cfg = cfg_from_args(args)
    cfg.bootstrap_n = int(args.bootstrap_n)
    enforce_cfg(cfg)
    run_cli_with_logging(cfg, lambda: run_main(
        cfg, train_fn=train_on_split, model_class=GRUDForecastModel,
        enforce_cfg_fn=enforce_cfg, suggest_params_fn=suggest_trial_params,
        apply_params_fn=apply_trial_params,
    ))

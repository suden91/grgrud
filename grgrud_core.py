"""
grgrud_core.py - shared building blocks of the GR-GRU-D family (v2).

Arm files built on this module:
  key            file              model class          transition prior
  grgrud_markov  grgrud_markov.py  GRGRUDMarkovModel    p(z_t | z_{t-1})           (PROPOSED = paper's GR-GRU-D)
  grgrud_static  grgrud_static.py  GRGRUDStaticModel    p(z_t) = p(z_1)            (optional, not run)

This module holds no CLI. It provides: the emission / transition / combiner
modules, GRGRUDCore (Markov transition prior; `trans_cond_dim` is a generic
hook for a prior with an extra input, 0 for every reported arm), GRGRUDModelBase
(joint composite objective), the fixed loss protocol (enforce_cfg), the shared
HPO search space, recon-meta injection and the runner factories used by the
arm files.

GRU-D encoder note (v2): the encoder's input-decay parameters are now
initialised strictly positive (model_base.GRUDCell); in v1 they were exactly 0
and never trained. The guard in model_base's trainers stops a run if they do
not move in epoch 1.
"""
from __future__ import annotations

import math
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_base import (
    CFG,
    find_grud_cell,
    GRUDCell,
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


# =========================================================================
# Emission: p(o_t | z_t)
# =========================================================================
class ObservationEmission(nn.Module):
    """Gaussian p(o_t | z_t, cond_t) emission.

    The default cond_dim=0 is the z-only emission p(o_t | z_t) of GR-GRU-D;
    cond_dim>0 would condition the emission on an external vector (unused)."""

    def __init__(self, z_dim: int, Do: int, hidden_dim: int, dropout: float = 0.0,
                 cond_dim: int = 0):
        super().__init__()
        self.Do = Do
        self.cond_dim = int(cond_dim)
        self.net = nn.Sequential(
            nn.Linear(z_dim + self.cond_dim, hidden_dim),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2 * Do),
        )

    def forward(self, z: torch.Tensor, cond: torch.Tensor | None = None):
        if cond is not None:
            z = torch.cat([z, cond], dim=-1)
        out = self.net(z)
        mu, logv = torch.chunk(out, 2, dim=-1)
        return mu, torch.clamp(logv, -8.0, 8.0)


# =========================================================================
# Emission: p(y_t | feature_t, s) - label emission (Bernoulli)
# =========================================================================
class LabelEmission(nn.Module):
    """p(y_t | feature_t, s) = Bernoulli(sigmoid(f(feature_t, s)))."""

    def __init__(self, feat_dim: int, Ds: int, hidden_dim: int,
                 n_layers: int = 2, dropout: float = 0.0):
        super().__init__()
        in_dim = feat_dim + Ds
        layers: list = []
        if n_layers <= 1:
            layers.append(nn.Linear(in_dim, 1))
        else:
            layers += [nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
            for _ in range(n_layers - 2):
                layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
            layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def logits(self, feat: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        B, T, _ = feat.shape
        s_rep = s.unsqueeze(1).expand(B, T, s.size(-1))
        return self.net(torch.cat([feat, s_rep], dim=-1)).squeeze(-1)

    def nll(self, feat: torch.Tensor, s: torch.Tensor,
            y: torch.Tensor, y_valid: torch.Tensor) -> torch.Tensor:
        logit = self.logits(feat, s)
        bce_fn = nn.BCEWithLogitsLoss(reduction="none")
        bce = bce_fn(logit, y) * y_valid
        return bce.sum() / y_valid.sum().clamp_min(1.0), logit


# =========================================================================
# Gated Transition
# =========================================================================
class GatedTransition(nn.Module):
    def __init__(self, z_dim: int, cond_dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        in_dim = z_dim + cond_dim
        self._z_dim = z_dim
        self.gate_mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, z_dim),
        )
        self.proposed_mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, z_dim),
        )
        self.lin_z = nn.Linear(z_dim, z_dim)
        nn.init.eye_(self.lin_z.weight)
        nn.init.zeros_(self.lin_z.bias)
        self.logvar_head = nn.Linear(z_dim, z_dim)

    def forward(self, trans_in: torch.Tensor) -> torch.Tensor:
        z_prev = trans_in[..., : self._z_dim]
        g = torch.sigmoid(self.gate_mlp(trans_in))
        h = self.proposed_mlp(trans_in)
        mu = (1.0 - g) * self.lin_z(z_prev) + g * h
        logv = self.logvar_head(F.relu(h))
        return torch.cat([mu, logv], dim=-1)


# =========================================================================
# ST-L Combiner
# =========================================================================
class STLCombiner(nn.Module):
    def __init__(self, z_dim: int, enc_hidden: int,
                 hidden_dim: int = 64, n_layers: int = 2, dropout: float = 0.0):
        super().__init__()
        self.z_transform = nn.Linear(z_dim, enc_hidden)
        self.comb_in = enc_hidden * 2
        layers: list = [nn.Linear(self.comb_in, hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
        for _ in range(max(0, n_layers - 1)):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
        layers.append(nn.Linear(hidden_dim, 2 * z_dim))
        self.post_net = nn.Sequential(*layers)

    def forward(self, z_prev, h_fwd):
        z_ctx = torch.tanh(self.z_transform(z_prev))
        return self.post_net(torch.cat([z_ctx, h_fwd], dim=-1))

    def precompute_h(self, h_seq):
        E = self.z_transform.out_features
        lin0 = self.post_net[0]
        h_proj = F.linear(h_seq, lin0.weight[:, E:], lin0.bias)
        cdt = h_proj.dtype
        # z측 weight: 슬라이스 + 전치 + 캐스팅을 T번이 아니라 1번만.
        Wz_t = lin0.weight[:, :E].to(cdt).t()
        return h_proj.transpose(0, 1).contiguous(), Wz_t

    def forward_step(self, z_prev, h_proj_t, Wz_t):
        z_ctx = torch.tanh(self.z_transform(z_prev)).to(Wz_t.dtype)
        a = torch.addmm(h_proj_t, z_ctx, Wz_t)
        for layer in self.post_net[1:]:
            a = layer(a)
        return a


# =========================================================================
# GR-GRU-D Core
# =========================================================================
class GRGRUDCore(nn.Module):
    def __init__(self, Do: int, Ds: int, cfg: CFG, trans_cond_dim: int = 0,
                 encoder=None, static_prior: bool = False):
        super().__init__()
        self.Do, self.Ds = Do, Ds
        self.z = int(cfg.z_dim)
        self.cfg = cfg
        enc_h = int(cfg.enc_hidden)
        self.enc_hidden = enc_h

        enc_in = Do
        if encoder is None:
            # Default GR-GRU-D path: GRU-D encoder cell.
            self.encoder = None
            self.grud_cell = GRUDCell(input_dim=enc_in, hidden_size=enc_h)
        else:
            # Injected encoder (alternative encoder class supplied by a subclass).
            # Interface: encoder(o, o_mask) -> h_all (B, T, enc_hidden).
            # The GRUDCell path (and its empirical-mean post-init) is skipped.
            self.encoder = encoder

        self.combiner = STLCombiner(
            z_dim=self.z, enc_hidden=enc_h,
            hidden_dim=int(cfg.trans_hidden),
            n_layers=int(cfg.combiner_layers),
            dropout=float(cfg.dropout),
        )

        self.prior_init = nn.Sequential(
            nn.Linear(1, int(cfg.trans_hidden)),
            nn.ReLU(), nn.Dropout(cfg.dropout),
            nn.Linear(int(cfg.trans_hidden), 2 * self.z),
        )
        # Transition prior p(z_t | z_{t-1}) (paper Eq. (3)). trans_cond_dim=0
        # for every reported arm; the argument is a generic hook for a
        # prior with an extra input; it is unused by every reported arm.
        self.trans_cond_dim = int(trans_cond_dim)
        # static_prior=True (grgrud_static): p(z_t) = p(z_1) for all t, so no
        # transition network is instantiated at all (parameter count stays
        # honest for the no-latent-dynamics arm).
        self.static_prior = bool(static_prior)
        if self.static_prior:
            self.trans_net = None
        else:
            self.trans_net = GatedTransition(
                z_dim=self.z, cond_dim=self.trans_cond_dim,
                hidden_dim=int(cfg.trans_hidden),
                dropout=float(cfg.dropout),
            )

        recon_indices = list(getattr(cfg, "recon_indices", ()) or range(Do))
        Dr = len(recon_indices)
        self.register_buffer(
            "recon_indices",
            torch.tensor(recon_indices, dtype=torch.long),
        )
        self.Dr = Dr

        self.obs_emission = ObservationEmission(
            z_dim=self.z, Do=Dr,
            hidden_dim=int(cfg.dec_hidden),
            dropout=float(cfg.dropout),
        )

        self.label_emission = LabelEmission(
            feat_dim=enc_h, Ds=Ds,
            hidden_dim=int(cfg.fuse_hidden),
            n_layers=max(1, int(cfg.fuse_layers)),
            dropout=float(cfg.dropout),
        )

    @staticmethod
    def reparam(mu, logv, sample: bool):
        if not sample:
            return mu
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logv)

    def _prior0(self, ref: torch.Tensor, s: torch.Tensor):
        p0 = self.prior_init(ref.new_ones((ref.size(0), 1)))
        mu, logv = torch.chunk(p0, 2, dim=-1)
        return mu, torch.clamp(logv, -8.0, 8.0)

    def _encode(self, o, om, s):
        """delta/last -> GRU-D time loop -> h_seq (B, T, enc_hidden).

        The GRU-D cell consumes no RNG in forward, so splitting the
        combiner/reparam loop off afterwards preserves the RNG order."""
        if self.encoder is not None:
            # Injected encoder path (2x2 variants): (o, o_mask) -> h_all.
            return self.encoder(o, om)
        x_all, m_all = o, om
        delta_all = compute_delta_from_mask(m_all)
        last_all = compute_last_observed(x_all, m_all)
        # Sequence-level fast path (see GRUDCell.forward_sequence): identical
        # math to the per-step cell loop and consumes no RNG.
        return self.grud_cell.forward_sequence(x_all, m_all, delta_all, last_all)

    def _trans_cond(self, h_seq):
        """Conditioning sequence for the transition prior, aligned so that
        position t conditions the prior at step t (only positions t>=1 are
        consumed by forward_pass). GR-GRU-D's prior is unconditional -> None;
        a subclass with trans_cond_dim > 0 would override this (none is reported)."""
        return None

    def _emission_cond(self, h_seq):
        """Conditioning for the observation emission p(o_t | z_t, cond_t).
        Base GR-GRU-D emits from z only -> None; a subclass may override this
        to return h_seq (emission p(x_t | z_t, h_t)); no reported arm does."""
        return None

    def _recon_nll(self, code_seq, o, om, tmask, cond=None):
        """Observation reconstruction Gaussian NLL."""
        o_r = o.index_select(-1, self.recon_indices)
        om_r = om.index_select(-1, self.recon_indices)
        mu_o, logv_o = self.obs_emission.forward(code_seq, cond)
        nll = 0.5 * (
            math.log(2.0 * math.pi)
            + logv_o
            + (o_r - mu_o) ** 2 / (torch.exp(logv_o) + 1e-8)
        )
        nll = nll * om_r * tmask.unsqueeze(-1)
        return nll.sum() / tmask.sum().clamp_min(1.0)

    def forward_pass(
        self, o, om, s, seq_mask, time_mask, sample_latent,
        compute_recon=True, compute_kl=True, trans_cond=None,
    ):
        B, T, Do = o.shape
        tmask = (seq_mask * time_mask).float()
        h_seq = self._encode(o, om, s)

        # forward_logits path (compute_recon=False, compute_kl=False) only needs
        # h_seq — label logits depend on h_seq alone — so the combiner/reparam/z
        # machinery is skipped entirely. The combiner/reparam recurrence is
        # inherently sequential (z_{t-1} feeds the combiner at step t); the
        # transition prior and KL only need the collected q-statistics and are
        # vectorised over the time axis afterwards.
        compute_latent = compute_recon or compute_kl
        if compute_latent:
            # h-side first-layer projection batched over time (no z dependence,
            # no RNG); the loop keeps only the z-dependent recurrence.
            h_proj, Wz_t = self.combiner.precompute_h(h_seq)
            z_prev = o.new_zeros((B, self.z))
            z_list, mq_list, lv_list = [], [], []
            for t in range(T):
                q_out = self.combiner.forward_step(z_prev, h_proj[t], Wz_t)
                mu_q, logv_q = torch.chunk(q_out, 2, dim=-1)
                logv_q = torch.clamp(logv_q, -8.0, 8.0)
                z_t = self.reparam(mu_q, logv_q, sample=sample_latent)
                z_list.append(z_t)
                mq_list.append(mu_q)
                lv_list.append(logv_q)
                if not self.static_prior:
                    z_prev = z_t
            z_seq = torch.stack(z_list, dim=1)
        else:
            z_seq = o.new_zeros((B, T, self.z))

        if compute_kl:
            mu_q = torch.stack(mq_list, dim=1)
            logv_q = torch.stack(lv_list, dim=1)
            mu_p0, logv_p0 = self._prior0(ref=o, s=s)
            if self.static_prior:
                # Static prior: broadcast the learned p(z_1) to every timestep;
                # the trans_net/_trans_cond path never runs (trans_net is None).
                mu_p = mu_p0.unsqueeze(1).expand(B, T, self.z)
                logv_p = logv_p0.unsqueeze(1).expand(B, T, self.z)
            elif T > 1:
                if trans_cond is None:
                    trans_cond = self._trans_cond(h_seq)
                trans_in = z_seq[:, :-1]
                if trans_cond is not None:
                    # trans_cond position t conditions the prior at step t, so
                    # steps 1..T-1 consume trans_cond[:, 1:] (position 0 unused:
                    # step 0 uses the learned p(z_1)).
                    trans_in = torch.cat([trans_in, trans_cond[:, 1:]], dim=-1)
                p_out = self.trans_net(trans_in)                 # all T-1 steps in one batched call
                mu_pt, logv_pt = torch.chunk(p_out, 2, dim=-1)
                logv_pt = torch.clamp(logv_pt, -8.0, 8.0)
                mu_p = torch.cat([mu_p0.unsqueeze(1), mu_pt], dim=1)
                logv_p = torch.cat([logv_p0.unsqueeze(1), logv_pt], dim=1)
            else:
                mu_p = mu_p0.unsqueeze(1)
                logv_p = logv_p0.unsqueeze(1)
            v_q, v_p = torch.exp(logv_q), torch.exp(logv_p)
            kl_t = 0.5 * (
                logv_p - logv_q
                + (v_q + (mu_q - mu_p) ** 2) / (v_p + 1e-8)
                - 1.0
            ).sum(-1)
            kl = (kl_t * tmask).sum() / tmask.sum().clamp_min(1.0)
        else:
            kl = o.new_tensor(0.0)

        if compute_recon:
            recon = self._recon_nll(z_seq, o, om, tmask,
                                    cond=self._emission_cond(h_seq))
        else:
            recon = o.new_tensor(0.0)

        return dict(recon=recon, kl=kl, z_seq=z_seq, h_seq=h_seq)


# =========================================================================
# Joint Model with Composite Power Objective
# =========================================================================
class GRGRUDModelBase(nn.Module):
    """Joint model: GRGRUDCore + composite objective. Arms set `core_cls`."""

    def __init__(self, Do: int, Ds: int, cfg: CFG, core_cls=GRGRUDCore):
        super().__init__()
        self.cfg = cfg
        self.Do, self.Ds = Do, Ds
        self.core = core_cls(Do=Do, Ds=Ds, cfg=cfg)

    def forward(self, batch, sample_latent=False):
        o, om, s = batch["o"], batch["o_mask"], batch["s"]
        seq_mask, time_mask = batch["seq_mask"], batch["time_mask"]

        alpha_o = float(getattr(self.cfg, "alpha_o", 1.0))
        alpha_y = float(getattr(self.cfg, "alpha_y", 1.0))
        beta = float(getattr(self.cfg, "beta_kl_current", 1.0))

        out_core = self.core.forward_pass(
            o=o, om=om, s=s,
            seq_mask=seq_mask, time_mask=time_mask,
            sample_latent=sample_latent,
            compute_recon=True, compute_kl=True,
        )

        y_valid = (seq_mask * time_mask * batch["y_mask"]).float()
        label_nll, logits = self.core.label_emission.nll(
            out_core["h_seq"], s, batch["y"], y_valid,
        )

        total = (
            alpha_o * out_core["recon"]
            + alpha_y * label_nll
            + beta * out_core["kl"]
        )

        return {
            "loss": total,
            "obs_nll": out_core["recon"].detach(),
            "label_nll": label_nll.detach(),
            "kl": out_core["kl"].detach(),
            "alpha_o": alpha_o,
            "alpha_y": alpha_y,
            "beta": beta,
            "logits": logits,
            "y_valid": y_valid,
        }

    def forward_logits(self, batch, sample_latent=False):
        o, om, s = batch["o"], batch["o_mask"], batch["s"]
        seq_mask, time_mask = batch["seq_mask"], batch["time_mask"]
        out = self.core.forward_pass(
            o=o, om=om, s=s,
            seq_mask=seq_mask, time_mask=time_mask,
            sample_latent=sample_latent,
            compute_recon=False, compute_kl=False,
        )
        logits = self.core.label_emission.logits(out["h_seq"], s)
        return logits, o.new_tensor(0.0), o.new_tensor(0.0)


def _post_init_grgrud(model, store_tr, stays_train, device, cfg):
    means = compute_train_means_v12(store_tr, stays_train)
    o_mean = means["o"]
    model.core.grud_cell.set_empirical_mean(torch.from_numpy(o_mean).to(device))


def _inject_recon_meta(cfg: CFG, bundle: dict):
    obs_rate = tuple(float(x) for x in bundle.get("recon_obs_rate", []))
    cfg.recon_obs_rate = obs_rate
    cfg.recon_indices = tuple(int(i) for i in bundle.get("recon_indices", ()))
    cfg.recon_cols = tuple(bundle.get("recon_cols", ()))
    # Paper loss protocol (Eq. 13): the recon NLL is summed over observed channels
    # per valid timepoint, so alpha_o = 1 / sum_c p_c rescales it to a per-observed-
    # value average (p_c = train channel observation rate); invariant to both the
    # channel count and missingness. This runs after enforce (enforce -> pre_train
    # in run_main_v12's fold/final/loaded paths), so this is the final alpha_o.
    denom = float(sum(obs_rate))
    if denom <= 0.0:
        # Fall back to the channel count when the bundle carries no observation rates.
        denom = float(max(1, len(cfg.recon_indices)))
        print("[alpha_o][WARN] recon_obs_rate is empty; falling back to 1/Dr")
    cfg.alpha_o = 1.0 / denom
    _log_alpha_o_once(cfg.alpha_o, len(cfg.recon_indices), denom)
    return cfg


def _log_alpha_o_once(alpha_o: float, dr: int, sum_rate: float):
    if not getattr(_log_alpha_o_once, "_done", False):
        _log_alpha_o_once._done = True
        print(f"[alpha_o] obs norm: Dr={dr}, sum(obs_rate)={sum_rate:.4g} "
              f"-> alpha_o={alpha_o:.6g}")


def _extra_summary_grgrud(cfg_loaded, bundle, res) -> dict:
    return {
        "val_loss": float(res.get("best_val_loss", res["best_val_total"])),
        "val_bce": float(res.get("best_val_bce", float("nan"))),
        # Timepoint-averaged validation KL at the best checkpoint — reported for
        # every composite arm so KL(-collapse) can be compared across variants.
        "val_kl": float(res.get("best_val_kl", float("nan"))),
        "recon_cols": list(bundle.get("recon_cols", [])),
        "recon_obs_rate": bundle["recon_obs_rate"],
        "alpha_o": float(getattr(cfg_loaded, "alpha_o", 1.0)),
    }


# =========================================================================
# Config enforcement and Optuna param space
# =========================================================================
def apply_trial_params(cfg, params: dict):
    cfg.lr           = get_param(params, "lr",           float, cfg.lr)
    cfg.z_dim        = get_param(params, "z_dim",        int,   cfg.z_dim)
    cfg.enc_hidden   = get_param(params, "enc_hidden",   int,   cfg.enc_hidden)
    cfg.trans_hidden = get_param(params, "trans_hidden", int,   cfg.trans_hidden)
    cfg.fuse_hidden  = get_param(params, "fuse_hidden",  int,   cfg.fuse_hidden)
    cfg.dec_hidden   = get_param(params, "dec_hidden",   int,   cfg.dec_hidden)


def suggest_trial_params(trial):
    params = suggest_shared_params(trial)
    params["z_dim"]        = trial.suggest_int("z_dim", 2, 16, step=2)
    params["trans_hidden"] = trial.suggest_int("trans_hidden", 512, 896, step=32)  # coarse grid for an 80-trial TPE budget
    params["dec_hidden"]   = trial.suggest_int("dec_hidden", 8, 64, step=8)   # v2.2: widened (was at 16)
    return params

def enforce_cfg(cfg):
    """GR-GRU-D: GRU-D observation encoder with an unconditional transition prior.

    Fixed loss protocol: weight_decay=SHARED_HPO_FIXED (apply_shared_fixed),
    no KL warmup (cfg.kl_warmup_epochs=0, CLI value ignored), beta_kl=1.0,
    alpha_y=2.05. alpha_o is not pinned here; _inject_recon_meta sets it to
    1/sum_c p_c (obs normalisation) after enforce runs.
    """
    _enforce_fixed(cfg, "scale_o", True)
    _enforce_fixed(cfg, "scale_s_num", True)
    _enforce_fixed(cfg, "amp", True)
    _enforce_fixed(cfg, "grad_clip", 1.0)
    _enforce_fixed(cfg, "combiner_layers", 2)
    _enforce_fixed(cfg, "lambda_death", 1.0)
    _enforce_fixed(cfg, "beta_kl", 1.0)
    _enforce_fixed(cfg, "alpha_y", 2.05)
    _enforce_fixed(cfg, "kl_warmup_epochs", 0)
    cfg.recon_bases = ()
    apply_shared_fixed(cfg)


# =========================================================================
# Runner factories (used by grgrud_markov.py / grgrud_static.py)
# =========================================================================
def make_train_on_split(default_model_class):
    def train_on_split(
        cfg, store_tr, stays_train, store_va, stays_val,
        Do, Ds, out_dir, tag, device,
        max_epochs=None, model_class=None,
    ):
        return train_on_split_v12_composite(
            cfg, store_tr, stays_train, store_va, stays_val,
            Do, Ds, out_dir, tag, device,
            model_class=model_class or default_model_class,
            max_epochs=max_epochs,
            post_init_fn=_post_init_grgrud,
        )
    return train_on_split


def make_extra_summary(model_class, variant: str):
    def _extra(cfg_loaded, bundle, res) -> dict:
        out = _extra_summary_grgrud(cfg_loaded, bundle, res)
        Do, Ds = len(bundle["o_cols"]), len(bundle["static_cols"])
        m = model_class(Do=Do, Ds=Ds, cfg=cfg_loaded)
        n_params = int(sum(p.numel() for p in m.parameters()))
        trans_cond = int(getattr(m.core, "trans_cond_dim", 0))
        del m
        out["arch"] = {
            "variant": variant,
            "trans_cond_dim": trans_cond,
            "z_dim": int(cfg_loaded.z_dim),
            "enc_hidden": int(cfg_loaded.enc_hidden),
            "trans_hidden": int(cfg_loaded.trans_hidden),
            "dec_hidden": int(cfg_loaded.dec_hidden),
            "fuse_hidden": int(cfg_loaded.fuse_hidden),
            "fuse_layers": int(cfg_loaded.fuse_layers),
            "n_params": n_params,
        }
        return out
    return _extra


def make_run_main(default_model_class, train_fn_default, extra_summary_fn, results_title):
    def run_main(
        cfg, *, train_fn=None, model_class=None, enforce_cfg_fn=None,
        suggest_params_fn=None, apply_params_fn=None,
    ):
        return run_main_v12(
            cfg,
            train_fn=train_fn or train_fn_default,
            model_class=model_class or default_model_class,
            enforce_cfg_fn=enforce_cfg_fn,
            suggest_params_fn=suggest_params_fn,
            apply_params_fn=apply_params_fn,
            pre_train_fn=_inject_recon_meta,
            extra_summary_fn=extra_summary_fn,
            results_title=results_title,
        )
    return run_main


# =========================================================================
# Smoke-test helpers shared by the three arms
# =========================================================================
def smoke_cfg(Do: int):
    cfg = CFG()
    cfg.z_dim = 6
    cfg.enc_hidden = 8
    cfg.trans_hidden = 10
    cfg.fuse_hidden = 7
    cfg.dec_hidden = 9
    cfg.fuse_layers = 2
    cfg.dropout = 0.0
    cfg.recon_indices = tuple(range(Do))
    enforce_cfg(cfg)
    return cfg


def smoke_common(model, batch, name: str):
    """Checks shared by every GR-GRU-D arm: fast-path == full-path logits,
    shapes, finiteness, logit causality, finite gradients, and (v2) non-zero
    gradient on the GRU-D input-decay parameters."""
    B, T = batch["o"].shape[:2]
    logits, _, _ = model.forward_logits(batch)
    full = model.core.forward_pass(
        o=batch["o"], om=batch["o_mask"], s=batch["s"],
        seq_mask=batch["seq_mask"], time_mask=batch["time_mask"],
        sample_latent=False, compute_recon=True, compute_kl=True,
    )
    logits_full = model.core.label_emission.logits(full["h_seq"], batch["s"])
    assert torch.allclose(logits, logits_full, atol=1e-6), \
        f"[{name}] forward_logits fast path diverged from full-path h_seq logits"
    assert logits.shape == (B, T) and torch.isfinite(logits).all()

    batch2 = dict(batch)
    batch2["o"] = batch["o"].clone()
    batch2["o"][:, -1] = batch2["o"][:, -1] + 1.0
    with torch.no_grad():
        logits2, _, _ = model.forward_logits(batch2)
    assert torch.allclose(logits[:, :-1], logits2[:, :-1], atol=1e-6), \
        f"[{name}] changing o[:, -1] leaked into earlier logits (causality violated)"
    assert not torch.allclose(logits[:, -1], logits2[:, -1]), \
        f"[{name}] perturbing o[:, -1] did not reach the last logit (vacuous test)"

    model.zero_grad(set_to_none=True)
    out = model.forward(batch)
    assert torch.isfinite(out["loss"]) and torch.isfinite(out["kl"])
    out["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert_input_decay_gradient(model, name)
    return logits


def assert_input_decay_gradient(model, name: str):
    """v2 regression test for the v1 bug: after a backward pass on a batch with
    missing values, W_gamma_x must have a non-zero gradient."""
    cell = find_grud_cell(model)
    assert cell is not None, f"[{name}] no GRUDCell found"
    g = cell.W_gamma_x.grad
    assert g is not None and float(g.abs().sum()) > 0.0, \
        f"[{name}] W_gamma_x received zero gradient — GRU-D input decay is frozen (v1 bug)"

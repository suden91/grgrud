"""
grgrud_static.py - GR-GRU-D variant with a STATIC learned prior and NO latent
dynamics (v2 key: `grgrud_static`; v1 key: `static`). OPTIONAL in v2 — not in
the default ARMS of run_pipeline.sh. Appendix arm: "is per-timepoint reconstruction regularisation alone
enough, or are latent dynamics needed?"

Exactly TWO differences from GR-GRU-D, both in the latent path's temporal
coupling; everything else (GRU-D encoder + empirical-mean post-init, the
classification path h_t + s -> LabelEmission, the z-only emission, the fixed
loss protocol alpha_y=2.05, beta_kl=1.0, no KL warmup, alpha_o = 1/sum_c p_c,
and the 80-trial HPO protocol) is identical:

1. Prior: p(z_t) = p(z_1) for every t — the learned static prior produced by
   prior_init is broadcast across all timesteps. GatedTransition (trans_net)
   is NOT instantiated (trans_net is None; the parameter count is honest).
2. Variational posterior (combiner): q(z_t | h_t) — the z recursion is
   removed. Implementation keeps STLCombiner unchanged but feeds a ZERO
   vector as z_prev at EVERY timestep (the existing t=1 convention of z_0=0,
   extended to all t). With the z input always zero the posterior is a
   function of h_t alone, and the latents are conditionally independent
   across time.

The result is a per-timepoint supervised VAE on top of the encoder
representation: the ONLY difference from GR-GRU-D is the presence/absence of
latent dynamics, which is this arm's reason to exist.

Search-space reuse justification: suggest_trial_params / apply_trial_params
are imported from grgrud.py (not copied). cfg.trans_hidden remains a LIVE
dimension in this arm even though there is no transition network — it is also
the hidden width of the combiner (STLCombiner hidden_dim) and of prior_init,
both of which this arm instantiates. The shared search space therefore
contains no dead dimensions here.
"""
from __future__ import annotations

import sys

import torch

from grgrud_core import (
    GRGRUDCore,
    GRGRUDModelBase,
    _inject_recon_meta,
    _post_init_grgrud,
    apply_trial_params,
    assert_input_decay_gradient,
    enforce_cfg,
    make_extra_summary,
    make_run_main,
    make_train_on_split,
    suggest_trial_params,
)
from grgrud_markov import GRGRUDMarkovModel
from model_base import (
    CFG,
    build_common_argparser,
    cfg_from_args,
    make_smoke_batch,
    run_cli_with_logging,
)

MODEL_KEY = "grgrud_static"


# =========================================================================
# Static-prior core: p(z_t) = p(z_1), q(z_t | h_t) — no latent dynamics
# =========================================================================
class StaticCore(GRGRUDCore):
    """GR-GRU-D core with a static learned prior and no z recursion."""

    def __init__(self, Do: int, Ds: int, cfg: CFG):
        super().__init__(Do=Do, Ds=Ds, cfg=cfg, static_prior=True)


class GRGRUDStaticModel(GRGRUDModelBase):
    def __init__(self, Do: int, Ds: int, cfg: CFG):
        super().__init__(Do=Do, Ds=Ds, cfg=cfg, core_cls=StaticCore)


# ---- uniform arm API (consumed by model_registry.py) ----
enforce_static_cfg = enforce_cfg   # v1 name kept as an alias
MODEL_CLASS = GRGRUDStaticModel
PRE_TRAIN_FN = _inject_recon_meta
POST_INIT_FN = _post_init_grgrud
train_on_split = make_train_on_split(GRGRUDStaticModel)
run_main = make_run_main(
    GRGRUDStaticModel, train_on_split,
    make_extra_summary(GRGRUDStaticModel, "GR-GRU-D: static prior, no latent dynamics (optional)"),
    "GR-GRU-D static-prior arm (optional) — internal + external test",
)


def run_cpu_smoke_test():
    B, T, Do, Ds = 2, 5, 4, 3
    cfg = CFG()
    cfg.z_dim = 6
    cfg.enc_hidden = 8
    cfg.trans_hidden = 10
    cfg.fuse_hidden = 7
    cfg.dec_hidden = 9
    cfg.fuse_layers = 2
    cfg.dropout = 0.0
    cfg.recon_indices = tuple(range(Do))
    enforce_static_cfg(cfg)

    torch.manual_seed(11)
    model = GRGRUDStaticModel(Do=Do, Ds=Ds, cfg=cfg)
    mean = torch.randn(Do).float()
    model.core.grud_cell.set_empirical_mean(mean)

    # 1) No transition network, and strictly fewer parameters than the full
    #    GR-GRU-D under the same cfg (= GatedTransition really removed).
    assert model.core.trans_net is None, "static arm instantiated trans_net"
    torch.manual_seed(11)
    ref = GRGRUDMarkovModel(Do=Do, Ds=Ds, cfg=cfg)
    n_static = int(sum(p.numel() for p in model.parameters()))
    n_full = int(sum(p.numel() for p in ref.parameters()))
    assert n_static < n_full, \
        f"static arm not smaller than GR-GRU-D ({n_static} vs {n_full})"
    del ref

    batch = make_smoke_batch(B, T, Do, Ds)
    # Perturbed batch: ONLY the last-timestep observations change.
    batch2 = dict(batch)
    batch2["o"] = batch["o"].clone()
    batch2["o"][:, -1] = batch2["o"][:, -1] + 1.0

    # 5) Standard set (mirrors grgrud smoke): fast/full forward_logits
    #    agreement, shapes, finiteness.
    logits, _, _ = model.forward_logits(batch)
    full = model.core.forward_pass(
        o=batch["o"], om=batch["o_mask"], s=batch["s"],
        seq_mask=batch["seq_mask"], time_mask=batch["time_mask"],
        sample_latent=False, compute_recon=True, compute_kl=True,
    )
    logits_full = model.core.label_emission.logits(full["h_seq"], batch["s"])
    assert torch.allclose(logits, logits_full, atol=1e-6), \
        "forward_logits fast path diverged from full-path h_seq logits"
    assert logits.shape == (B, T)
    assert torch.isfinite(logits).all()

    # Logit causality: perturbing o[:, -1] must leave earlier logits unchanged
    # and must reach the last logit (vacuous-test guard).
    with torch.no_grad():
        logits2, _, _ = model.forward_logits(batch2)
    assert torch.allclose(logits[:, :-1], logits2[:, :-1], atol=1e-6), \
        "changing o[:, -1] leaked into earlier logits (causality violated)"
    assert not torch.allclose(logits[:, -1], logits2[:, -1]), \
        "perturbing o[:, -1] did not reach the last logit (vacuous test)"

    # 2)-4) Wiring proofs via spies on the ACTUAL forward used by the loss.
    #  - combiner.forward_step spy: capture every (z_prev, q_out).
    #  - prior_init forward hook: capture every prior output.
    combiner = model.core.combiner
    orig_step = combiner.forward_step
    step_captured = []   # (z_prev, q_out) per call, in call order

    def _spy_step(z_prev, h_proj_t, Wz_t):
        q_out = orig_step(z_prev, h_proj_t, Wz_t)
        step_captured.append((z_prev.detach().clone(), q_out.detach().clone()))
        return q_out

    prior_captured = []  # prior_init output per call
    hook = model.core.prior_init.register_forward_hook(
        lambda mod, inp, outp: prior_captured.append(outp.detach().clone())
    )
    combiner.forward_step = _spy_step
    try:
        out = model.forward(batch)      # sample_latent=False -> deterministic
        n_calls_first = len(step_captured)
        n_prior_first = len(prior_captured)
        with torch.no_grad():
            model.forward(batch2)
    finally:
        combiner.forward_step = orig_step
        hook.remove()

    # 2) z-recursion absence, proven on the wiring: every z_prev the combiner
    #    actually received is the zero vector, and it was called exactly T
    #    times per forward.
    assert n_calls_first == T and len(step_captured) == 2 * T, \
        "combiner.forward_step call count != T per forward"
    for z_prev, _ in step_captured:
        assert torch.count_nonzero(z_prev).item() == 0, \
            "combiner received a nonzero z_prev (z recursion still wired)"

    # 3) Static-prior wiring: prior_init is called exactly once per forward,
    #    and the prior the KL consumes does not change when o[:, -1] is
    #    perturbed (compare the captured prior_init outputs across forwards).
    assert n_prior_first == 1 and len(prior_captured) == 2, \
        "prior_init call count != 1 per forward"
    assert torch.equal(prior_captured[0], prior_captured[1]), \
        "static prior changed under an o[:, -1] perturbation"

    # 4) Latent-path causality (consequence of no recursion): perturbing
    #    o[:, -1] leaves the q statistics at t < T unchanged (unidirectional
    #    encoder + no recursion => earlier q cannot change), and DOES change
    #    the last-step q (vacuous-test guard).
    q_a = [step_captured[t][1] for t in range(T)]
    q_b = [step_captured[T + t][1] for t in range(T)]
    for t in range(T - 1):
        assert torch.allclose(q_a[t], q_b[t], atol=1e-6), \
            f"q statistics at t={t} changed under an o[:, -1] perturbation"
    assert not torch.allclose(q_a[T - 1], q_b[T - 1]), \
        "perturbing o[:, -1] did not reach the last-step q (vacuous test)"

    # 5) Loss / gradient finiteness.
    assert torch.isfinite(out["loss"])
    assert torch.isfinite(out["kl"])
    out["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert_input_decay_gradient(model, MODEL_KEY)

    print("[smoke] grgrud_static CPU smoke passed")


if __name__ == "__main__":
    parser = build_common_argparser(
        description="GR-GRU-D (static prior, optional arm): p(z_t)=p(z_1) broadcast, "
                    "q(z_t|h_t) with the z recursion removed — no latent "
                    "dynamics (appendix arm). Same encoder/classifier/loss "
                    "protocol and 80-trial HPO as GR-GRU-D."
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
    enforce_static_cfg(cfg)

    run_cli_with_logging(cfg, lambda: run_main(
        cfg,
        train_fn=train_on_split,
        model_class=GRGRUDStaticModel,
        enforce_cfg_fn=enforce_static_cfg,
        suggest_params_fn=suggest_trial_params,
        apply_params_fn=apply_trial_params,
    ))

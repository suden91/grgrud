"""
grgrud_markov.py - GR-GRU-D, the PROPOSED model of the paper (key `grgrud_markov`;
the suffix names the Markov transition prior).

Transition prior p(z_t | z_{t-1}) with no conditioning on the encoder state
(paper Sec. 3.1, Eq. (3)); GRU-D encoder, combiner q(z_t | z_{t-1}, h_t),
z-only emission, label head on h_t + s, fixed loss protocol and HPO search
space are provided by grgrud_core.py.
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
    enforce_cfg,
    make_extra_summary,
    make_run_main,
    make_train_on_split,
    smoke_cfg,
    smoke_common,
    suggest_trial_params,
)
from model_base import (
    CFG,
    build_common_argparser,
    cfg_from_args,
    make_smoke_batch,
    run_cli_with_logging,
)

MODEL_KEY = "grgrud_markov"


class GRGRUDMarkovModel(GRGRUDModelBase):
    """GR-GRU-D with the unconditional (Markov) transition prior."""

    def __init__(self, Do: int, Ds: int, cfg: CFG):
        super().__init__(Do=Do, Ds=Ds, cfg=cfg, core_cls=GRGRUDCore)


MODEL_CLASS = GRGRUDMarkovModel
PRE_TRAIN_FN = _inject_recon_meta
POST_INIT_FN = _post_init_grgrud
train_on_split = make_train_on_split(GRGRUDMarkovModel)
run_main = make_run_main(
    GRGRUDMarkovModel, train_on_split,
    make_extra_summary(GRGRUDMarkovModel, "GR-GRU-D: Markov transition (proposed)"),
    "GR-GRU-D (proposed, Markov transition) — internal + external test",
)


def run_cpu_smoke_test():
    B, T, Do, Ds = 2, 5, 4, 3
    cfg = smoke_cfg(Do)
    torch.manual_seed(11)
    model = GRGRUDMarkovModel(Do=Do, Ds=Ds, cfg=cfg)
    model.core.grud_cell.set_empirical_mean(torch.randn(Do).float())
    batch = make_smoke_batch(B, T, Do, Ds)
    # Unconditional transition prior: gate input is z_dim only.
    assert int(model.core.trans_cond_dim) == 0
    assert int(model.core.trans_net.gate_mlp[0].in_features) == cfg.z_dim
    assert int(model.core.combiner.comb_in) == cfg.enc_hidden * 2
    smoke_common(model, batch, MODEL_KEY)
    print(f"[smoke] {MODEL_KEY} CPU smoke passed")


if __name__ == "__main__":
    parser = build_common_argparser(
        description="GR-GRU-D (proposed): GRU-D encoder + latent state-space generative "
                    "model with Markov transition prior p(z_t|z_{t-1}). Statics enter the label head only."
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
        model_class=GRGRUDMarkovModel,
        enforce_cfg_fn=enforce_cfg,
        suggest_params_fn=suggest_trial_params,
        apply_params_fn=apply_trial_params,
    ))

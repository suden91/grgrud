#!/usr/bin/env python3
"""export_holdout_predictions.py — 최종 모형의 조기종료 홀드아웃(개발 도메인) 예측 내보내기.

목적: 사후 재보정(온도 스케일링) 기준선을 위해, 각 시드 모형이 가중치 갱신에 쓰지 않은
개발 도메인(MIMIC-IV) 표본의 예측확률이 필요하다. 최종 학습은 fold-0 train+val을 합친
전체 dev를 seed=321(final_holdout_seed)로 다시 층화 분할해 train / early-stop 홀드아웃을
만들었으므로(model_base.run_main_v12), 여기서 동일한 함수로 그 분할을 재현하고
홀드아웃 재원의 시점별 예측을 external export와 같은 스키마로 저장한다.

  stay_id, grid, p, y, y_valid, y_stay, event_grid   (export_timepoint_predictions.py와 동일)

주의: 홀드아웃은 조기종료(체크포인트 선택)에 쓰였다. 온도 스케일링을 이 표본에 맞추는
것은 Guo et al.(2017)의 관행(검증 분할에 적합)과 동일하며, 검정 도메인(eICU)은 건드리지 않는다.

사용 (저장소 루트, GPU):
  python export_holdout_predictions.py --model grud \
      --folds_dir artifacts_v2/folds \
      --ckpt artifacts_v2/cv_grud/final_model/seed_1/final_best.pt \
      --out artifacts_v2/preds/holdout/preds_grud_s1.parquet \
      --expect_stays 14543      # summary_seed_1.json의 final_training.early_stop_val_stays (선택)
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

from model_base import (
    ArrayStoreV12,
    StayDatasetV12,
    _external_cv_layout_info,
    batch_to_device_v12,
    cfg_from_full_dict,
    load_fold_bundle_v12,
    make_loader_v12,
    stratified_holdout_split,
)
from export_timepoint_predictions import get_model_hooks


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    import model_registry
    ap.add_argument("--model", required=True, choices=sorted(model_registry.ARMS))
    ap.add_argument("--folds_dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch_size", type=int, default=0)
    ap.add_argument("--expect_stays", type=int, default=None,
                    help="summary_seed_<s>.json의 final_training.early_stop_val_stays 와 대조")
    args = ap.parse_args()
    device = args.device

    ckpt = torch.load(args.ckpt, map_location=device)
    cfg = cfg_from_full_dict(ckpt["cfg"])
    cfg.device = device
    if args.batch_size:
        cfg.batch_size = args.batch_size
    module, model_class, enforce_cfg_fn, pre_train_fn = get_model_hooks(args.model)
    if enforce_cfg_fn is not None:
        enforce_cfg_fn(cfg)

    layout = _external_cv_layout_info(args.folds_dir)
    if layout is None:
        raise RuntimeError(f"{args.folds_dir}: external-CV layout (meta.json) not found")
    bundle = load_fold_bundle_v12(cfg, layout["fold_dirs"][0], load_external_test=False)

    # ── 최종 학습과 동일한 조기종료 홀드아웃 재현 (model_base.run_main_v12 와 동일 코드 경로) ──
    df_dev = pd.concat([bundle["df_tr"], bundle["df_va"]], ignore_index=True)
    store_dev = ArrayStoreV12(
        df_dev, o_cols=bundle["o_cols"], o_mask_cols=bundle["o_mask_cols"],
        static_cols=bundle["static_cols"], y_col=bundle["y_col"],
        y_mask_col=bundle["y_mask_col"], time_mask_col=bundle["time_mask_col"],
        stay_col=bundle["stay_col"], time_col=bundle["time_col"],
    )
    n_tr0, n_va0 = len(bundle["stays_tr"]), len(bundle["stays_va"])
    frac = (cfg.final_holdout_frac if getattr(cfg, "final_holdout_frac", None) is not None
            else n_va0 / max(1, n_tr0 + n_va0))
    _, es_stays = stratified_holdout_split(
        df_dev, seed=int(cfg.final_holdout_seed), frac=frac,
        stay_col=bundle["stay_col"], time_col=bundle["time_col"],
        y_col=bundle["y_col"], y_mask_col=bundle["y_mask_col"],
        time_mask_col=bundle["time_mask_col"],
        groups=bundle.get("stay_groups"),   # v2: patient-level resplit (matches training)
        strata_tol=bundle["meta"].get("cv", {}).get("strata_tol"),
    )
    print(f"[holdout resplit] full_dev={n_tr0 + n_va0} -> early_stop={len(es_stays)} "
          f"(seed={cfg.final_holdout_seed}, frac={frac:.4f})")
    if args.expect_stays is not None and int(args.expect_stays) != len(es_stays):
        raise RuntimeError(f"holdout size {len(es_stays)} != expected {args.expect_stays} "
                           "— resplit does not match the training run; refusing to write")

    # pre_train_fn: GR-GRU-D 계열은 recon meta를 cfg에 주입 (store 무관); GRU-D의
    # empirical mean은 체크포인트에 저장된 버퍼가 load_state_dict로 복원된다.
    bundle["store_tr"], bundle["stays_tr"] = store_dev, es_stays
    if pre_train_fn is not None:
        pre_train_fn(cfg, bundle)

    model = model_class(Do=len(bundle["o_cols"]), Ds=len(bundle["static_cols"]), cfg=cfg).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    store, stays = store_dev, es_stays
    ld = make_loader_v12(cfg, StayDatasetV12(store, stays), shuffle=False, drop_last=False)
    event_grid = {int(s): int(store.arr_time[store.stay_to_idx[int(s)]].max()) for s in stays}
    y_stay = {int(s): int(store.stay_to_label[int(s)]) for s in stays}

    rec = {k: [] for k in ("stay", "grid", "p", "y", "yv")}
    for batch in ld:
        batch_to_device_v12(batch, device)
        logits, _, _ = model.forward_logits(batch, sample_latent=False)
        prob = torch.sigmoid(logits).cpu().numpy()
        lengths = batch["lengths"].cpu().numpy().astype(int)
        sids = batch["stay_id"].cpu().numpy().astype(int)
        y_np = batch["y"].cpu().numpy()
        yv_np = ((batch["time_mask"] * batch["y_mask"]) > 0.5).cpu().numpy()
        for b in range(prob.shape[0]):
            sid, L = int(sids[b]), int(lengths[b])
            grids = store.arr_time[store.stay_to_idx[sid]]
            rec["stay"].append(np.full(L, sid, dtype=np.int64))
            rec["grid"].append(grids[:L].astype(np.int64))
            rec["p"].append(prob[b, :L].astype(np.float32))
            rec["y"].append(y_np[b, :L].astype(np.float32))
            rec["yv"].append(yv_np[b, :L].astype(np.int8))

    stay_arr = np.concatenate(rec["stay"])
    df = pd.DataFrame({
        "stay_id": stay_arr, "grid": np.concatenate(rec["grid"]),
        "p": np.concatenate(rec["p"]), "y": np.concatenate(rec["y"]),
        "y_valid": np.concatenate(rec["yv"]),
        "y_stay": np.array([y_stay[int(s)] for s in stay_arr], dtype=np.int64),
        "event_grid": np.array([event_grid[int(s)] for s in stay_arr], dtype=np.int64),
    })
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_parquet(args.out, index=False)
    m = df["y_valid"].to_numpy() == 1
    print(f"[saved] {args.out} | rows={len(df):,} stays={len(stays):,} "
          f"valid={int(m.sum()):,} pos_rate={df.loc[m, 'y'].mean():.4f} mean_p={df.loc[m, 'p'].mean():.4f}")


if __name__ == "__main__":
    main()

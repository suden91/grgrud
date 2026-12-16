#!/usr/bin/env python3
"""sim_generate.py — 파이프라인 스키마 호환 합성 ICU 시계열 생성기.

목적: 학습 손실 설계(생성 손실 결합)가 분포 이동 강도에 따라 예측확률의 신뢰성을
어떻게 지키는지, 그리고 그 효과가 잠재 동역학의 존재에 의존하는지를 통제된
조건에서 확인한다. 생성기는 의도적으로 논문의 모형족(DMM/SRNN) 밖이다:
  - 잠재 중증도 s_t: 체제 전환(안정/악화)이 있는 평균회귀 확률과정
  - 장기 손상 o_t: s_t를 느리게 따라가는 두 번째 시간척도 (검사값이 여기서 생성)
  - 관측: 비선형 채널별 함수 + 잡음, 정보적 결측(관측확률이 s_t에 의존)
  - 사망: s_t 의존 시간당 위험률 (첫 발생), 퇴원: LOS 상한 + 안정 조건

이동 손잡이 --shift s∈[0,1] (검정 도메인 전용):
  환자 구성(연령 +8s, 허약도 +0.4s, 악화 위험 로짓 +0.6s)
  기록 관행(검사 관측 로짓 -1.0s, 활력징후 -0.6s, 저빈도 활력징후 -1.0s)
  측정 차이(잡음 표준편차 x(1+0.6s), 채널별 고정 편향 delta_k * s)
  범주 코딩: 검정 도메인은 eICU 코딩(Male/Female, ethnicity)으로 출력해
  prepare_external_fold.py의 _harmonize_eicu 경로를 그대로 탄다.

부정 대조 --dynamics static: s_t를 시점 간 독립으로 생성(전역 평균 + 잡음),
o_t = s_t. 이력이 예측에 기여하지 않으므로 시점 간 결합의 이득이 사라져야 한다.

출력 컬럼(실제 make_data_*.py와 동일 규약):
  stay_id, grid, u__hours_since_admit, y_death_nextgrid, mask_death_valid_aligned,
  time_mask, vs_<k>_last/_obs/_missing, lb_<k>_last/_obs/_missing,
  age, gender, race|ethnicity, icu_los_hours
"""
import argparse
import os

import numpy as np
import pandas as pd

VITALS = ["hr", "sbp", "dbp", "map", "rr", "spo2", "temp", "gcs", "fio2"]
LABS = ["bilirubin", "creatinine", "lactate", "pao2", "ph", "platelet", "wbc"]
LOW_FREQ_VITALS = {"temp", "gcs", "fio2"}
GH, HORIZON, MIN_OFF = 1, 24, 4
RACES_MIMIC = ["WHITE", "BLACK/AFRICAN AMERICAN", "HISPANIC/LATINO", "ASIAN", "OTHER"]
RACES_EICU = ["Caucasian", "African American", "Hispanic", "Asian", "Native American"]

# 채널별 고정 편향(측정 차이): shift=1일 때의 크기
CHANNEL_BIAS = {
    "hr": 3.0, "sbp": 6.0, "dbp": 3.0, "map": 4.0, "rr": 1.5, "spo2": -1.0, "temp": 0.25,
    "gcs": -0.3, "fio2": 0.04, "bilirubin": 0.15, "creatinine": 0.12, "lactate": 0.25,
    "pao2": -8.0, "ph": -0.02, "platelet": -15.0, "wbc": 0.8,
}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def emit(s, o, rng, noise_scale):
    """잠재 (s, o) -> 16채널 값. 비선형·이질적 스케일."""
    n = len(s)
    N = lambda sd: rng.normal(0.0, sd * noise_scale, n)
    v = {
        "hr":   80 + 18 * np.tanh(s) + 6 * np.maximum(s, 0) ** 2 + N(6),
        "sbp":  120 - 14 * np.tanh(s) - 8 * np.maximum(s - 1, 0) + N(9),
        "dbp":  70 - 8 * np.tanh(s) + N(6),
        "rr":   17 + 4 * s + 2 * np.maximum(s - 1, 0) ** 2 + N(2.5),
        "spo2": 97 - 2.5 * sigmoid(2 * (s - 1)) * 4 + N(1.2),
        "temp": 36.8 + 0.5 * np.tanh(s) + N(0.35),
        "gcs":  15 - 4 * sigmoid(2.5 * (s - 1.2)) - 3 * sigmoid(3 * (s - 2.2)) + N(0.6),
        "fio2": 0.21 + 0.35 * sigmoid(2 * (s - 0.8)) + N(0.04),
        "bilirubin": np.exp(-0.3 + 0.55 * o + N(0.25)),
        "creatinine": np.exp(-0.1 + 0.4 * o + 0.15 * np.maximum(o, 0) ** 2 + N(0.2)),
        "lactate": np.exp(0.2 + 0.6 * s + 0.3 * np.maximum(s - 1, 0) ** 2 + N(0.25)),
        "pao2": 95 - 18 * sigmoid(1.5 * (s - 0.5)) + N(12),
        "ph":   7.40 - 0.05 * np.tanh(s) - 0.04 * np.maximum(s - 1.5, 0) + N(0.03),
        "platelet": 220 - 45 * np.tanh(o) + N(35),
        "wbc":  9 + 4 * np.maximum(s, 0) + N(2.5),
    }
    v["map"] = (v["sbp"] + 2 * v["dbp"]) / 3 + N(2)
    return v


def simulate_stay(sid, rng, dynamics, shift, coding):
    """한 재원의 시계열 생성. 반환: DataFrame(rows=grid) 또는 None."""
    age = float(np.clip(rng.normal(65 + 8 * shift, 15), 18, 95))
    frailty = rng.normal(0.4 * shift, 1.0)
    gender_m = rng.random() < 0.55
    race_idx = rng.choice(5, p=[0.66, 0.12, 0.08, 0.05, 0.09])

    los_cap = float(np.clip(rng.lognormal(np.log(60), 0.55), 6, 240))
    T_max = int(los_cap // GH) + 1

    # 잠재 과정
    switch01 = sigmoid(-5.0 + 0.6 * frailty + 0.02 * (age - 65) + 0.6 * shift)
    switch10 = 0.03
    mu0, mu1 = -0.5 + 0.3 * frailty, 2.0 + 0.3 * frailty
    kappa, sig_s = 0.15, 0.35
    r = int(rng.random() < sigmoid(-2.0 + 0.5 * frailty + 0.02 * (age - 65) + 0.4 * shift))
    s_list, o_list = [], []
    if dynamics == "dynamic":
        s = (mu1 if r else mu0) + rng.normal(0, 0.7)
        o = s
        for t in range(T_max):
            s_list.append(s); o_list.append(o)
            # 다음 상태
            if r == 0 and rng.random() < switch01: r = 1
            elif r == 1 and rng.random() < switch10: r = 0
            mu = mu1 if r else mu0
            s = s + kappa * (mu - s) + rng.normal(0, sig_s)
            o = o + 0.10 * (s - o) + rng.normal(0, 0.08)
    else:  # static: 재원별 상수 잠재(무작위 효과). 신호는 있되 시점 순서가 무의미.
        mu_i = 0.05 + 0.55 * shift + 0.9 * frailty + 0.012 * (age - 65) + rng.normal(0, 0.6)
        for t in range(T_max):
            s = mu_i + rng.normal(0, 0.9)   # 관측용 순간 요동 (i.i.d.)
            s_list.append(s); o_list.append(mu_i)  # 위험·검사값은 상수 잠재에서
    s_arr, o_arr = np.array(s_list), np.array(o_list)

    # 사망 (첫 발생) / 퇴원 — static 생성기는 상수 잠재(o_arr)가 위험을 결정
    haz_src = s_arr if dynamics == "dynamic" else o_arr
    lam = np.minimum(0.00035 * np.exp(1.0 * haz_src + 0.35 * np.maximum(haz_src - 1.5, 0) ** 2), 0.3)
    death_hr = None
    for t in range(T_max):
        if rng.random() < lam[t]:
            death_hr = (t + 1) * GH
            break
    if death_hr is not None:
        los = float(death_hr)
    else:
        los = los_cap
    if los < 4.0:
        return None
    T = int(los // GH) + 1
    T = min(T, T_max)
    s_arr, o_arr = s_arr[:T], o_arr[:T]

    # 관측·결측
    vals = emit(s_arr, o_arr, rng, 1.25 + 0.6 * shift)
    grid = np.arange(T)
    row = {"stay_id": sid, "grid": grid.astype(np.int64),
           "u__hours_since_admit": (grid * GH).astype(np.float32)}
    adm_bump = np.where(grid < 2, 1.5, 0.0)
    for k in VITALS + LABS:
        if k in LABS:
            logit = -2.2 + 0.9 * s_arr + adm_bump - 1.0 * shift
        elif k in LOW_FREQ_VITALS:
            logit = 0.5 + 0.5 * s_arr - 1.0 * shift
        else:
            logit = 1.4 + 0.3 * s_arr - 0.6 * shift
        obs = rng.random(T) < sigmoid(logit)
        x = vals[k] + CHANNEL_BIAS[k] * shift
        pre = "lb" if k in LABS else "vs"
        row[f"{pre}_{k}_last"] = np.where(obs, x, np.nan).astype(np.float32)
        row[f"{pre}_{k}_obs"] = obs.astype(np.int8)
        row[f"{pre}_{k}_missing"] = (~obs).astype(np.int8)

    # 라벨: 이 격자 시간 이후 24h 내 사망
    end_hr = (grid + 1) * GH
    if death_hr is not None:
        y = ((death_hr > end_hr) & (death_hr <= end_hr + HORIZON)) | (death_hr == end_hr)
    else:
        y = np.zeros(T, dtype=bool)
    row["y_death_nextgrid"] = y.astype(np.int8)
    row["mask_death_valid_aligned"] = (end_hr >= MIN_OFF).astype(np.int8)
    row["time_mask"] = np.ones(T, dtype=np.int8)
    row["age"] = np.full(T, age, dtype=np.float32)
    row["icu_los_hours"] = np.full(T, los, dtype=np.float32)
    if coding == "mimic":
        # v2: prepare_external_fold.py splits MIMIC-coded data by patient; the
        # simulator draws one stay per patient, so subject_id = stay_id.
        row["subject_id"] = np.full(T, sid, dtype=np.int64)
        row["gender"] = np.full(T, "M" if gender_m else "F", dtype=object)
        row["race"] = np.full(T, RACES_MIMIC[race_idx], dtype=object)
    else:
        row["gender"] = np.full(T, "Male" if gender_m else "Female", dtype=object)
        row["ethnicity"] = np.full(T, RACES_EICU[race_idx], dtype=object)
    return pd.DataFrame(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_stays", type=int, required=True)
    ap.add_argument("--shift", type=float, default=0.0)
    ap.add_argument("--dynamics", choices=["dynamic", "static"], default="dynamic")
    ap.add_argument("--coding", choices=["mimic", "eicu"], default="mimic",
                    help="개발 도메인=mimic, 검정 도메인=eicu (조화 함수 경로 통과용)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stay_id_offset", type=int, default=0)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    frames = []
    sid = a.stay_id_offset
    while len(frames) < a.n_stays:
        sid += 1
        df = simulate_stay(sid, rng, a.dynamics, a.shift, a.coding)
        if df is not None:
            frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    out.to_parquet(a.out, index=False)
    ystay = out.groupby("stay_id")["y_death_nextgrid"].max()
    valid = out["mask_death_valid_aligned"] == 1
    obs_cols = [c for c in out.columns if c.endswith("_obs")]
    print(f"[sim] {a.dynamics} shift={a.shift} coding={a.coding} -> {a.out}")
    print(f"      stays={out['stay_id'].nunique():,} rows={len(out):,} "
          f"stay-mortality={ystay.mean():.3f} timepoint-pos-rate={out.loc[valid,'y_death_nextgrid'].mean():.4f} "
          f"mean-LOS={out.groupby('stay_id')['icu_los_hours'].first().mean():.1f}h "
          f"mean-obs-rate={out[obs_cols].mean().mean():.3f}")


if __name__ == "__main__":
    main()

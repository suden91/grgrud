#!/usr/bin/env bash
# run_sim.sh — 모의실험 전체 실행 (저장소 루트 ~/grgrud 에서, venv 활성화 후)
#
# 반복 재생성 설계 (R 회 반복, 기본 R=10):
#   반복 r 마다 (1) 개발/검정 자료를 새 난수 시드로 생성하고 (2) 폴드를 만든 뒤
#   (3) 네 arm 을 학습 시드 r 로 한 번씩 학습하고 (4) 이동 강도별로 export 한다.
#   자료 시드와 학습 시드가 반복마다 함께 바뀌므로, 결과의 변동에는 자료 표집과
#   학습 초기화의 변동이 모두 들어간다. 비교는 같은 반복 안에서 대응시킨다
#   (sim_test.py, 대응 t 검정, 자유도 R-1). 결과 CSV 의 seed 열 = 반복 번호 r.
#   자료 시드: 개발 1000*r+100, 검정(강도 i번째) 1000*r+200+i  (반복 간·용도 간 중복 없음)
#   REPS="1" 로 두면 종전 단일 자료 설계와 같은 구조(단, 시드 값은 다름).
# 재실행 안전: 이미 있는 데이터/폴드/체크포인트/preds 는 건너뜀.
# v2: arm = grud, grud_fc, grgrud_markov, grgrud (정적 사전 변형 대신 결정론적 예측 헤드);
#     GRU-D 입력 감쇠 수정 반영; 시뮬레이션은 내부검정셋 없음(--internal_test_mode none).
#     v1 결과(artifacts_sim/)는 버그 영향을 받으므로 인용하지 말 것.
set -euo pipefail

SIM="${SIM:-artifacts_sim_v2}"
GPU="${GPU:-0}"
GENS="${GENS:-dynamic static}"
SHIFTS="${SHIFTS:-0 0.25 0.5 0.75 1}"
REPS="${REPS:-1 2 3 4 5 6 7 8 9 10}"
ARMS="${ARMS:-grud grud_fc grgrud_markov}"   # keys follow model_registry.py
N_DEV="${N_DEV:-8000}"
N_TEST="${N_TEST:-4000}"
PARAMS="${PARAMS:-sim_params.json}"

script_of() { python model_registry.py script "$1"; }   # v2: single source of truth
log() { echo -e "\n===== [$(date '+%F %T')] $* ====="; }

for g in $GENS; do
  G="$SIM/$g"; mkdir -p "$G/preds"

  for r in $REPS; do
    D="$G/rep_$r"; mkdir -p "$D/data"
    DEV_SEED=$((1000*r + 100))

    # ---- 1) 데이터 (반복마다 새 시드) ----------------------------------------
    log "[$g] rep=$r data (dev seed=$DEV_SEED)"
    [ -f "$D/data/dev.parquet" ] || python sim_generate.py --n_stays "$N_DEV" --dynamics "$g" \
        --shift 0 --coding mimic --seed "$DEV_SEED" --out "$D/data/dev.parquet"
    i=0
    for s in $SHIFTS; do
      i=$((i+1))
      [ -f "$D/data/test_s${s}.parquet" ] || python sim_generate.py --n_stays "$N_TEST" \
          --dynamics "$g" --shift "$s" --coding eicu --seed $((1000*r + 200 + i)) \
          --stay_id_offset 1000000 --out "$D/data/test_s${s}.parquet"
    done

    # ---- 2) 폴드 (이동 강도별; 분할 시드는 고정) ----------------------------
    log "[$g] rep=$r folds"
    for s in $SHIFTS; do
      [ -f "$D/folds_s${s}/meta.json" ] || python prepare_external_fold.py \
          --mimic_path "$D/data/dev.parquet" --eicu_path "$D/data/test_s${s}.parquet" \
          --out_dir "$D/folds_s${s}" --seed 123 --internal_test_mode none \
          --external_cluster_unit stay > "$D/folds_s${s}.log" 2>&1   # synthetic data: no patient ids
    done
    FIRST_SHIFT=$(echo $SHIFTS | awk '{print $1}')

    # ---- 3) 학습 (arm 당 1회, 학습 시드 = r, 고정 파라미터) ------------------
    for arm in $ARMS; do
      sc=$(script_of "$arm")
      ck="$D/cv_${arm}/final_model/seed_${r}/final_best.pt"
      if [ -f "$ck" ]; then echo "  [skip] $g rep=$r $arm (ckpt exists)"; continue; fi
      log "[$g] rep=$r train $arm"
      CUDA_VISIBLE_DEVICES=$GPU python "$sc" \
        --folds_dir "$D/folds_s${FIRST_SHIFT}" --out_dir "$D/cv_${arm}" \
        --params_json "$PARAMS" --patience 6 --batch_size 128 \
        --seed "$r" --final_seed_subdir --device cuda:0 \
        2>&1 | tee "$D/train_${arm}.log" | grep -E "\[final\] Ep|External|error|Error" || true
    done

    # ---- 4) export (이동 강도별; 파일명의 s<r> 이 반복 번호) ------------------
    for arm in $ARMS; do
      ck="$D/cv_${arm}/final_model/seed_${r}/final_best.pt"
      for s in $SHIFTS; do
        out="$G/preds/preds_${arm}_s${r}_shift${s}.parquet"
        [ -f "$out" ] && continue
        CUDA_VISIBLE_DEVICES=$GPU python export_timepoint_predictions.py \
          --model "$arm" --folds_dir "$D/folds_s${s}" --ckpt "$ck" \
          --out "$out" --device cuda:0 2>&1 | grep -E "\[check\]|error|Error" || true
      done
    done
  done

  # ---- 5) 지표 (seed 열 = 반복 번호) --------------------------------------------
  log "[$g] eval"
  python sim_eval.py --preds_dir "$G/preds" --out "$G/results.csv"
done

# ---- 5b) 검정 (Table tab:sim p 값, 변형·생성기 간 비교, ECE 기울기) -----------
log "tests"
python sim_test.py --dynamic "$SIM/dynamic/results.csv" --static "$SIM/static/results.csv" \
    --out "$SIM/sim_tests.json"

# ---- 6) 그림 -----------------------------------------------------------------
log "plot"
RES=""; LAB=""
for g in $GENS; do RES="$RES $SIM/$g/results.csv"; LAB="$LAB $g"; done
python sim_plot.py --results $RES --labels $LAB --out "$SIM/fig_sim_shift.pdf"
log "done -> $SIM/{dynamic,static}/results.csv, $SIM/sim_tests.json, $SIM/fig_sim_shift.pdf"

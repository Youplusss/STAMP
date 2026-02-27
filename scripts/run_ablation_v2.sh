#!/usr/bin/env bash
set -euo pipefail

# =========================================
# LLM-TSAD (branch) ablation grid - v2
# =========================================
#
# Focus (Time-LLM core):
#   (I1) Sparse Prototype Routing + optional regularization
#   (I2) Uncertainty head (Gaussian) + NLL / score streams
#
# Usage example:
#   bash scripts/run_ablation_v2.sh \
#       --data SWaT \
#       --llm_model /root/code/huggingface/models--openai-community--gpt2 \
#       --device cuda \
#       --hf_cache_dir /root/code/huggingface
#

# -------------------------------
# parse simple args
# -------------------------------
DATA="SWaT"
# default to a GPT2-compatible identifier; override with --llm_model
LLM_MODEL="openai-community/gpt2"
DEVICE="cuda"
SEEDS=(42 43 44)
HF_CACHE_DIR="./hf_cache"
EPOCHS="10"
BATCH_SIZE="4"
LR="1e-4"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data) DATA="$2"; shift 2;;
    --llm_model) LLM_MODEL="$2"; shift 2;;
    --device) DEVICE="$2"; shift 2;;
    --seeds)
      # space-separated string, e.g. "42 43 44"
      read -r -a SEEDS <<< "$2"; shift 2;;
    --hf_cache_dir) HF_CACHE_DIR="$2"; shift 2;;
    --epochs) EPOCHS="$2"; shift 2;;
    --batch_size) BATCH_SIZE="$2"; shift 2;;
    --lr) LR="$2"; shift 2;;
    *) echo "Unknown arg: $1"; exit 1;;
  esac
done

ROOT_LOG="expe_branch_ablation_v2/${DATA}"
mkdir -p "$ROOT_LOG"

COMMON_TRAIN=(
  --data "$DATA"
  --branch llm_pred
  --epochs "$EPOCHS"
  --batch_size "$BATCH_SIZE"
  --lr "$LR"
  --device "$DEVICE"
  --llm_backend gpt2
  --llm_model "$LLM_MODEL"
  --hf_cache_dir "$HF_CACHE_DIR"
  --hf_local_files_only True
  --llm_patch_mode channel
  --llm_prompt_max_length 512
)

COMMON_TEST=(
  --data "$DATA"
  --branch llm_pred
  --device "$DEVICE"
  --method max
  --test_topk 1
  --test_topk_agg sum
  --llm_backend gpt2
  --llm_model "$LLM_MODEL"
  --hf_cache_dir "$HF_CACHE_DIR"
  --hf_local_files_only True
)

run_one() {
  local EXP_NAME="$1"; shift

  # args split: [shared/train args] --TEST_EXTRA [test-only args]
  local SHARED_ARGS=()
  local TEST_EXTRA=()
  local MODE="shared"
  while [[ $# -gt 0 ]]; do
    if [[ "$1" == "--TEST_EXTRA" ]]; then
      MODE="test"; shift; continue
    fi
    if [[ "$MODE" == "shared" ]]; then
      SHARED_ARGS+=("$1")
    else
      TEST_EXTRA+=("$1")
    fi
    shift
  done

  for SEED in "${SEEDS[@]}"; do
    echo "============================="
    echo "[RUN] ${EXP_NAME} | seed=${SEED}"
    echo "============================="

    local LOG_DIR="${ROOT_LOG}/${EXP_NAME}_seed${SEED}"

    # train
    python branch/run.py --log_dir "$LOG_DIR" --seed "$SEED" "${COMMON_TRAIN[@]}" "${SHARED_ARGS[@]}"

    # test (load best ckpt from trainer naming)
    local CKPT_PATH="${LOG_DIR}/pth/best_pred_only_${DATA}_llm_pred.pth"
    python branch/test.py --log_dir "$LOG_DIR" --seed "$SEED" --ckpt_path "$CKPT_PATH" \
      "${COMMON_TEST[@]}" "${SHARED_ARGS[@]}" "${TEST_EXTRA[@]}"
  done
}

# -------------------------------
# E0~E7 experiments (>=8 groups)
# -------------------------------

# E0 baseline (dense prototypes + deterministic head)
run_one "E0_base" \
  --llm_prompt_mode stats_short \
  --llm_prompt_root expe/prompt_bank \
  --llm_diag_prefix_len 0 \
  --llm_head_type deterministic \
  --llm_proto_topk 0 \
  --pred_loss_type mse \
  --TEST_EXTRA --llm_score_type pred

# E1 innovation-1 (sparse prototype routing only)
run_one "E1_proto_sparse" \
  --llm_prompt_mode stats_short \
  --llm_prompt_root expe/prompt_bank \
  --llm_diag_prefix_len 0 \
  --llm_head_type deterministic \
  --llm_proto_topk 16 \
  --llm_proto_temp 0.7 \
  --llm_proto_dropout 0.10 \
  --llm_proto_entropy_weight 0.0 \
  --llm_proto_usage_weight 0.0 \
  --llm_proto_diversity_weight 0.0 \
  --pred_loss_type mse \
  --TEST_EXTRA --llm_score_type pred

# E2 innovation-1 (sparse routing + regularization)
run_one "E2_proto_sparse_reg" \
  --llm_prompt_mode stats_short \
  --llm_prompt_root expe/prompt_bank \
  --llm_diag_prefix_len 0 \
  --llm_head_type deterministic \
  --llm_proto_topk 16 \
  --llm_proto_temp 0.7 \
  --llm_proto_dropout 0.10 \
  --llm_proto_entropy_weight 1e-3 \
  --llm_proto_usage_weight 1e-2 \
  --llm_proto_diversity_weight 1e-3 \
  --llm_aux_loss_weight 1.0 \
  --pred_loss_type mse \
  --TEST_EXTRA --llm_score_type pred

# E3 innovation-2 (Gaussian head + NLL loss, evaluate via NLL stream)
run_one "E3_gaussian_nll" \
  --llm_prompt_mode stats_short \
  --llm_prompt_root expe/prompt_bank \
  --llm_diag_prefix_len 0 \
  --llm_head_type gaussian \
  --llm_sigma_min 1e-3 \
  --llm_sigma_max 10.0 \
  --pred_loss_type nll \
  --TEST_EXTRA --llm_score_type nll

# E4 innovation-2 (Gaussian head + NLL loss, evaluate via sigma-normalized residual stream)
run_one "E4_gaussian_zscore" \
  --llm_prompt_mode stats_short \
  --llm_prompt_root expe/prompt_bank \
  --llm_diag_prefix_len 0 \
  --llm_head_type gaussian \
  --llm_sigma_min 1e-3 \
  --llm_sigma_max 10.0 \
  --pred_loss_type nll \
  --TEST_EXTRA --llm_score_type zscore

# E5 innovation-2 (Gaussian head + TopK×Horizon NLL (eval-align))
run_one "E5_gaussian_topk_nll" \
  --llm_prompt_mode stats_short \
  --llm_prompt_root expe/prompt_bank \
  --llm_diag_prefix_len 0 \
  --llm_head_type gaussian \
  --llm_sigma_min 1e-3 \
  --llm_sigma_max 10.0 \
  --pred_loss_type topk_nll \
  --pred_topk 1 \
  --pred_horizon_agg max \
  --pred_feature_agg sum \
  --TEST_EXTRA --llm_score_type nll

# E6 innovation-2 (Gaussian head + mix_nll)
run_one "E6_gaussian_mix_nll" \
  --llm_prompt_mode stats_short \
  --llm_prompt_root expe/prompt_bank \
  --llm_diag_prefix_len 0 \
  --llm_head_type gaussian \
  --llm_sigma_min 1e-3 \
  --llm_sigma_max 10.0 \
  --pred_loss_type mix_nll \
  --pred_mix_alpha 0.3 \
  --pred_mix_topk_base nll \
  --pred_topk 1 \
  --pred_horizon_agg max \
  --pred_feature_agg sum \
  --TEST_EXTRA --llm_score_type nll

# E7 combo (innovation-1 + innovation-2)
run_one "E7_proto_reg_gaussian_mix" \
  --llm_prompt_mode stats_short \
  --llm_prompt_root expe/prompt_bank \
  --llm_diag_prefix_len 0 \
  --llm_head_type gaussian \
  --llm_sigma_min 1e-3 \
  --llm_sigma_max 10.0 \
  --llm_proto_topk 16 \
  --llm_proto_temp 0.7 \
  --llm_proto_dropout 0.10 \
  --llm_proto_entropy_weight 1e-3 \
  --llm_proto_usage_weight 1e-2 \
  --llm_proto_diversity_weight 1e-3 \
  --llm_aux_loss_weight 1.0 \
  --pred_loss_type mix_nll \
  --pred_mix_alpha 0.3 \
  --pred_mix_topk_base nll \
  --pred_topk 1 \
  --pred_horizon_agg max \
  --pred_feature_agg sum \
  --TEST_EXTRA --llm_score_type nll

echo "All v2 ablations finished. Logs in: ${ROOT_LOG}"

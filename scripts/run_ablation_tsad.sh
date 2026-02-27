#!/usr/bin/env bash
set -euo pipefail

# ===============================
# LLM-TSAD (branch) ablation grid
# ===============================
#
# Usage:
#   bash scripts/run_ablation_tsad.sh \
#       --data SWaT \
#       --llm_model /path/to/local/llm \
#       --device cuda
#
# Notes:
# - This script trains + tests sequentially.
# - All experiments are isolated by --log_dir.

# -------------------------------
# parse simple args
# -------------------------------
DATA="SWaT"
LLM_MODEL="facebook/opt-125m"
DEVICE="cuda"
SEED="42"
HF_CACHE_DIR="./hf_cache"
EPOCHS="10"
BATCH_SIZE="4"
LR="1e-4"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data) DATA="$2"; shift 2;;
    --llm_model) LLM_MODEL="$2"; shift 2;;
    --device) DEVICE="$2"; shift 2;;
    --seed) SEED="$2"; shift 2;;
    --hf_cache_dir) HF_CACHE_DIR="$2"; shift 2;;
    --epochs) EPOCHS="$2"; shift 2;;
    --batch_size) BATCH_SIZE="$2"; shift 2;;
    --lr) LR="$2"; shift 2;;
    *) echo "Unknown arg: $1"; exit 1;;
  esac
done

ROOT_LOG="expe_branch_ablation/${DATA}"
mkdir -p "$ROOT_LOG"

COMMON_TRAIN=(
  --data "$DATA"
  --branch llm_pred
  --epochs "$EPOCHS"
  --batch_size "$BATCH_SIZE"
  --lr "$LR"
  --seed "$SEED"
  --device "$DEVICE"
  --llm_backend hf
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
)

run_one() {
  local EXP_NAME="$1"; shift
  echo "============================="
  echo "[RUN] ${EXP_NAME}"
  echo "============================="

  local LOG_DIR="${ROOT_LOG}/${EXP_NAME}"

  # train
  python branch/run.py --log_dir "$LOG_DIR" "${COMMON_TRAIN[@]}" "$@"

  # test
  python branch/test.py --log_dir "$LOG_DIR" "${COMMON_TEST[@]}" \
    --llm_backend hf --llm_model "$LLM_MODEL" --hf_cache_dir "$HF_CACHE_DIR" --hf_local_files_only True "$@"
}

# -------------------------------
# E0~E7 experiments
# -------------------------------

# E0 base: prompt=stats_short, diag_prefix_len=0, pred_loss=mse
run_one "E0_base" \
  --llm_prompt_mode stats_short \
  --llm_prompt_root expe/prompt_bank \
  --llm_diag_prefix_len 0 \
  --pred_loss_type mse

# E1 tsad_short (text-only TSAD prompt)
run_one "E1_tsad_short" \
  --llm_prompt_mode tsad_short \
  --llm_prompt_root expe/prompt_bank_tsad \
  --llm_diag_prefix_len 0 \
  --pred_loss_type mse

# E2 tsad (richer TSAD prompt)
run_one "E2_tsad" \
  --llm_prompt_mode tsad \
  --llm_prompt_root expe/prompt_bank_tsad \
  --llm_diag_prefix_len 0 \
  --pred_loss_type mse

# E3 tsad_hybrid + diag_prefix_len=4
run_one "E3_tsad_hybrid_diagP4" \
  --llm_prompt_mode tsad_hybrid \
  --llm_prompt_root expe/prompt_bank_tsad \
  --llm_diag_prefix_len 4 \
  --llm_diag_prefix_share True \
  --pred_loss_type mse

# E4 topk_mse only (eval-align loss)
run_one "E4_topk_mse" \
  --llm_prompt_mode stats_short \
  --llm_prompt_root expe/prompt_bank \
  --llm_diag_prefix_len 0 \
  --pred_loss_type topk_mse \
  --pred_topk 1 \
  --pred_horizon_agg max \
  --pred_feature_agg sum

# E5 tsad_hybrid + diag_prefix_len=4 + topk_mse
run_one "E5_tsad_hybrid_diagP4_topk" \
  --llm_prompt_mode tsad_hybrid \
  --llm_prompt_root expe/prompt_bank_tsad \
  --llm_diag_prefix_len 4 \
  --llm_diag_prefix_share True \
  --pred_loss_type topk_mse \
  --pred_topk 1 \
  --pred_horizon_agg max \
  --pred_feature_agg sum

# E6 tsad_hybrid + diag_prefix_len=4 + mix (alpha=0.3)
run_one "E6_tsad_hybrid_diagP4_mix_a03" \
  --llm_prompt_mode tsad_hybrid \
  --llm_prompt_root expe/prompt_bank_tsad \
  --llm_diag_prefix_len 4 \
  --llm_diag_prefix_share True \
  --pred_loss_type mix \
  --pred_mix_alpha 0.3 \
  --pred_mix_topk_base mse \
  --pred_topk 1 \
  --pred_horizon_agg max \
  --pred_feature_agg sum

# E7 tsad_hybrid + diag_prefix_len=4 + mix (alpha=0.5)
run_one "E7_tsad_hybrid_diagP4_mix_a05" \
  --llm_prompt_mode tsad_hybrid \
  --llm_prompt_root expe/prompt_bank_tsad \
  --llm_diag_prefix_len 4 \
  --llm_diag_prefix_share True \
  --pred_loss_type mix \
  --pred_mix_alpha 0.5 \
  --pred_mix_topk_base mse \
  --pred_topk 1 \
  --pred_horizon_agg max \
  --pred_feature_agg sum

# Optional: if you later add an augmentation flag in trainer (e.g., --asrf True),
# you can extend E7 or add a new run here.

echo "All ablations finished. Logs in: ${ROOT_LOG}"

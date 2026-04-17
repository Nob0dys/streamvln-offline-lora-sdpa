#!/bin/zsh
set -euo pipefail

source /opt/miniconda3/etc/profile.d/conda.sh
conda activate streamvln

export PYTHONPATH=/home/ubuntu/project/StreamVLN:${PYTHONPATH:-}
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

# Keep extension pruning disabled by default for pure offline action accuracy evaluation.
: ${STREAMVLN_EXT_FLAGS:='{"enable_sliding_kv": false, "enable_memory_loss": false, "enable_voxel_proxy": false, "enable_token_selection": false, "enable_dynamic_memory": false, "enable_multiscale_memory": false, "enable_voxel_rgbd": false}'}
export STREAMVLN_EXT_FLAGS

cd /home/ubuntu/project/StreamVLN

MODEL_PATH=${MODEL_PATH:-}
if [[ -z "$MODEL_PATH" ]]; then
  MODEL_PATH=$(ls -dt ./checkpoints/streamvln_offline_lora_sdpa_* 2>/dev/null | head -1 || true)
fi

if [[ -z "$MODEL_PATH" ]]; then
  echo "[error] MODEL_PATH is empty and no streamvln_offline_lora_sdpa_* checkpoint found."
  exit 1
fi

DATASET_ROOT=${DATASET_ROOT:-/home/ubuntu/dataset/VLN-Trajectory-Data/R2R/offline_r2r_val_unseen}
OUTPUT_DIR=${OUTPUT_DIR:-./experiments_ext/results/offline_action_acc_$(date +%Y%m%d_%H%M%S)}
BASE_MODEL_PATH=${BASE_MODEL_PATH:-}
MAX_EPISODES=${MAX_EPISODES:-0}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-512}
EVAL_MODE=${EVAL_MODE:-teacher_forcing}

mkdir -p "$OUTPUT_DIR"

echo "=========================================="
echo "StreamVLN Offline Action Accuracy Eval"
echo "=========================================="
echo "model_path:    $MODEL_PATH"
echo "dataset_root:  $DATASET_ROOT"
echo "output_dir:    $OUTPUT_DIR"
echo "max_episodes:  $MAX_EPISODES"
echo "eval_mode:     $EVAL_MODE"
echo "token_pruning: $STREAMVLN_EXT_FLAGS"
echo "=========================================="

if [[ "$EVAL_MODE" == "teacher_forcing" ]]; then
  cmd=(
    python streamvln_ext/entrypoints/eval_offline_action_acc_tf_ext.py
    --model_path "$MODEL_PATH"
    --dataset_root "$DATASET_ROOT"
    --output_path "$OUTPUT_DIR"
    --num_history 8
    --model_max_length 4096
    --max_episodes "$MAX_EPISODES"
  )
else
  cmd=(
    python streamvln_ext/entrypoints/eval_offline_action_acc_ext.py
    --model_path "$MODEL_PATH"
    --dataset_root "$DATASET_ROOT"
    --output_path "$OUTPUT_DIR"
    --num_future_steps 4
    --num_frames 32
    --num_history 8
    --model_max_length 4096
    --max_new_tokens "$MAX_NEW_TOKENS"
    --max_episodes "$MAX_EPISODES"
  )
fi

if [[ -n "$BASE_MODEL_PATH" ]]; then
  cmd+=(--base_model_path "$BASE_MODEL_PATH")
fi

start_ts=$(date +%s)
"${cmd[@]}" 2>&1 | tee "$OUTPUT_DIR/eval.log"
end_ts=$(date +%s)

echo "eval_elapsed_seconds=$((end_ts - start_ts))" | tee "$OUTPUT_DIR/timing.txt"
echo "[done] summary: $OUTPUT_DIR/summary.json"

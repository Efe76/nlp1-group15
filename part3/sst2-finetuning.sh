#!/bin/bash
#SBATCH --job-name=sst2-lora
#SBATCH --time=02:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --array=0-4%3

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
source .venv/bin/activate

# FOLD="${FOLD:-0}"
FOLD="${SLURM_ARRAY_TASK_ID:-0}"
RANK="${RANK:-8}"
ALPHA="${ALPHA:-16}"
LEARNING_RATE="${LEARNING_RATE:-2e-4}"
EPOCHS="${EPOCHS:-1}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"

MODEL="qwen-0.5b-instruct"
INPUT_PATH="part3/data/cross_validation_sets.pkl"

RUN_NAME="r${RANK}_a${ALPHA}_lr${LEARNING_RATE}_e${EPOCHS}_bs${TRAIN_BATCH_SIZE}"
RUN_DIR="part3/predictions/fine-tuning/${RUN_NAME}"

echo "Training | fold ${FOLD} | ${RUN_NAME}"

time python part3/utils/sst2_finetuning.py \
  --fold "${FOLD}" \
  --model_name "${MODEL}" \
  --input_path "${INPUT_PATH}" \
  --output_dir "${RUN_DIR}" \
  --use_bf16 \
  --r "${RANK}" \
  --lora_alpha "${ALPHA}" \
# --target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj
  --learning_rate "${LEARNING_RATE}" \
  --num_train_epochs "${EPOCHS}" \
  --per_device_train_batch_size "${TRAIN_BATCH_SIZE}" \
  --per_device_eval_batch_size 16

echo "Evaluation | fold ${FOLD} | ${RUN_NAME}"

python part3/utils/sst2_generate.py \
  --fold "${FOLD}" \
  --model_name "${MODEL}-ft-lora" \
  --instruction_type 0-shot \
  --instruction tutorial \
  --framing label \
  --decoding greedy \
  --input_path "${INPUT_PATH}" \
  --adapter_path "${RUN_DIR}" \
  --output_path "${RUN_DIR}" \
  --batch_size 16

echo "Predictions stored in ${RUN_DIR}"

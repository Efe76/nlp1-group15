#!/bin/bash
#SBATCH --time=01:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

# Out-of-domain evaluation: SST-2-trained models tested on TweetEval (binary, test split).
#   (1) base Qwen 0-shot          -> reference: how much does domain shift hurt without fine-tuning?
#   (2) SST-2 LoRA adapters (5 folds) -> compare with their in-domain metrics_per_fold.csv
# Same prompt/framing/decoding as the in-domain SST-2 evaluation (sst2-finetuning.sh).
# Build the data first:  python part3/utils/make_tweeteval_sets.py

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
source .venv/bin/activate

MODEL="qwen-0.5b-instruct"
INPUT_PATH="part3/data/tweeteval_sets_test.pkl"
RUN_NAME="${RUN_NAME:-r32_a64_lr2e-4_e1_bs16}"
ADAPTER_PATH="part3/predictions/fine-tuning/cross/${RUN_NAME}"
OUT_BASE="part3/predictions/ood/tweeteval/base-0-shot"
OUT_FT="part3/predictions/ood/tweeteval/${RUN_NAME}"
mkdir -p "${OUT_BASE}" "${OUT_FT}"

COMMON=(--instruction_type 0-shot --instruction tutorial --framing label --decoding greedy
        --input_path "${INPUT_PATH}" --batch_size 16)

echo "OOD | base ${MODEL} 0-shot"
python part3/utils/sst2_generate.py --fold 0 --model_name "${MODEL}" \
  --output_path "${OUT_BASE}" "${COMMON[@]}"

echo "OOD | LoRA ${RUN_NAME}, all 5 fold adapters"
python part3/utils/sst2_generate.py --model_name "${MODEL}-ft-lora" \
  --adapter_path "${ADAPTER_PATH}" --output_path "${OUT_FT}" "${COMMON[@]}"

echo "Predictions stored in ${OUT_BASE} and ${OUT_FT}"

#!/bin/bash
#SBATCH --time=03:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1

# Paraphrase robustness on SST-2 (fold-0 validation):
#   1. DIPPER paraphrases the same sampled sentences at several lexical-diversity levels
#      (label is assumed preserved -> check a sample by hand).
#   2. Base Qwen 0-shot and the SST-2 LoRA adapter (fold 0) classify the originals and every level,
#      with the same prompt/framing/decoding as the in-domain SST-2 evaluation.
# Compare accuracy and prediction consistency (original vs paraphrase) across levels.
#
# Submit from the repo root:   sbatch part3/sst2-paraphrase-sweep.sh
# Override settings, e.g.:     LEX_LEVELS="20 60" NUM_PER_CLASS=50 sbatch part3/sst2-paraphrase-sweep.sh

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
source .venv/bin/activate

# DIPPER (T5-XXL) is ~45 GB: keep the HF cache out of your home quota.
export HF_HOME="${HF_HOME:-/scratch-shared/${USER}/hf_cache}"
export NLTK_DATA="${NLTK_DATA:-/scratch-shared/${USER}/nltk_data}"
mkdir -p "${HF_HOME}" "${NLTK_DATA}"
python -c "import nltk; nltk.download('punkt_tab', download_dir='${NLTK_DATA}', quiet=True)"

FOLD=0
LEX_LEVELS="${LEX_LEVELS:-20 40 60 80}"
ORDER_DIVERSITY="${ORDER_DIVERSITY:-20}"
NUM_PER_CLASS="${NUM_PER_CLASS:-100}"
MIN_WORDS="${MIN_WORDS:-8}"

MODEL="qwen-0.5b-instruct"
RUN_NAME="${RUN_NAME:-r32_a64_lr2e-4_e1_bs16}"
ADAPTER_PATH="part3/predictions/fine-tuning/cross/${RUN_NAME}"
INPUT_PATH="part3/data/cross_validation_sets.pkl"
PARA_DIR="part3/data/paraphrases/DipperParaphraser"
PRED_DIR="part3/predictions/paraphrases"

# ---- 1. Paraphrase (skipped for levels that already exist, so a re-run only re-evaluates) ----
TODO=()
for LEX in ${LEX_LEVELS}; do
  [ -f "${PARA_DIR}/lex${LEX}_order${ORDER_DIVERSITY}/${FOLD}/metadata.json" ] || TODO+=("${LEX}")
done

if [ "${#TODO[@]}" -gt 0 ]; then
  echo "Paraphrasing | levels: ${TODO[*]} | order=${ORDER_DIVERSITY} | ${NUM_PER_CLASS}/class | min_words=${MIN_WORDS}"
  huggingface-cli download kalpeshk2011/dipper-paraphraser-xxl --max-workers 1
  time python part3/utils/paraphrase.py \
    --paraphrase_model DipperParaphraser \
    --fold "${FOLD}" \
    --input_path "${INPUT_PATH}" \
    --output_path part3/data/paraphrases \
    --lex_diversity "${TODO[@]}" \
    --order_diversity "${ORDER_DIVERSITY}" \
    --num_samples_per_class "${NUM_PER_CLASS}" \
    --min_words "${MIN_WORDS}" \
    --per_level_dirs
else
  echo "All paraphrase levels already exist, skipping paraphrasing"
fi

# ---- 2. Classify originals + each level with base 0-shot and the LoRA adapter ----
# sst2_generate.py reads the fold from the folder name (.../<condition>/<fold>/paraphrases_for_generation.pkl).
COMMON=(--instruction_type 0-shot --instruction tutorial --framing label --decoding greedy --batch_size 16)

CONDITIONS="original"
for LEX in ${LEX_LEVELS}; do CONDITIONS+=" lex${LEX}_order${ORDER_DIVERSITY}"; done

for COND in ${CONDITIONS}; do
  INPUT="${PARA_DIR}/${COND}/${FOLD}/paraphrases_for_generation.pkl"
  OUT_BASE="${PRED_DIR}/${COND}/base-0-shot"
  OUT_FT="${PRED_DIR}/${COND}/${RUN_NAME}"
  mkdir -p "${OUT_BASE}" "${OUT_FT}"

  echo "Evaluating ${COND} | base 0-shot"
  python part3/utils/sst2_generate.py --model_name "${MODEL}" \
    --input_path "${INPUT}" --output_path "${OUT_BASE}" "${COMMON[@]}"

  echo "Evaluating ${COND} | LoRA ${RUN_NAME} (fold ${FOLD})"
  python part3/utils/sst2_generate.py --model_name "${MODEL}-ft-lora" --adapter_path "${ADAPTER_PATH}" \
    --input_path "${INPUT}" --output_path "${OUT_FT}" "${COMMON[@]}"
done

echo "Paraphrases in ${PARA_DIR}, predictions in ${PRED_DIR}/<condition>/<model>/"

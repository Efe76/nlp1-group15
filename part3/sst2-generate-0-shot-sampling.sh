#!/bin/bash
#SBATCH --time=04:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

date '+[%H:%M:%S-%d/%m/%y]'

#Change the directories to correspond to the ones you have saved the project and data
PROJECT_HOME=${HOME}/nlp1 
INSTRUCTION_TYPE="0-shot"
MODEL_NAME="qwen-0.5b-instruct"
FRAMING="mcq"
INPUT_ID_PATH="part3/data/cross_validation_sets.pkl"

echo "Activating environment"
#Add the path to the virtual environment you have created
source ${HOME}/nlp1-group15/.venv/bin/activate

run () {  # $1 = temperature, $2 = top_p, $3 = seed
  OUTPUT_ID_PATH="part3/predictions/sampling/T$1_p$2_seed$3"
  if [ -f "${OUTPUT_ID_PATH}/${MODEL_NAME}_${INSTRUCTION_TYPE}_4.json" ]; then echo "skip ${OUTPUT_ID_PATH} (done)"; return; fi
  echo "running ${OUTPUT_ID_PATH}"
  python3 part3/utils/sst2_generate.py \
    --instruction_type "${INSTRUCTION_TYPE}" \
    --model_name "${MODEL_NAME}" \
    --input_path "${INPUT_ID_PATH}" \
    --output_path "${OUTPUT_ID_PATH}" \
    --framing "${FRAMING}" \
    --decoding sample \
    --temperature $1 \
    --top_p $2 \
    --seed $3
}

echo "Executing python script"
# sampling parameters (greedy reference = predictions/framing/mcq from 1b)
for SEED in 0 1 2; do
  for T in 0.3 0.7 1.0 1.5; do
    run ${T} 1.0 ${SEED}
  done
  run 1.0 0.9 ${SEED}
done

date '+[%H:%M:%S-%d/%m/%y]'

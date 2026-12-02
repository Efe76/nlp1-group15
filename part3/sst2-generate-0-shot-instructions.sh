#!/bin/bash
#SBATCH --time=01:30:00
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

echo "Executing python script"
# one run per instruction wording
for INSTRUCTION in tutorial minimal detailed; do
  OUTPUT_ID_PATH="part3/predictions/instruction/${INSTRUCTION}"
  if [ -f "${OUTPUT_ID_PATH}/${MODEL_NAME}_${INSTRUCTION_TYPE}_4.json" ]; then echo "skip ${OUTPUT_ID_PATH} (done)"; continue; fi
  echo "instruction: ${INSTRUCTION}"
  python3 part3/utils/sst2_generate.py \
    --instruction_type "${INSTRUCTION_TYPE}" \
    --model_name "${MODEL_NAME}" \
    --input_path "${INPUT_ID_PATH}" \
    --output_path "${OUTPUT_ID_PATH}" \
    --framing "${FRAMING}" \
    --instruction "${INSTRUCTION}"
done

date '+[%H:%M:%S-%d/%m/%y]'

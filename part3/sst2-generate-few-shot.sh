#!/bin/bash
#SBATCH --time=08:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

date '+[%H:%M:%S-%d/%m/%y]'

#Change the directories to correspond to the ones you have saved the project and data
PROJECT_HOME=${HOME}/nlp1 
INSTRUCTION_TYPE="few-shot"
MODEL_NAME="qwen-0.5b-instruct"
FRAMING="mcq"
INPUT_ID_PATH="part3/data/cross_validation_sets.pkl"

echo "Activating environment"
#Add the path to the virtual environment you have created
source ${HOME}/nlp1-group15/.venv/bin/activate

run () {
  OUTPUT_ID_PATH=$1; shift
  if [ -f "${OUTPUT_ID_PATH}/${MODEL_NAME}_${INSTRUCTION_TYPE}_4.json" ]; then echo "skip ${OUTPUT_ID_PATH} (done)"; return; fi
  echo "running ${OUTPUT_ID_PATH}"
  python3 part3/utils/sst2_generate.py \
    --instruction_type "${INSTRUCTION_TYPE}" \
    --model_name "${MODEL_NAME}" \
    --input_path "${INPUT_ID_PATH}" \
    --output_path "${OUTPUT_ID_PATH}" \
    --framing "${FRAMING}" \
    "$@"
}

echo "Executing python script"
#  number (k per class) x choice (seed) of the examples, tutorial order (neg_first)
for K in 1 2 4; do
  for SEED in 0 1 2; do
    run "part3/predictions/few-shot/neg_first/k${K}_seed${SEED}" --num_examples_per_class ${K} --seed ${SEED}
  done
done

# order of the same examples (k=2); neg_first is already few-shot/neg_first/k2_seed${SEED}
for ORDER in pos_first shuffled; do
  for SEED in 0 1 2; do
    run "part3/predictions/few-shot/${ORDER}/k2_seed${SEED}" --num_examples_per_class 2 --seed ${SEED} --order ${ORDER}
  done
done

date '+[%H:%M:%S-%d/%m/%y]'

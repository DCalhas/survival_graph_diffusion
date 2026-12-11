#!/bin/bash
#SBATCH --job-name=weibullnll
#SBATCH --nodelist=ana
#SBATCH --partition=frida
#SBATCH --time=10:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=80G   # or the local equivalent
#SBATCH --output=slurm-%j.out

#sbatch job.sh PPMI Geneformer ON 40 16 False l1

set -euo pipefail

DATASET="${1:-PPMI}"
MODEL="${2:-Geneformer}"
STATEMEDICATION="${3:-ON}"
EPOCHS="${4:-40}"
BATCHSIZE="${5:-16}"
SPECTRALOPTIM="${6:-False}"
NORMREG="${7:-l1}"

source /shared/home/david.calhas/ppmi_diferre/venv/bin/activate

args=(
  --dataset "$DATASET"
  --model "$MODEL"
  --write_dataset
  --epochs "$EPOCHS"
  --batch_size "$BATCHSIZE"
  --norm_reg "$NORMREG"
  --state_medication "$STATEMEDICATION"
  --device cuda:0
)

case "${SPECTRALOPTIM,,}" in
  true|1|yes|y|on) args+=( --spectral_optim ) ;;
esac

PYTHONUNBUFFERED=1 /shared/home/david.calhas/ppmi_diferre/venv/bin/python script.py "${args[@]}" |& tee "dataset_${DATASET}_statemedication_${STATEMEDICATION}_model_${MODEL}_epochs_${EPOCHS}_batchsize_${BATCHSIZE}_lpnorm_${NORMREG}_spectral_${SPECTRALOPTIM}.txt"
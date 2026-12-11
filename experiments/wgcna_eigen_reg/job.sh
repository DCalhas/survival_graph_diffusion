#!/bin/bash
#SBATCH --job-name=eigen_progression
#SBATCH --nodelist=ixh
#SBATCH --partition=frida
#SBATCH --time=18:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=80G   # or the local equivalent
#SBATCH --output=slurm-%j.out

#sbatch job.sh PPMI Geneformer ON 16 10 False l1 2.0 2 2

set -euo pipefail

DATASET="${1:-PPMI}"
MODEL="${2:-Geneformer}"
STATEMEDICATION="${3:-ON}"
BATCHSIZE="${4:-16}"
EPOCHS="${5:-10}"
SPECTRALOPTIM="${6:-False}"
NORMREG="${7:-l1}"
GAMMA="${8:-2.0}"
MINEVENTS="${9:-2}"
MINTRANSITIONS="${10:-2}"

source /shared/home/david.calhas/ppmi_diferre/venv/bin/activate

args=(
  --dataset "$DATASET"
  --model "$MODEL"
  --write_dataset
  --epochs "$EPOCHS"
  --batch_size "$BATCHSIZE"
  --norm_reg "$NORMREG"
  --focal_gamma "$GAMMA"
  --min_events "$MINEVENTS"
  --min_transitions "$MINTRANSITIONS"
  --state_medication "$STATEMEDICATION"
  --device cuda:0
)

case "${SPECTRALOPTIM,,}" in
  true|1|yes|y|on) args+=( --spectral_optim ) ;;
esac

PYTHONUNBUFFERED=1 /shared/home/david.calhas/ppmi_diferre/venv/bin/python eigen_risks.py "${args[@]}" |& tee "dataset_${DATASET}_statemedication_${STATEMEDICATION}_model_${MODEL}_batchsize_${BATCHSIZE}_epochs_${EPOCHS}_minevents_${MINEVENTS}_mintransitions_${MINTRANSITIONS}_gamma_${GAMMA}_lpnorm_${NORMREG}_spectral_${SPECTRALOPTIM}.txt"

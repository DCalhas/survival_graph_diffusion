#!/bin/bash
#SBATCH --job-name=aftnll
#SBATCH --nodelist=ana
#SBATCH --partition=frida
#SBATCH --time=10:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=80G   # or the local equivalent
#SBATCH --output=slurm-%j.out

#sbatch job.sh PPMI exponential LSTM 2 l1 ON False 5 100 8 4 0.0 8 cuda:0 True ./ 2

set -euo pipefail

DATASET="${1:-PPMI}"
DIST="${2:-exponential}"
ENCODER="${3:-LSTM}"
TRANSITION="${4:-2}"
NORMREG="${5:-l1}"
STATEMEDICATION="${6:-ON}"
SPECTRALOPTIM="${7:-False}"
FOLDS="${8:-5}"
EPOCHS="${9:-100}"
BATCHSIZE="${10:-8}"
MINEVENTS="${11:-4}"
GAMMA="${12:-0.0}"
HIDDENDIM="${13:-8}"
DEVICE="${14:-cuda:0}"
SAVE="${15:-False}"
SAVEPATH="${16:-./}"
SEED="${17:-2}"

source /shared/home/david.calhas/ppmi_diferre/venv/bin/activate

args=(
  --dataset "$DATASET"
  --loss "$DIST"
  --encoder "$ENCODER"
  --i_transition "$TRANSITION"
  --norm_reg "$NORMREG"
  --state_medication "$STATEMEDICATION"
  --folds "$FOLDS"
  --epochs "$EPOCHS"
  --batch_size "$BATCHSIZE"
  --min_batch_events "$MINEVENTS"
  --gamma "$GAMMA"
  --hidden_dim "$HIDDENDIM"
  --device "$DEVICE"
  --save_path "$SAVEPATH"
  --seed "$SEED"
)

case "${SPECTRALOPTIM,,}" in
  true|1|yes|y|on) args+=( --spectral_optim ) ;;
esac

case "${SAVE,,}" in
  true|1|yes|y|on) args+=( --save ) ;;
esac


#python script.py
PYTHONUNBUFFERED=1 /shared/home/david.calhas/ppmi_diferre/venv/bin/python script.py "${args[@]}" |& tee "dataset_${DATASET}_loss_${DIST}_encoder_${ENCODER}_transition_${TRANSITION}_gamma_${GAMMA}_hiddendim_${HIDDENDIM}_statemedication_${STATEMEDICATION}_epochs_${EPOCHS}_batchsize_${BATCHSIZE}_minbatchevents_${MINEVENTS}_lpnorm_${NORMREG}_spectral_${SPECTRALOPTIM}_seed_${SEED}.txt"
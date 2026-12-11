#!/bin/bash
#SBATCH --job-name=twinemb
#SBATCH --partition=frida
#SBATCH --exclude=ixb[1-8],apl
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=slurm-%j.out

#BrainIAC (checkpoint, repository src/, MONAI 1.3.2) and MedSigLIP (HF cache) are third party, passed as paths
#sbatch job.sh adni brainiac ../twin_pet_mni/landmark_iids_adni.txt ./

set -euo pipefail

DATASET="${1:-adni}"
ENCODER="${2:-brainiac}"
LIST="${3:-../twin_pet_mni/landmark_iids_${DATASET}.txt}"
SAVEPATH="${4:-./}"
MODELS="${5:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/cache/models}"
MNIDIR="${6:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/cache/hazard/mni}"

if [ "$DATASET" == "adni" ]; then
  SUVRDIR="${7:-/shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/hazard/suvr_mni2mm}"
else
  SUVRDIR="${7:-/shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/nacc/scan_pet_proc/suvr_mni2mm}"
fi

export SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-4}

args=(
  --dataset "$DATASET"
  --encoder "$ENCODER"
  --suvr_dir "$SUVRDIR"
  --atlas "$MNIDIR/atlas2mm.npz"
  --list "$LIST"
  --brainiac_ckpt "$MODELS/BrainIAC.ckpt"
  --brainiac_src "$MODELS/BrainIAC/src"
  --monai_path "$MODELS/pylib"
  --medsiglip "google/medsiglip-448"
  --save_path "$SAVEPATH"
)

PYTHONUNBUFFERED=1 /shared/home/david.calhas/ppmi_diferre/venv/bin/python script.py "${args[@]}" |& tee "emb_${DATASET}_${ENCODER}.txt"

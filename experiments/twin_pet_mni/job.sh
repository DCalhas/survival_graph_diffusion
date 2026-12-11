#!/bin/bash
#SBATCH --job-name=twinpet
#SBATCH --partition=dev,frida
#SBATCH --exclude=ixb[1-8]
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=slurm-%A_%a.out

#one part of the images per array task (array size = number of parts), stages in order: index, atlas, static, template, template_mean (adni), pib_template (nacc), mni
#sbatch --array=0-19 job.sh adni mni 20 landmark_iids_adni.txt ./
#sbatch job.sh nacc index 1

set -euo pipefail

DATASET="${1:-adni}"
STAGE="${2:-mni}"
NPARTS="${3:-1}"
ONLY="${4:-}"
SAVEPATH="${5:-./}"
MNIDIR="${6:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/cache/hazard/mni}"
PREMRI="${7:-/shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/pre_mri}"

if [ "$DATASET" == "adni" ]; then
  DATADIR="${8:-/shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/hazard}"
  OUTDIR="${9:-$DATADIR}"
  INDEX="$SAVEPATH/pet_index.csv"
  FAST=0
else
  DATADIR="${8:-/shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/nacc}"
  OUTDIR="${9:-$DATADIR/scan_pet_proc}"
  INDEX="$SAVEPATH/nacc_pet_index.csv"
  FAST=1
fi

export OMP_NUM_THREADS=4 SLURM_TMPDIR=${SLURM_TMPDIR:-/tmp}

PART="${SLURM_ARRAY_TASK_ID:-0}"

args=(
  --dataset "$DATASET"
  --stage "$STAGE"
  --data_dir "$DATADIR"
  --qc_csv "$DATADIR/investigator_scan_clariti_pet_csv_nacc75/investigator_scan_clariti_petqc_nacc75.csv"
  --image_index "$INDEX"
  --out_dir "$OUTDIR"
  --mni_dir "$MNIDIR"
  --pre_mri "$PREMRI"
  --fast "$FAST"
  --part "$PART"
  --nparts "$NPARTS"
  --save_path "$SAVEPATH"
)
if [ -n "$ONLY" ]; then
  args+=(--only "$ONLY")
fi

PYTHONUNBUFFERED=1 /shared/home/david.calhas/ppmi_diferre/venv/bin/python script.py "${args[@]}" |& tee "${DATASET}_${STAGE}_part_${PART}.txt"

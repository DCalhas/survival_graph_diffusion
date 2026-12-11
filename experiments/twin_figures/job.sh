#!/bin/bash
#SBATCH --job-name=twinfigs
#SBATCH --partition=dev,frida
#SBATCH --exclude=ixb[1-8]
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=slurm-%j.out

#sbatch job.sh ../twin_cohort ../twin_cv ../twin_nacc <atlas2mm.npz> ADNI ./

set -euo pipefail

COHORTPATH="${1:-../twin_cohort}"
CVPATH="${2:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/hazard/ratemap_cv_feat}"
NACCPATH="${3:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/hazard/ratemap_nacc_feat}"
ATLAS="${4:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/cache/hazard/mni/atlas2mm.npz}"
COHORTS="${5:-ADNI}"
SAVEPATH="${6:-./}"

export OMP_NUM_THREADS=8

args=(
  --cohort "$COHORTPATH"
  --cv "$CVPATH"
  --nacc "$NACCPATH"
  --atlas "$ATLAS"
  --profile_cohorts "$COHORTS"
  --save_path "$SAVEPATH"
)

PYTHONUNBUFFERED=1 /shared/home/david.calhas/ppmi_diferre/venv/bin/python script.py "${args[@]}" |& tee "twin_figures_cohorts_${COHORTS//,/_}.txt"

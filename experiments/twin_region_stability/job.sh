#!/bin/bash
#SBATCH --job-name=twinstab
#SBATCH --partition=dev,frida
#SBATCH --exclude=ixb[1-8]
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=slurm-%j.out

#sbatch job.sh ../twin_cohort ../twin_cv ../twin_nacc ./

set -euo pipefail

COHORTPATH="${1:-../twin_cohort}"
CVPATH="${2:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/hazard/ratemap_cv_feat}"
NACCPATH="${3:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/hazard/ratemap_nacc_feat}"
SAVEPATH="${4:-./}"

args=(
  --cohort "$COHORTPATH"
  --cv "$CVPATH"
  --nacc "$NACCPATH"
  --save_path "$SAVEPATH"
)

PYTHONUNBUFFERED=1 /shared/home/david.calhas/ppmi_diferre/venv/bin/python script.py "${args[@]}" |& tee "twin_region_stability.txt"

#!/bin/bash
#SBATCH --job-name=twinplasma
#SBATCH --partition=dev,frida
#SBATCH --exclude=ixb[1-8]
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=slurm-%j.out

#rm_pet, rm_plasma and rm_plasma_geig / _gfull / _gfullw come from experiments/twin_cv and twin_nacc (all fitted in the same folder)
#sbatch job.sh ../twin_cohort ../twin_cv_plasma ../twin_nacc_plasma ./

set -euo pipefail

COHORTPATH="${1:-../twin_cohort}"
CVPATH="${2:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/hazard/ratemap_cv_g18}"
NACCPATH="${3:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/hazard/ratemap_nacc_g18}"
SAVEPATH="${4:-./}"

export OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=1

args=(
  --cohort "$COHORTPATH"
  --cv "$CVPATH"
  --nacc "$NACCPATH"
  --save_path "$SAVEPATH"
)

PYTHONUNBUFFERED=1 /shared/home/david.calhas/ppmi_diferre/venv/bin/python script.py "${args[@]}" |& tee "plasma_rates.txt"

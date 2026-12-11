#!/bin/bash
#SBATCH --job-name=twinlgraph
#SBATCH --partition=dev,frida
#SBATCH --exclude=ixb[1-8]
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=slurm-%j.out

#rm_<enc> and rm_<enc>_geig / _gfull / _gfullw (enc in brainiac, medsiglip) come from experiments/twin_cv and twin_nacc, rm_pet is the table reference
#sbatch job.sh ../twin_cohort ../twin_cv_lgraph ../twin_nacc_lgraph ../twin_cv ../twin_nacc ./

set -euo pipefail

COHORTPATH="${1:-../twin_cohort}"
CVPATH="${2:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/hazard/ratemap_cv_g17}"
NACCPATH="${3:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/hazard/ratemap_nacc_g17}"
REFCV="${4:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/hazard/ratemap_cv_feat}"
REFNACC="${5:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/hazard/ratemap_nacc_feat}"
SAVEPATH="${6:-./}"

export OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=1

args=(
  --cohort "$COHORTPATH"
  --cv "$CVPATH"
  --nacc "$NACCPATH"
  --ref_cv "$REFCV"
  --ref_nacc "$REFNACC"
  --save_path "$SAVEPATH"
)

PYTHONUNBUFFERED=1 /shared/home/david.calhas/ppmi_diferre/venv/bin/python script.py "${args[@]}" |& tee "learned_graphs.txt"

#!/bin/bash
#SBATCH --job-name=twintraj
#SBATCH --partition=dev,frida
#SBATCH --exclude=ixb[1-8]
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=slurm-%j.out

#rm_pet_traj and rm_pet_re come from experiments/twin_cv and twin_nacc (--arms rm_pet_traj / rm_pet_re), rm_pet is the reference
#sbatch job.sh ../twin_cohort ../twin_cv ../twin_nacc ../twin_cv_traj ../twin_nacc_traj ../twin_cv_re ../twin_nacc_re ./

set -euo pipefail

COHORTPATH="${1:-../twin_cohort}"
REFCV="${2:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/hazard/ratemap_cv_feat}"
REFNACC="${3:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/hazard/ratemap_nacc_feat}"
TRAJCV="${4:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/hazard/ratemap_cv_traj}"
TRAJNACC="${5:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/hazard/ratemap_nacc_traj}"
RECV="${6:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/hazard/ratemap_cv_re}"
RENACC="${7:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/hazard/ratemap_nacc_re}"
SAVEPATH="${8:-./}"

export OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=1

args=(
  --cohort "$COHORTPATH"
  --ref_cv "$REFCV"
  --ref_nacc "$REFNACC"
  --traj_cv "$TRAJCV"
  --traj_nacc "$TRAJNACC"
  --re_cv "$RECV"
  --re_nacc "$RENACC"
  --save_path "$SAVEPATH"
)

PYTHONUNBUFFERED=1 /shared/home/david.calhas/ppmi_diferre/venv/bin/python script.py "${args[@]}" |& tee "trajectory_only.txt"

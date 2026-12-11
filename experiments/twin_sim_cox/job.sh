#!/bin/bash
#SBATCH --job-name=twinsimcox
#SBATCH --partition=dev,frida
#SBATCH --exclude=axa,ixb[1-8]
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=slurm-%j.out

#ADNI, one (seed, fold) per array task
#sbatch --array=0-24%5 job.sh adni ../twin_cohort ../twin_cv ../twin_nacc ./
#NACC (all-ADNI fit)
#sbatch job.sh nacc ../twin_cohort ../twin_cv ../twin_nacc ./
#summary once every fold and NACC are done
#sbatch job.sh summary ../twin_cohort ../twin_cv ../twin_nacc ./

set -euo pipefail

MODE="${1:-summary}"
COHORTPATH="${2:-../twin_cohort}"
CVPATH="${3:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/hazard/ratemap_cv_feat}"
NACCPATH="${4:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/hazard/ratemap_nacc_feat}"
SAVEPATH="${5:-./}"
BOOT="${6:-1000}"

export OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=1 SLURM_CPUS_PER_TASK=4
PY=/shared/home/david.calhas/ppmi_diferre/venv/bin/python

if [ "$MODE" = "summary" ]; then
  args=(
    --cohort "$COHORTPATH"
    --sim "$SAVEPATH"
    --cv "$CVPATH"
    --nacc "$NACCPATH"
    --boot "$BOOT"
    --save_path "$SAVEPATH"
  )
  PYTHONUNBUFFERED=1 $PY summary.py "${args[@]}" |& tee "sim_cox_summary_boot_${BOOT}.txt"
  exit 0
fi

SEED=1
FOLD=0
if [ "$MODE" = "adni" ]; then
  SEED=$((SLURM_ARRAY_TASK_ID / 5 + 1))
  FOLD=$((SLURM_ARRAY_TASK_ID % 5))
fi

args=(
  --cohort "$COHORTPATH"
  --data "$MODE"
  --seed "$SEED"
  --fold "$FOLD"
  --cv "$CVPATH"
  --nacc "$NACCPATH"
  --save_path "$SAVEPATH"
)

PYTHONUNBUFFERED=1 $PY script.py "${args[@]}" |& tee "sim_cox_${MODE}_seed_${SEED}_fold_${FOLD}.txt"

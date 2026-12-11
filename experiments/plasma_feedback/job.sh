#!/bin/bash
#SBATCH --job-name=plasmafb
#SBATCH --partition=dev,frida
#SBATCH --exclude=ixb[1-8]
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --array=0-4%4
#SBATCH --output=slurm-%A_%a.out

#one fold per array task, then the aggregation
#sbatch job.sh ../twin_cohort ../twin_cv dopri5 150 ./
#sbatch --array=0 job.sh ../twin_cohort ../twin_cv aggregate

set -euo pipefail

COHORTPATH="${1:-../twin_cohort}"
CVPATH="${2:-../twin_cv}"
METHOD="${3:-dopri5}"
EPOCHS="${4:-150}"
SAVEPATH="${5:-./}"
PLASMA="${6:-/shared/home/david.calhas/ppmi_diferre/medication/data_extra/csv/UPENN_PLASMA_FUJIREBIO_QUANTERIX.csv}"
UCBTAU="${7:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/cache/raw/UCBERKELEY_TAU_6MM.csv.gz}"
MAXSTEPS="${8:-3000}"

PY=/shared/home/david.calhas/ppmi_diferre/venv/bin/python

if [ "$METHOD" = "aggregate" ]; then
  PYTHONUNBUFFERED=1 $PY aggregate.py --save_path "$SAVEPATH" |& tee "plasma_feedback_aggregate.txt"
  exit 0
fi

args=(
  --cohort "$COHORTPATH/regional_adni.pt"
  --cv "$CVPATH"
  --plasma_csv "$PLASMA"
  --ucb_tau "$UCBTAU"
  --fold "$SLURM_ARRAY_TASK_ID"
  --method "$METHOD"
  --epochs "$EPOCHS"
  --max_steps "$MAXSTEPS"
  --save_path "$SAVEPATH"
)

PYTHONUNBUFFERED=1 $PY script.py "${args[@]}" |& tee "plasma_feedback_fold_${SLURM_ARRAY_TASK_ID}_method_${METHOD}.txt"

#!/bin/bash
#SBATCH --job-name=twincohort
#SBATCH --partition=dev,frida
#SBATCH --exclude=ixb[1-8]
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=slurm-%j.out

#sbatch job.sh <adni_raw_dir> <nacc_dir> <graph_dk68.npz> <plasma_csv> dementia ./

set -euo pipefail

RAWDIR="${1:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/cache/raw}"
NACCDIR="${2:-/shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/nacc}"
GRAPH="${3:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/cache/graph_dk68.npz}"
PLASMA="${4:-/shared/home/david.calhas/ppmi_diferre/medication/data_extra/csv/UPENN_PLASMA_FUJIREBIO_QUANTERIX.csv}"
OUTCOME="${5:-dementia}"
SAVEPATH="${6:-./}"

args=(
  --raw_dir "$RAWDIR"
  --nacc_dir "$NACCDIR"
  --graph "$GRAPH"
  --plasma_csv "$PLASMA"
  --outcome "$OUTCOME"
  --save_path "$SAVEPATH"
)

PYTHONUNBUFFERED=1 /shared/home/david.calhas/ppmi_diferre/venv/bin/python script.py "${args[@]}" |& tee "twin_cohort_outcome_${OUTCOME}.txt"

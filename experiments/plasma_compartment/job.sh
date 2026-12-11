#!/bin/bash
#SBATCH --job-name=plasmacomp
#SBATCH --partition=dev,frida
#SBATCH --exclude=ixb[1-8]
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --output=slurm-%j.out

#sbatch job.sh ../twin_cohort ../twin_cv <plasma_csv> <ucb_tau_csv.gz> 1 ./

set -euo pipefail

COHORTPATH="${1:-../twin_cohort}"
CVPATH="${2:-../twin_cv}"
PLASMA="${3:-/shared/home/david.calhas/ppmi_diferre/medication/data_extra/csv/UPENN_PLASMA_FUJIREBIO_QUANTERIX.csv}"
UCBTAU="${4:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/cache/raw/UCBERKELEY_TAU_6MM.csv.gz}"
SEED="${5:-1}"
SAVEPATH="${6:-./}"

args=(
  --cohort "$COHORTPATH/regional_adni.pt"
  --cv "$CVPATH"
  --plasma_csv "$PLASMA"
  --ucb_tau "$UCBTAU"
  --seed "$SEED"
  --save_path "$SAVEPATH"
)

PYTHONUNBUFFERED=1 /shared/home/david.calhas/ppmi_diferre/venv/bin/python script.py "${args[@]}" |& tee "plasma_compartment_seed_${SEED}.txt"

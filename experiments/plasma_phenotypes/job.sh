#!/bin/bash
#SBATCH --job-name=plasmapheno
#SBATCH --partition=dev,frida
#SBATCH --exclude=ixb[1-8]
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --output=slurm-%j.out

#sbatch job.sh ../twin_cohort ../twin_cv /shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics/pheno_plasma

set -euo pipefail

COHORTPATH="${1:-../twin_cohort}"
CVPATH="${2:-../twin_cv}"
SAVEPATH="${3:-./}"
PLASMA="${4:-/shared/home/david.calhas/ppmi_diferre/medication/data_extra/csv/UPENN_PLASMA_FUJIREBIO_QUANTERIX.csv}"
UCBTAU="${5:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/cache/raw/UCBERKELEY_TAU_6MM.csv.gz}"
CDR="${6:-/shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/clinical/CDR_28Oct2025.csv}"
DEMOG="${7:-/shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/clinical/PTDEMOG_21Jan2026.csv}"

args=(
  --cohort "$COHORTPATH/regional_adni.pt"
  --cv "$CVPATH"
  --plasma_csv "$PLASMA"
  --ucb_tau "$UCBTAU"
  --cdr_csv "$CDR"
  --demog_csv "$DEMOG"
  --save_path "$SAVEPATH"
)

PYTHONUNBUFFERED=1 /shared/home/david.calhas/ppmi_diferre/venv/bin/python script.py "${args[@]}" |& tee "plasma_phenotypes.txt"

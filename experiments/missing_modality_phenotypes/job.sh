#!/bin/bash
#SBATCH --job-name=mmpheno
#SBATCH --partition=dev,frida
#SBATCH --exclude=ixb[1-8]
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=slurm-%j.out

#sbatch job.sh ../twin_cohort ../twin_cv /shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics/missing_modality

set -euo pipefail

COHORTPATH="${1:-../twin_cohort}"
CVPATH="${2:-../twin_cv}"
SAVEPATH="${3:-./}"
RAWDIR="${4:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/cache/raw}"
PLASMA="${5:-/shared/home/david.calhas/ppmi_diferre/medication/data_extra/csv/UPENN_PLASMA_FUJIREBIO_QUANTERIX.csv}"
CSF="${6:-/shared/home/david.calhas/ppmi_diferre/medication/data_extra/csv/UPENNBIOMK_ROCHE_ELECSYS.csv}"

args=(
  --cohort "$COHORTPATH/regional_adni.pt"
  --cv "$CVPATH"
  --raw_dir "$RAWDIR"
  --plasma_csv "$PLASMA"
  --csf_csv "$CSF"
  --save_path "$SAVEPATH"
)

PYTHONUNBUFFERED=1 /shared/home/david.calhas/ppmi_diferre/venv/bin/python script.py "${args[@]}" |& tee "missing_modality_phenotypes.txt"

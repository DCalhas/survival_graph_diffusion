#!/bin/bash
#SBATCH --job-name=twinpheno
#SBATCH --partition=dev,frida
#SBATCH --exclude=ixb[1-8]
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --output=slurm-%j.out

#sbatch job.sh ../twin_cohort ../twin_cv dopri5 /shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics/pheno

set -euo pipefail

COHORTPATH="${1:-../twin_cohort}"
CVPATH="${2:-../twin_cv}"
METHOD="${3:-dopri5}"
SAVEPATH="${4:-./}"

args=(
  --cohort "$COHORTPATH/regional_adni.pt"
  --cv "$CVPATH"
  --method "$METHOD"
  --save_path "$SAVEPATH"
)

PYTHONUNBUFFERED=1 /shared/home/david.calhas/ppmi_diferre/venv/bin/python script.py "${args[@]}" |& tee "twin_phenotypes_method_${METHOD}.txt"

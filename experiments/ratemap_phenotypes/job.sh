#!/bin/bash
#SBATCH --job-name=rmpheno
#SBATCH --partition=dev,frida
#SBATCH --exclude=ixb[1-8]
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=slurm-%j.out

#sbatch job.sh ../twin_cohort ../twin_cv rm_feat_nocdr /shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics/pheno_ratemap

set -euo pipefail

COHORTPATH="${1:-../twin_cohort}"
CVPATH="${2:-../twin_cv}"
ARM="${3:-rm_feat_nocdr}"
SAVEPATH="${4:-./}"

args=(
  --cohort "$COHORTPATH"
  --cv "$CVPATH"
  --arm "$ARM"
  --save_path "$SAVEPATH"
)

PYTHONUNBUFFERED=1 /shared/home/david.calhas/ppmi_diferre/venv/bin/python script.py "${args[@]}" |& tee "ratemap_phenotypes_arm_${ARM}.txt"

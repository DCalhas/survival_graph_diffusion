#!/bin/bash
#SBATCH --job-name=twintable
#SBATCH --partition=dev,frida
#SBATCH --exclude=ixb[1-8]
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=slurm-%j.out

#sbatch job.sh ../twin_cohort ../twin_cv ../twin_nacc 1000 ./

set -euo pipefail

COHORTPATH="${1:-../twin_cohort}"
CVPATH="${2:-../twin_cv}"
NACCPATH="${3:-../twin_nacc}"
BOOT="${4:-1000}"
SAVEPATH="${5:-./}"

args=(
  --cohort "$COHORTPATH"
  --cv "$CVPATH"
  --nacc "$NACCPATH"
  --boot "$BOOT"
  --save_path "$SAVEPATH"
)

PYTHONUNBUFFERED=1 /shared/home/david.calhas/ppmi_diferre/venv/bin/python script.py "${args[@]}" |& tee "twin_table_boot_${BOOT}.txt"

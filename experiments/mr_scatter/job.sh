#!/bin/bash
#SBATCH --job-name=mr_scatter
#SBATCH --partition=dev,frida
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%j.out

#MR scatter figure (AD liability and education -> twin hazard)
#sbatch job.sh /shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics

set -euo pipefail

W="${1:-/shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics}"
OUTCOME="${2:-$W/mr_calib/K10/gwas.logh0_int.glm.linear}"
INSTRUMENTS="${3:-$W/mr_screen}"
OUT="${4:-$W/mr_lancet/mr_scatter_ad_education.png}"

PY=/shared/home/david.calhas/ppmi_diferre/venv/bin/python

$PY script.py --outcome "$OUTCOME" --instruments "$INSTRUMENTS" --out "$OUT"

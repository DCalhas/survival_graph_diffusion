#!/bin/bash
#SBATCH --job-name=mr
#SBATCH --partition=dev,frida
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%j.out

#Two-sample MR of six public exposures onto the twin phenotypes (European outcome GWAS from gwas_plasma and gwas_twin)
#sbatch job.sh /shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics

set -euo pipefail

W="${1:-/shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics}"
OUT="${2:-$W/mr}"
COMBINED="${3:-$W/gwas_plasma_eur}"
PET="${4:-$W/gwas_eur}"

PLINK2="${PLINK2:-/shared/home/david.calhas/ppmi_diferre/genetics/bin/plink2}"
PY=/shared/home/david.calhas/ppmi_diferre/venv/bin/python

args=(
	--panel "$W/panel"
	--keep "$W/panel_eur/eur.keep"
	--sumstats "$W/mr/sumstats"
	--pgs "$W/ref/PGS002280_hmPOS_GRCh37.txt.gz"
	--combined "$COMBINED"
	--pet "$PET"
	--out "$OUT"
	--plink2 "$PLINK2"
)

PYTHONUNBUFFERED=1 $PY script.py "${args[@]}"

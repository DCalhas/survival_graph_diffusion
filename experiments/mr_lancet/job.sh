#!/bin/bash
#SBATCH --job-name=mr_lancet
#SBATCH --partition=dev,frida
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=slurm-%j.out

#Empirical null of the MR outcome GWAS (17 null traits) and MR of 12 modifiable dementia risk factors onto the twin hazard
#sbatch job.sh /shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics

set -euo pipefail

W="${1:-/shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics}"
OUT="${2:-$W/mr_lancet}"
INSTRUMENTS="${3:-$W/mr_screen}"
MMEUR="${4:-$W/gwas_mm_eur}"

PLINK2="${PLINK2:-/shared/home/david.calhas/ppmi_diferre/genetics/bin/plink2}"
PY=/shared/home/david.calhas/ppmi_diferre/venv/bin/python

[ -s "$W/mr/sumstats_sig/FETCH2_DONE" ] || { echo "second batch of exposure files not complete"; exit 1; }
args=(
	--panel "$W/panel"
	--keep "$W/panel_eur/eur.keep"
	--sumstats_sig "$W/mr/sumstats_sig"
	--reference "$W/mr/sumstats/ea_loh2018_b37.tsv.gz"
	--instruments "$INSTRUMENTS"
	--mm "$MMEUR"
	--out "$OUT"
	--plink2 "$PLINK2"
)
PYTHONUNBUFFERED=1 $PY script.py "${args[@]}"

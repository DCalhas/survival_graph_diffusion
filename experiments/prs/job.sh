#!/bin/bash
#SBATCH --job-name=prs
#SBATCH --partition=dev,frida
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%j.out

#AD polygenic score (PGS002280, Bellenguez 2022) on the panel, full and APOE-free, and its association with the twin phenotypes
#sbatch job.sh /shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics

set -euo pipefail

W="${1:-/shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics}"
OUT="${2:-$W/prs}"
GWAS="${3:-$W/gwas}" #folder with the pheno/covar files of the PET-arm GWAS
PGS="${4:-$W/ref/PGS002280_hmPOS_GRCh37.txt.gz}"

PLINK2="${PLINK2:-/shared/home/david.calhas/ppmi_diferre/genetics/bin/plink2}"
PY=/shared/home/david.calhas/ppmi_diferre/venv/bin/python

mkdir -p "$OUT"
$PY build.py --pvar "$W/panel/all.pvar" --pgs "$PGS" --out "$OUT"
for tag in full noapoe; do
	$PLINK2 --pfile "$W/panel/all" --score "$OUT/score_$tag.txt" 1 2 3 header --out "$OUT/$tag" > "$OUT/$tag.plog" 2>&1 \
		|| { echo "SCORE_FAILED $tag"; tail -3 "$OUT/$tag.plog"; exit 1; }
done
$PY script.py --gwas "$GWAS" --scores "$OUT" --out "$OUT/assoc.csv"
echo PRS_DONE

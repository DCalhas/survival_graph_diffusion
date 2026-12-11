#!/bin/bash
#SBATCH --job-name=gwas_summary
#SBATCH --partition=dev,frida
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.out

#Lambda, Manhattan/QQ plots and top hits of the plink2 --glm outputs in a folder (also run by every GWAS job)
#sbatch job.sh /shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics/gwas

set -euo pipefail

DIR="${1:?folder with gwas.<phenotype>.glm.linear}"
OUT="${2:-$DIR}"

/shared/home/david.calhas/ppmi_diferre/venv/bin/python script.py --dir "$DIR" --out "$OUT"

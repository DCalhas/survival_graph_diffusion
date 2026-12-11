#!/bin/bash
#SBATCH --job-name=gwas_twin
#SBATCH --partition=dev,frida
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%j.out

#GWAS of the digital-twin phenotypes (PET arm), all ancestries and genetic Europeans
#sbatch job.sh both /shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics

set -euo pipefail

ANCESTRY="${1:-both}" #all | eur | both
W="${2:-/shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics}"
OUT="${3:-$W}" #writes $OUT/gwas and $OUT/gwas_eur
PHENO="${4:-$W/pheno/twin_pheno_rid.tsv}"
FEAT="${5:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/cache/hazard/feat_landmark_adni.csv}"
EXTRACT="${6:-}" #optional variant list, restricts the association tests to these variants

PLINK2="${PLINK2:-/shared/home/david.calhas/ppmi_diferre/genetics/bin/plink2}"
PY=/shared/home/david.calhas/ppmi_diferre/venv/bin/python
PANEL=$W/panel
EUR=$W/panel_eur
THREADS="${SLURM_CPUS_PER_TASK:-16}"

GLM=(--covar-variance-standardize --glm hide-covar cols=chrom,pos,ref,alt,a1freq,test,nobs,beta,se,tz,p --threads "$THREADS" --memory 60000)
if [ -n "$EXTRACT" ]; then GLM+=(--extract "$EXTRACT"); fi

run () { #<out dir> [join options]
	local O=$1; shift
	mkdir -p "$O"
	PYTHONUNBUFFERED=1 $PY script.py --panel "$PANEL" --twin_pheno "$PHENO" --features "$FEAT" --out "$O" "$@"
	$PLINK2 --pfile "$PANEL/all" --pheno "$O/pheno.plink" --covar "$O/covar.plink" "${GLM[@]}" --out "$O/gwas" > "$O/plink.plog" 2>&1 \
		|| { echo "GLM_FAILED $O"; tail -5 "$O/plink.plog"; exit 1; }
	$PY ../gwas_summary/script.py --dir "$O"
}

case "$ANCESTRY" in all|both) run "$OUT/gwas" ;; esac
case "$ANCESTRY" in eur|both) run "$OUT/gwas_eur" --keep "$EUR/eur.keep" --eigenvec "$EUR/pca.eigenvec" ;; esac
echo GWAS_TWIN_DONE

#!/bin/bash
#SBATCH --job-name=gwas_rm
#SBATCH --partition=dev,frida
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%j.out

#GWAS of the regional rate-map phenotypes: A1 (primary), A2 (conditional on landmark tau and Centiloid), A4 (no e4 covariate),
#polygenic-score association, and A1/A2 in genetic Europeans
#sbatch job.sh both /shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics

set -euo pipefail

ANCESTRY="${1:-both}" #all | eur | both
W="${2:-/shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics}"
OUT="${3:-$W}" #writes $OUT/gwas_ratemap and $OUT/gwas_ratemap_eur
RATEMAP="${4:-$W/pheno_ratemap}"
PHENO="${5:-$W/pheno/twin_pheno_rid.tsv}"
FEAT="${6:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/cache/hazard/feat_landmark_adni.csv}"
SCORE="${7:-$W/prs/noapoe.sscore}"
EXTRACT="${8:-}" #optional variant list, restricts the association tests to these variants

PLINK2="${PLINK2:-/shared/home/david.calhas/ppmi_diferre/genetics/bin/plink2}"
PY=/shared/home/david.calhas/ppmi_diferre/venv/bin/python
PANEL=$W/panel
EUR=$W/panel_eur
THREADS="${SLURM_CPUS_PER_TASK:-16}"

GLM=(--covar-variance-standardize --glm hide-covar cols=chrom,pos,ref,alt,a1freq,test,nobs,beta,se,tz,p --threads "$THREADS" --memory 60000)
if [ -n "$EXTRACT" ]; then GLM+=(--extract "$EXTRACT"); fi

join () { #<out dir> [join options]
	local O=$1; shift
	mkdir -p "$O"
	PYTHONUNBUFFERED=1 $PY script.py --panel "$PANEL" --ratemap "$RATEMAP" --twin_pheno "$PHENO" --features "$FEAT" --out "$O" "$@"
}

glm () { #<out dir> <covariate sets...>
	local O=$1; shift
	for A in "$@"; do
		mkdir -p "$O/$A"
		$PLINK2 --pfile "$PANEL/all" --pheno "$O/pheno.plink" --covar "$O/covar_$A.plink" "${GLM[@]}" --out "$O/$A/gwas" > "$O/$A/plink.plog" 2>&1 \
			|| { echo "GLM_FAILED $O $A"; tail -5 "$O/$A/plink.plog"; exit 1; }
		echo "=== $O/$A"; $PY ../gwas_summary/script.py --dir "$O/$A"
	done
}

case "$ANCESTRY" in all|both)
	join "$OUT/gwas_ratemap"
	glm "$OUT/gwas_ratemap" A1 A2 A4
	$PY prs_assoc.py --dir "$OUT/gwas_ratemap" --score "$SCORE" ;;
esac
case "$ANCESTRY" in eur|both)
	join "$OUT/gwas_ratemap_eur" --keep "$EUR/eur.keep" --eigenvec "$EUR/pca.eigenvec"
	glm "$OUT/gwas_ratemap_eur" A1 A2 ;;
esac
echo GWAS_RM_DONE

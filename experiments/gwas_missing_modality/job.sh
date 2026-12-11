#!/bin/bash
#SBATCH --job-name=gwas_mm
#SBATCH --partition=dev,frida
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%j.out

#Pooled missing-modality GWAS of the twin phenotypes and its sub-arms (fresh participants, each decoded tier), all ancestries
#and genetic Europeans; for Europeans also the measured-amyloid arm (tiers T0, T0b, T1) used as MR sensitivity outcome
#sbatch job.sh both /shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics

set -euo pipefail

ANCESTRY="${1:-both}" #all | eur | both
W="${2:-/shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics}"
OUT="${3:-$W}" #writes $OUT/gwas_mm and $OUT/gwas_mm_eur
PHENO="${4:-$W/pheno/twin_pheno_rid.tsv}"
MM="${5:-$W/missing_modality/mm_pheno_rid.tsv}"
PREVIOUS="${6:-$W/gwas_plasma/pheno.plink}"
FEAT="${7:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/cache/hazard/feat_landmark_adni.csv}"
EXTRACT="${8:-}" #optional variant list, restricts the association tests to these variants

PLINK2="${PLINK2:-/shared/home/david.calhas/ppmi_diferre/genetics/bin/plink2}"
PY=/shared/home/david.calhas/ppmi_diferre/venv/bin/python
PANEL=$W/panel
EUR=$W/panel_eur
THREADS="${SLURM_CPUS_PER_TASK:-16}"

GLM=(--covar-variance-standardize --glm hide-covar cols=chrom,pos,ref,alt,a1freq,test,nobs,beta,se,tz,p --threads "$THREADS" --memory 60000)
if [ -n "$EXTRACT" ]; then GLM+=(--extract "$EXTRACT"); fi
#array and tier dummies are nearly collinear inside the sub-arms, so the VIF and correlation limits are relaxed there
ARM=(--vif 100000 --max-corr 0.99999 "${GLM[@]}")

run () { #<out dir> [join options]
	local O=$1; shift
	mkdir -p "$O"
	PYTHONUNBUFFERED=1 $PY script.py --panel "$PANEL" --twin_pheno "$PHENO" --mm_pheno "$MM" --features "$FEAT" --previous "$PREVIOUS" --out "$O" "$@"
	$PLINK2 --pfile "$PANEL/all" --pheno "$O/pheno.plink" --covar "$O/covar.plink" "${GLM[@]}" --out "$O/gwas" > "$O/plink.plog" 2>&1 \
		|| { echo "GLM_FAILED $O"; tail -5 "$O/plink.plog"; exit 1; }
	echo "=== $O pooled"; $PY ../gwas_summary/script.py --dir "$O"
	for T in fresh T0b T1 T2 measamy; do
		[ -s "$O/keep_$T.txt" ] || continue
		#decoded tiers T1 and T2 carry no tau or volume rate; the measured-amyloid arm tests hazard and amyloid rate
		case $T in T1|T2|measamy) PN="logh0_int,damy_int";; *) PN="logh0_int,damy_int,dtau_int,dvol_int";; esac
		mkdir -p "$O/$T"; rm -f "$O/$T"/gwas.*
		$PLINK2 --pfile "$PANEL/all" --keep "$O/keep_$T.txt" --pheno "$O/pheno.plink" --pheno-name "$PN" --covar "$O/covar_$T.plink" "${ARM[@]}" \
			--out "$O/$T/gwas" > "$O/$T/plink.plog" 2>&1 \
			&& { echo "=== $O $T"; $PY ../gwas_summary/script.py --dir "$O/$T"; } \
			|| { echo "ARM_FAILED $O $T"; tail -4 "$O/$T/plink.plog"; }
	done
}

case "$ANCESTRY" in all|both) run "$OUT/gwas_mm" ;; esac
case "$ANCESTRY" in eur|both) run "$OUT/gwas_mm_eur" --keep "$EUR/eur.keep" --eigenvec "$EUR/pca.eigenvec" --measured_tiers T0 T0b T1 ;; esac
echo GWAS_MM_DONE

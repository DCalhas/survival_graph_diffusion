#!/bin/bash
#SBATCH --job-name=mr_screen
#SBATCH --partition=dev,frida
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%j.out

#MR screen of public traits against the twin phenotypes (screen), then the ancestry calibration of the screen (calibration):
#within-European PCA with 30 components, outcome GWAS at the instrument variants with 10, 20 or 30 PCs or on the core
#European subset with 20 PCs, choice of the setting on the calibration traits and the positive control
#sbatch job.sh screen,calibration /shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics

set -euo pipefail

STEPS="${1:-screen,calibration}"
W="${2:-/shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics}"
OUT="${3:-$W/mr_screen}"
CALIB="${4:-$W/mr_calib}"
MMEUR="${5:-$W/gwas_mm_eur}" #European missing-modality GWAS (outcomes of the screen)
PHENO="${6:-$W/pheno/twin_pheno_rid.tsv}"
MM="${7:-$W/missing_modality/mm_pheno_rid.tsv}"
PREVIOUS="${8:-$W/gwas_plasma/pheno.plink}"
FEAT="${9:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/cache/hazard/feat_landmark_adni.csv}"

PLINK2="${PLINK2:-/shared/home/david.calhas/ppmi_diferre/genetics/bin/plink2}"
PY=/shared/home/david.calhas/ppmi_diferre/venv/bin/python
PANEL=$W/panel
EUR=$W/panel_eur
PCA30="${PCA30:-$EUR/pca30}"
THREADS="${SLURM_CPUS_PER_TASK:-16}"

GLM=(--covar-variance-standardize --vif 100000 --max-corr 0.99999 --glm hide-covar cols=chrom,pos,ref,alt,a1freq,test,nobs,beta,se,tz,p --threads "$THREADS" --memory 60000)

if [[ ",$STEPS," == *",screen,"* ]]; then
	[ -s "$W/mr/sumstats_sig/FETCH_DONE" ] || { echo "exposure files not complete"; exit 1; }
	args=(
		--panel "$PANEL"
		--keep "$EUR/eur.keep"
		--sumstats "$W/mr/sumstats"
		--sumstats_sig "$W/mr/sumstats_sig"
		--pgs "$W/ref/PGS002280_hmPOS_GRCh37.txt.gz"
		--mm "$MMEUR"
		--pet "$W/gwas_eur"
		--out "$OUT"
		--plink2 "$PLINK2"
	)
	PYTHONUNBUFFERED=1 $PY script.py "${args[@]}"
fi

if [[ ",$STEPS," == *",calibration,"* ]]; then
	mkdir -p "$CALIB"
	[ -s "$PCA30.eigenvec" ] || $PLINK2 --pfile "$PANEL/all" --keep "$EUR/eur.keep" --extract "$PANEL/prune.prune.in" --maf 0.01 --pca 30 approx \
		--threads "$THREADS" --memory 60000 --out "$PCA30" > "$PCA30.plog" 2>&1 || { echo PCA30_FAILED; tail -3 "$PCA30.plog"; exit 1; }
	#instrument variants of every screened exposure
	for f in "$OUT"/instruments_*.csv; do
		awk -F, 'NR==1{for(i=1;i<=NF;i++) if($i=="ID") c=i; next} {print $c}' "$f"
	done | LC_ALL=C sort -u > "$CALIB/ids_all.txt"
	echo "instrument variants: $(wc -l < "$CALIB/ids_all.txt")"
	for cfg in K10:10: K20:20: K30:30: CORE20:20:3; do
		IFS=: read name npc core <<< "$cfg"
		O=$CALIB/$name; mkdir -p "$O/measamy"
		CORE=(); if [ -n "$core" ]; then CORE=(--core_sd "$core"); fi
		echo "=== $name"
		PYTHONUNBUFFERED=1 $PY ../gwas_missing_modality/script.py --panel "$PANEL" --twin_pheno "$PHENO" --mm_pheno "$MM" --features "$FEAT" --previous "$PREVIOUS" \
			--out "$O" --keep "$EUR/eur.keep" --eigenvec "$PCA30.eigenvec" --n_pcs "$npc" "${CORE[@]}" --measured_tiers T0 T0b T1
		$PLINK2 --pfile "$PANEL/all" --extract "$CALIB/ids_all.txt" --pheno "$O/pheno.plink" --covar "$O/covar.plink" "${GLM[@]}" \
			--out "$O/gwas" > "$O/plink.plog" 2>&1 || { echo "GLM_FAILED $name"; tail -4 "$O/plink.plog"; exit 1; }
		$PLINK2 --pfile "$PANEL/all" --extract "$CALIB/ids_all.txt" --keep "$O/keep_measamy.txt" --pheno "$O/pheno.plink" --pheno-name logh0_int,damy_int \
			--covar "$O/covar_measamy.plink" "${GLM[@]}" --out "$O/measamy/gwas" > "$O/measamy/plink.plog" 2>&1 \
			|| { echo "MEASAMY_FAILED $name"; tail -4 "$O/measamy/plink.plog"; exit 1; }
	done
	PYTHONUNBUFFERED=1 $PY calibration.py --instruments "$OUT" --base "$CALIB"
fi
echo MR_SCREEN_DONE

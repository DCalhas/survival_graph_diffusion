#!/bin/bash
#SBATCH --job-name=panel
#SBATCH --partition=dev,frida
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%j.out

#Merged genotype panel from the per-array imputed sets: cross-array sample deduplication (newest chip first), variant
#intersection, merge, array covariate, relatedness (KING kinship > 0.0884), PCA on unrelated LD-pruned samples; then the
#genetic European subset and PCs within it
#sbatch job.sh merge,eur /shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics

set -euo pipefail

STEPS="${1:-merge,eur}"
W="${2:-/shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics}"
M="${3:-$W/panel}"
E="${4:-$W/panel_eur}"
DEMOG="${5:-/shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/clinical/PTDEMOG_21Jan2026.csv}"

PLINK2="${PLINK2:-/shared/home/david.calhas/ppmi_diferre/genetics/bin/plink2}"
PY=/shared/home/david.calhas/ppmi_diferre/venv/bin/python
ARRAYS="adni3_1st adni3_2nd adni4 go2_1st go2_2nd adni1" #priority for participants genotyped on several arrays

if [[ ",$STEPS," == *",merge,"* ]]; then
	mkdir -p "$M"
	for name in $ARRAYS; do
		[ -s "$W/post/$name/all.pgen" ] || { echo "MISSING $name/all.pgen"; exit 1; }
	done
	#each IID goes to the first array that has it
	: > "$M/seen.iids"
	for name in $ARRAYS; do
		tail -n +2 "$W/post/$name/all.psam" | cut -f1 | sort -u > "$M/$name.iids"
		comm -23 "$M/$name.iids" "$M/seen.iids" > "$M/$name.keep"
		sort -u -o "$M/seen.iids" "$M/seen.iids" "$M/$name.keep"
		awk '{print 0"\t"$1}' "$M/$name.keep" > "$M/$name.keep2"
		echo "$name: $(wc -l < "$M/$name.keep") unique of $(wc -l < "$M/$name.iids")"
	done
	#variant intersection
	for name in $ARRAYS; do awk '!/^#/{print $3}' "$W/post/$name/all.pvar" | sort -u > "$M/$name.vars"; done
	cp "$M/adni3_1st.vars" "$M/common.vars"
	for name in $ARRAYS; do comm -12 "$M/common.vars" "$M/$name.vars" > "$M/tmp.vars"; mv "$M/tmp.vars" "$M/common.vars"; done
	echo "common variants: $(wc -l < "$M/common.vars")"
	: > "$M/mergelist.txt"
	for name in $ARRAYS; do
		$PLINK2 --pfile "$W/post/$name/all" --keep "$M/$name.keep2" --extract "$M/common.vars" --snps-only just-acgt \
			--make-pgen --out "$M/sub_$name" > "$M/sub_$name.plog" 2>&1 || { echo "SUB_FAILED $name"; exit 1; }
		echo "$M/sub_$name" >> "$M/mergelist.txt"
	done
	$PLINK2 --pmerge-list "$M/mergelist.txt" --make-pgen --out "$M/all" > "$M/merge.plog" 2>&1 \
		|| { echo "MERGE_FAILED"; tail -3 "$M/merge.plog"; exit 1; }
	echo "merged: $(tail -n +2 "$M/all.psam" | wc -l) samples, $(grep -vc '^#' "$M/all.pvar") variants"
	( echo -e "#FID\tIID\tARRAY"; for name in $ARRAYS; do awk -v a=$name '{print 0"\t"$2"\t"a}' "$M/$name.keep2"; done ) > "$M/array_batch.tsv"
	$PLINK2 --pfile "$M/all" --maf 0.05 --indep-pairwise 200 50 0.2 --out "$M/prune" > "$M/prune.plog" 2>&1
	$PLINK2 --pfile "$M/all" --extract "$M/prune.prune.in" --king-cutoff 0.0884 --out "$M/king" > "$M/king.plog" 2>&1
	echo "related removed: $(wc -l < "$M/king.king.cutoff.out.id" 2>/dev/null || echo 0)"
	$PLINK2 --pfile "$M/all" --keep "$M/king.king.cutoff.in.id" --extract "$M/prune.prune.in" --pca 10 approx \
		--out "$M/pca" > "$M/pca.plog" 2>&1 || { echo "PCA_FAILED"; tail -3 "$M/pca.plog"; exit 1; }
fi

if [[ ",$STEPS," == *",eur,"* ]]; then
	mkdir -p "$E"
	$PY script.py --panel "$M" --demog "$DEMOG" --out "$E"
	$PLINK2 --pfile "$M/all" --keep "$E/eur.keep" --extract "$M/prune.prune.in" --maf 0.01 --pca 10 approx --memory 60000 \
		--out "$E/pca" > "$E/pca.plog" 2>&1 || { echo "PCA_FAILED"; tail -3 "$E/pca.plog"; exit 1; }
fi
echo PANEL_DONE

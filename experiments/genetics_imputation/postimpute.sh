#!/bin/bash
#SBATCH --job-name=postimpute
#SBATCH --partition=dev,frida
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%j.out

#Post-imputation filter (DR2 > 0.8, MAF > 0.01, biallelic, IDs chr:pos:ref:alt) and per-array merge of the chromosomes
#sbatch postimpute.sh /shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics

set -euo pipefail

W="${1:-/shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics}"
OUT="${2:-$W/post}"
ARRAYS="${3:-adni1 go2_1st go2_2nd adni3_1st adni3_2nd adni4}"
CHROMS="${4:-$(seq 1 22)}"
IMP="${IMP:-$W/imp}"

PLINK2="${PLINK2:-/shared/home/david.calhas/ppmi_diferre/genetics/bin/plink2}"
NCHROM=$(echo $CHROMS | wc -w)

for name in $ARRAYS; do
	nvcf=0
	for c in $CHROMS; do [ -s "$IMP/$name/imp_chr$c.vcf.gz" ] && nvcf=$((nvcf + 1)); done
	if [ "$nvcf" -ne "$NCHROM" ]; then echo "SKIP $name: only $nvcf/$NCHROM chromosomes imputed"; continue; fi
	P=$OUT/$name
	mkdir -p "$P"
	: > "$P/mergelist.txt"
	for c in $CHROMS; do
		[ -s "$P/chr$c.pgen" ] || \
		$PLINK2 --vcf "$IMP/$name/imp_chr$c.vcf.gz" dosage=DS --import-max-alleles 2 \
			--extract-if-info "DR2 > 0.8" --maf 0.01 \
			--set-all-var-ids @:#:\$r:\$a --new-id-max-allele-len 20 truncate \
			--rm-dup force-first \
			--make-pgen --out "$P/chr$c" > "$P/chr$c.plog" 2>&1 \
			|| { echo "FAILED $name chr$c"; tail -2 "$P/chr$c.plog"; continue; }
		echo "$P/chr$c" >> "$P/mergelist.txt"
	done
	$PLINK2 --pmerge-list "$P/mergelist.txt" --make-pgen --out "$P/all" > "$P/merge.plog" 2>&1 \
		&& echo "$name: $(grep -c . "$P/all.pvar") lines, $(tail -n +2 "$P/all.psam" | wc -l) samples" \
		|| { echo "MERGE_FAILED $name"; tail -3 "$P/merge.plog"; }
done
echo POSTIMPUTE_DONE

#!/bin/bash
#SBATCH --job-name=genetics_qc
#SBATCH --partition=dev,frida
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%j.out

#Per-array genotype QC. plink 1.9 first sanitises each fileset (CRLF in bim, probes with identical allele codes incl. 0/0 and ./.,
#autosomal ACGT SNPs only; ADNI1 is lifted hg18 -> hg19), then plink2 filters: geno 0.05, mind 0.10, HWE 1e-6 midp, MAF 0.01,
#duplicate variants removed. Writes <out>/<array>.{bed,bim,fam}
#sbatch job.sh /shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics/raw/ext /shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics/qc

set -euo pipefail

RAW="${1:-/shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics/raw/ext}"
OUT="${2:-/shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics/qc}"
ARRAYS="${3:-adni1 go2_1st go2_2nd adni3_1st adni3_2nd adni4}"

BIN=/shared/home/david.calhas/ppmi_diferre/genetics/bin
PLINK="${PLINK:-$BIN/plink}"
PLINK2="${PLINK2:-$BIN/plink2}"
LIFTOVER="${LIFTOVER:-$BIN/liftOver}"
CHAIN="${CHAIN:-$BIN/hg18ToHg19.over.chain.gz}"

declare -A SETS=(
	[adni1]="adni1/ADNI_cluster_01_forward_757LONI"
	[go2_1st]="go2_1st/ADNI_GO_2_Forward_Bin"
	[go2_2nd]="Binary/ADNI_GO2_GWAS_2nd_orig_BIN"
	[adni3_1st]="adni3_1st/ADNI3_PLINK_Final"
	[adni3_2nd]="adni3_2nd/ADNI3_PLINK_FINAL_2nd"
	[adni4]="ADNI4GWAS/ADNI4_GWAS"
)

S=$OUT/src
mkdir -p "$OUT/log" "$S"
for name in $ARRAYS; do
	src=$RAW/${SETS[$name]}
	#working copy of the fileset: bed/fam linked, bim without CRLF
	ln -sf "$src.bed" "$S/$name.bed"
	ln -sf "$src.fam" "$S/$name.fam"
	sed "s/\r$//" "$src.bim" > "$S/$name.bim"
	#probes plink2 cannot load: both allele codes identical
	awk '$5==$6 {print $2}' "$S/$name.bim" > "$S/$name.dup"
	EXTRA=()
	if [ "$name" = adni1 ]; then
		awk '{print "chr"$1"\t"$4-1"\t"$4"\t"$2}' "$S/$name.bim" > "$S/a1_hg18.bed4"
		$LIFTOVER "$S/a1_hg18.bed4" "$CHAIN" "$S/a1_hg19.bed4" "$S/a1_unmapped.txt"
		#keep probes lifted to the same chromosome
		awk 'NR==FNR{chr[$4]=$1; next} ("chr"$1)==chr[$2]{print $2}' "$S/a1_hg19.bed4" "$S/$name.bim" > "$S/a1_keep.ids"
		awk '{print $4"\t"$3}' "$S/a1_hg19.bed4" > "$S/a1_newpos.txt"
		LIFT=(--extract "$S/a1_keep.ids" --update-map "$S/a1_newpos.txt")
		EXTRA=(--sort-vars)
	else
		LIFT=()
	fi
	$PLINK --bfile "$S/$name" --exclude "$S/$name.dup" "${LIFT[@]}" --autosome --snps-only just-acgt \
		--make-bed --out "$S/${name}_clean" > "$OUT/log/${name}_p1.log" 2>&1 || { echo "$name p1 FAILED"; tail -3 "$OUT/log/${name}_p1.log"; continue; }
	$PLINK2 --bfile "$S/${name}_clean" "${EXTRA[@]}" --make-pgen --out "$S/${name}_pg" > "$OUT/log/${name}_pg.log" 2>&1 \
		|| { echo "$name pgen FAILED"; tail -3 "$OUT/log/${name}_pg.log"; continue; }
	$PLINK2 --pfile "$S/${name}_pg" --geno 0.05 --mind 0.10 --hwe 1e-6 midp --maf 0.01 \
		--rm-dup force-first --make-bed --out "$OUT/$name" > "$OUT/log/$name.log" 2>&1 \
		&& echo "$name: $(wc -l < "$OUT/$name.bim") variants, $(wc -l < "$OUT/$name.fam") samples (dropped $(wc -l < "$S/$name.dup") probes with identical alleles)" \
		|| { echo "$name FAILED"; tail -3 "$OUT/log/$name.log"; }
done
echo QC_DONE

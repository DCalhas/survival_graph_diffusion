#!/bin/bash
#SBATCH --job-name=impute
#SBATCH --partition=dev,frida
#SBATCH --cpus-per-task=16
#SBATCH --mem=36G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%j.out

#Imputation of one QCd array to 1000 Genomes phase 3 (b37) per chromosome: conform-gt (match=POS) then Beagle 5.5
#sbatch -J imp_adni1 job.sh adni1      (arrays: adni1 go2_1st go2_2nd adni3_1st adni3_2nd adni4)

set -euo pipefail

NAME="${1:?array name}"
W="${2:-/shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics}"
OUT="${3:-$W/imp/$NAME}"
CHROMS="${4:-$(seq 1 22)}"
QC="${QC:-$W/qc}"
REF="${REF:-$W/ref}"

BIN=/shared/home/david.calhas/ppmi_diferre/genetics/bin
PLINK2="${PLINK2:-$BIN/plink2}"
JAVA="${JAVA:-$BIN/jre21/bin/java}"
CONFORM="${CONFORM:-$REF/conform-gt.24May16.cee.jar}"
BEAGLE="${BEAGLE:-$REF/beagle.27Feb25.75f.jar}"
THREADS="${SLURM_CPUS_PER_TASK:-16}"

mkdir -p "$OUT"
awk 'seen[$1":"$4]++ {print $2}' "$QC/$NAME.bim" > "$OUT/duppos.ids" #second and later probes at a position
cd "$OUT"
for c in $CHROMS; do
	[ -s imp_chr$c.vcf.gz ] && { echo "chr$c already done"; continue; }
	$PLINK2 --bfile "$QC/$NAME" --chr $c --exclude "$OUT/duppos.ids" --export vcf-iid bgz --out target_chr$c > /dev/null 2>&1
	$JAVA -jar "$CONFORM" ref="$REF/vcf/chr$c.1kg.phase3.v5a.vcf.gz" gt=target_chr$c.vcf.gz chrom=$c match=POS out=conf_chr$c > conf_chr$c.log 2>&1 || true
	[ -s conf_chr$c.vcf.gz ] || { echo "chr$c conform-gt FAILED"; continue; }
	$JAVA -Xmx30g -jar "$BEAGLE" ref="$REF/chr$c.1kg.phase3.v5a.b37.bref3" gt=conf_chr$c.vcf.gz \
		map="$REF/plink.chr$c.GRCh37.map" out=imp_chr$c nthreads=$THREADS > beagle_chr$c.log 2>&1 || true
	[ -s imp_chr$c.vcf.gz ] && rm -f target_chr$c.vcf.gz conf_chr$c.vcf.gz
	echo "chr$c $( [ -s imp_chr$c.vcf.gz ] && echo OK || echo FAILED )"
done
echo IMPUTE_${NAME}_DONE

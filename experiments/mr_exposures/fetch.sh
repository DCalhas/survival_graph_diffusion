#!/bin/bash
#Public GWAS summary statistics used as MR exposures, from the GWAS Catalog FTP. Runs on the login node (compute nodes have
#no internet access).
#  full   : the five complete files of the first MR run -> <W>/mr/sumstats/
#  screen : screen traits, streamed and filtered to the header plus rows with p < 1e-5 -> <W>/mr/sumstats_sig/ (FETCH_DONE)
#  null   : further null traits and Lancet risk factors, filtered the same way -> <W>/mr/sumstats_sig/ (FETCH2_DONE)
#Instrument selection needs p < 5e-8 only. Four downloads run in parallel; every URL is logged.
#bash fetch.sh full,screen,null /shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics

set -uo pipefail

BATCHES="${1:-full,screen,null}"
W="${2:-/shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/genetics}"

B=https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics
L1=$B/GCST90029001-GCST90030000
L0=$B/GCST90028001-GCST90029000
O=$W/mr/sumstats_sig
MAXJ=4

filt () { #<p column> <mode: p | nlp (-log10 p)>
	awk -v pc="$1" -v mode="$2" 'NR==1{for(i=1;i<=NF;i++) if($i==pc) c=i; if(!c){print "NO_PCOL " pc > "/dev/stderr"; exit 3} print; next}
		{ v=$c; if (v=="NA"||v=="") next; if (mode=="nlp") { if (v+0>=5) print } else if (v+0<1e-5) print }'
}

get () { #<name> <url> <kind: plain | gz | zip> <p column> <mode>
	local n=$1 u=$2 k=$3; local t0=$(date +%s)
	case $k in
		plain) curl -fsSL -m 7200 "$u" | filt "$4" "$5" | gzip > $O/$n.txt.gz ;;
		gz) curl -fsSL -m 7200 "$u" | zcat | filt "$4" "$5" | gzip > $O/$n.txt.gz ;;
		zip) curl -fsSL -m 7200 "$u" -o $O/tmp/$n.zip && unzip -p $O/tmp/$n.zip | filt "$4" "$5" | gzip > $O/$n.txt.gz; rm -f $O/tmp/$n.zip ;;
	esac
	local rc="${PIPESTATUS[*]}"; local rows=$(zcat $O/$n.txt.gz 2>/dev/null | wc -l)
	echo -e "$n\trows_incl_header=$rows\tstatus=$rc\tsec=$(( $(date +%s) - t0 ))\t$u" | tee -a $LOG
}

run () { while [ $(jobs -rp | wc -l) -ge $MAXJ ]; do wait -n; done; get "$@" & }

if [[ ",$BATCHES," == *",full,"* ]]; then
	D=$W/mr/sumstats; mkdir -p $D
	curl -sS -L -o $D/bmi_yengo2018.txt.gz "$B/GCST006001-GCST007000/GCST006900/Meta-analysis_Locke_et_al+UKBiobank_2018_UPDATED.txt.gz" \
		&& curl -sS -L -o $D/sbp_evangelou2018.txt.gz "$B/GCST006001-GCST007000/GCST006624/Evangelou_30224653_SBP.txt.gz" \
		&& curl -sS -L -o $D/t2d_xue2018_b37.tsv.gz "$B/GCST006001-GCST007000/GCST006867/harmonised/30054458-GCST006867-EFO_0001360-build37.f.tsv.gz" \
		&& curl -sS -L -o $D/ea_loh2018_b37.tsv.gz "$B/GCST90029001-GCST90030000/GCST90029013/harmonised/29892013-GCST90029013-EFO_0011015-Build37.f.tsv.gz" \
		&& curl -sS -L -o $D/ldl_graham2021_eur.gz "$B/GCST90239001-GCST90240000/GCST90239658/LDL_INV_EUR_HRC_1KGP3_others_ALL.meta.singlevar.results.gz" \
		|| { echo "FULL_FETCH_FAILED"; exit 1; }
	echo FULL_DONE
fi

if [[ ",$BATCHES," == *",screen,"* ]]; then
	mkdir -p $O/tmp; LOG=$O/fetch.log; : > $LOG; rm -f $O/FETCH_DONE
	for x in "whr 9009" "neuroticism 9028" "chronotype 9029" "fvc 9027" "heel_bmd 9004" "wbc 9003" "hypothyroidism 9022" "asthma 9018" "cvd 9019" "height 9008" "hair_colour 9030" "tanning 9035"; do
		set -- $x; run $1 $L1/GCST9002$2/GCST9002$2_buildGRCh37.tsv plain p_value p
	done
	run lymphocyte $L0/GCST90028994/GCST90028994_buildGRCh37.tsv plain p_value p
	run monocyte $L0/GCST90028998/GCST90028998_buildGRCh37.tsv plain p_value p
	run hdl $B/GCST90239001-GCST90240000/GCST90239652/HDL_INV_EUR_HRC_1KGP3_others_ALL.meta.singlevar.results.gz gz pvalue_neg_log10 nlp
	run tg $B/GCST90239001-GCST90240000/GCST90239664/logTG_INV_EUR_HRC_1KGP3_others_ALL.meta.singlevar.results.gz gz pvalue_neg_log10 nlp
	run dbp $B/GCST006001-GCST007000/GCST006630/Evangelou_30224653_DBP.txt.gz gz P p
	run hba1c $B/GCST90002001-GCST90003000/GCST90002244/GCST90002244_buildGRCh37.tsv.gz gz p_value p
	run fasting_glucose $B/GCST90002001-GCST90003000/GCST90002232/GCST90002232_buildGRCh37.tsv.gz gz p_value p
	run smoking_init $B/GCST007001-GCST008000/GCST007474/SmokingInitiation.txt.gz gz PVALUE p
	run cigs_per_day $B/GCST007001-GCST008000/GCST007459/CigarettesPerDay.txt.gz gz PVALUE p
	run drinks_per_week $B/GCST007001-GCST008000/GCST007461/DrinksPerWeek.txt.gz gz PVALUE p
	run sleep_duration $B/GCST007001-GCST008000/GCST007561/Dashti_30846698_sleepdurationsumstats.txt.zip zip P_SLEEPDURATION p
	run mvpa $B/GCST006001-GCST007000/GCST006097/Klimentidis_29899525_MVPA_Model1_BOLTLMM_500K.txt.gz gz P_BOLT_LMM_INF p
	run intelligence $B/GCST006001-GCST007000/GCST006250/harmonised/29942086-GCST006250-EFO_0004337-Build37.f.tsv.gz gz p_value p
	run crp $B/GCST90029001-GCST90030000/GCST90029070/GCST90029070_buildGRCh37.tsv.gz gz p_value p
	run egfr $B/GCST008001-GCST009000/GCST008059/20171017_MW_eGFR_overall_EA_nstud42.dbgap.txt.gz gz P-value p
	wait
	rmdir $O/tmp 2>/dev/null; date > $O/FETCH_DONE; echo FETCH_DONE | tee -a $LOG
fi

if [[ ",$BATCHES," == *",null,"* ]]; then
	mkdir -p $O/tmp; LOG=$O/fetch2.log; : > $LOG; rm -f $O/FETCH2_DONE
	for x in "sunburns 9034" "skin_pigmentation 9033" "hair_dark_brown 9032" "hair_blond 9031" "balding1 9005" "balding4 9006" "eczema 9017" "dermatologic 9020" "rdw 9001"; do
		set -- $x; run $1 $L1/GCST9002$2/GCST9002$2_buildGRCh37.tsv plain p_value p
	done
	for x in "mpv 8996" "pdw 9000" "mch 8995" "mscv 8997" "reticulocyte 8993"; do
		set -- $x; run $1 $L0/GCST9002$2/GCST9002$2_buildGRCh37.tsv plain p_value p
	done
	run depression $B/GCST005001-GCST006000/GCST005902/UKBiobank_broad_12Jan18.txt plain P p
	run hearing $B/GCST90012001-GCST90013000/GCST90012115/GCST90012115_buildGRCh37.tsv plain p_value p
	run loneliness $B/GCST006001-GCST007000/GCST006924/MTAG_results.txt.gz gz mtag_pval p
	run cataract $B/GCST90014001-GCST90015000/GCST90014268/GCST90014268_buildGRCh37.tsv plain p_value p
	wait
	rmdir $O/tmp 2>/dev/null; date > $O/FETCH2_DONE; echo FETCH2_DONE | tee -a $LOG
fi

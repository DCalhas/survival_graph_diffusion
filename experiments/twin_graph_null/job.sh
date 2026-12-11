#!/bin/bash
#SBATCH --job-name=twingnull
#SBATCH --partition=frida
#SBATCH --exclude=axa,ixb[1-8]
#SBATCH --time=30:00:00
#SBATCH --cpus-per-task=28
#SBATCH --mem=128G
#SBATCH --output=slurm-%j.out

#refit the null graphs (seed-1 ADNI folds 0-4 and the all-ADNI NACC fit per graph), two graphs per job is the memory limit
#sbatch job.sh "rw0 rw1" ../twin_cohort ./
#refit without graph diffusion
#sbatch job.sh nodiff ../twin_cohort ./
#summary once every graph is done
#sbatch job.sh summary ../twin_cohort ./ ../twin_cv ../twin_nacc

set -euo pipefail

GRAPHS="${1:-summary}"
COHORTPATH="${2:-../twin_cohort}"
SAVEPATH="${3:-./}"
REALCV="${4:-../twin_cv}"
REALNACC="${5:-../twin_nacc}"
PINNED="${6:-20}"

export NUMBA_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
PY=/shared/home/david.calhas/ppmi_diferre/venv/bin/python

if [ "$GRAPHS" = "summary" ]; then
  args=(
    --cohort "$COHORTPATH"
    --real_cv "$REALCV"
    --nodiff_cv "$SAVEPATH/cv_nodiff"
    --null_cv "$SAVEPATH/cv"
    --real_nacc "$REALNACC"
    --nodiff_nacc "$SAVEPATH/nacc_nodiff"
    --null_nacc "$SAVEPATH/nacc"
    --pinned "$PINNED"
    --save_path "$SAVEPATH"
  )
  PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 SLURM_CPUS_PER_TASK=4 $PY script.py "${args[@]}" |& tee "graph_null_pinned_${PINNED}.txt"
  exit 0
fi

for g in $GRAPHS; do
  if [ "$g" = "nodiff" ]; then ARM=rm_pet_nodiff; G=homotopic; CV=$SAVEPATH/cv_nodiff; NA=$SAVEPATH/nacc_nodiff; else ARM=rm_pet; G=homotopic_$g; CV=$SAVEPATH/cv/$g; NA=$SAVEPATH/nacc/$g; fi
  mkdir -p "$CV" "$NA"
  for k in 0 1 2 3 4; do
    OMP_NUM_THREADS=2 SLURM_CPUS_PER_TASK=2 $PY ../twin_cv/script.py --cohort "$COHORTPATH/regional_adni.pt" --seed 1 --fold $k --arms $ARM --law paola --graph $G --save_path "$CV" > "$CV/fold_$k.txt" 2>&1 &
  done
  OMP_NUM_THREADS=4 SLURM_CPUS_PER_TASK=4 $PY ../twin_nacc/script.py --cohort "$COHORTPATH" --arm $ARM --law paola --graph $G --save_path "$NA" > "$NA/nacc.txt" 2>&1 &
done
wait

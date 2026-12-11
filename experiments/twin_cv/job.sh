#!/bin/bash
#SBATCH --job-name=twincv
#SBATCH --partition=dev,frida
#SBATCH --exclude=ixb[1-8]
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --array=0-24%5
#SBATCH --output=slurm-%A_%a.out

#one (seed, fold) per array task, arm groups (space separated, arms inside a group comma separated) as parallel processes
#sbatch job.sh "cox_scalar,cox_regional rm_pet rm_feat_nocdr" paola homotopic ../twin_cohort ./

set -euo pipefail

ARMS="${1:-cox_scalar,cox_regional rm_pet}"
LAW="${2:-paola}"
GRAPH="${3:-homotopic}"
COHORTPATH="${4:-../twin_cohort}"
SAVEPATH="${5:-./}"
EMBPATH="${6:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/cache/hazard}"
UCBTAU="${7:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/cache/raw/UCBERKELEY_TAU_6MM.csv.gz}"
SCGRAPH="${8:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/cache/graph_sc68.npz}"

export OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE SLURM_CPUS_PER_TASK=4

SEED=$((SLURM_ARRAY_TASK_ID / 5 + 1))
FOLD=$((SLURM_ARRAY_TASK_ID % 5))

for A in $ARMS; do
  args=(
    --cohort "$COHORTPATH/regional_adni.pt"
    --seed "$SEED"
    --fold "$FOLD"
    --arms "$A"
    --law "$LAW"
    --graph "$GRAPH"
    --sc_graph "$SCGRAPH"
    --features "$COHORTPATH/feat_landmark_adni.csv"
    --plasma "$COHORTPATH/plasma_landmark_adni.csv"
    --embeddings "$EMBPATH"
    --image_index "$EMBPATH/pet_index.csv"
    --ucb_tau "$UCBTAU"
    --save_path "$SAVEPATH"
  )
  PYTHONUNBUFFERED=1 /shared/home/david.calhas/ppmi_diferre/venv/bin/python script.py "${args[@]}" |& tee "seed_${SEED}_fold_${FOLD}_arms_${A//,/_}_law_${LAW}_graph_${GRAPH}.txt" &
done
wait

#!/bin/bash
#SBATCH --job-name=twinnacc
#SBATCH --partition=dev,frida
#SBATCH --exclude=ixb[1-8]
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=28
#SBATCH --mem=64G
#SBATCH --output=slurm-%j.out

#one process per arm (space separated), in parallel
#sbatch job.sh "cox_scalar cox_regional rm_pet rm_feat_nocdr" paola homotopic ../twin_cohort ./

set -euo pipefail

ARMS="${1:-cox_scalar cox_regional rm_pet}"
LAW="${2:-paola}"
GRAPH="${3:-homotopic}"
COHORTPATH="${4:-../twin_cohort}"
SAVEPATH="${5:-./}"
EMBPATH="${6:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/cache/hazard}"
UCBTAU="${7:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/cache/raw/UCBERKELEY_TAU_6MM.csv.gz}"
SCGRAPH="${8:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/cache/graph_sc68.npz}"

export OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE SLURM_CPUS_PER_TASK=4

for A in $ARMS; do
  args=(
    --cohort "$COHORTPATH"
    --arm "$A"
    --law "$LAW"
    --graph "$GRAPH"
    --sc_graph "$SCGRAPH"
    --embeddings "$EMBPATH"
    --ucb_tau "$UCBTAU"
    --save_path "$SAVEPATH"
  )
  PYTHONUNBUFFERED=1 /shared/home/david.calhas/ppmi_diferre/venv/bin/python script.py "${args[@]}" |& tee "arm_${A}_law_${LAW}_graph_${GRAPH}.txt" &
done
wait

#!/bin/bash
#SBATCH --job-name=twingraph
#SBATCH --partition=dev,frida
#SBATCH --exclude=ixb[1-8]
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=slurm-%j.out

#sbatch job.sh <freesurfer>/subjects/fsaverage <enigma_hcp_connectivity_dir> ./

set -euo pipefail

FSAVERAGE="${1:-$HOME/freesurfer/subjects/fsaverage}"
CONNECTOME="${2:-/shared/home/david.calhas/ppmi_diferre/.claude_wt_ad/experiments/ad_atrophy/cache/connectome}"
SAVEPATH="${3:-./}"

args=(
  --fsaverage "$FSAVERAGE"
  --connectome "$CONNECTOME"
  --save_path "$SAVEPATH"
)

PYTHONUNBUFFERED=1 /shared/home/david.calhas/ppmi_diferre/venv/bin/python script.py "${args[@]}" |& tee twin_graph.txt

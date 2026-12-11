#!/bin/bash
#SBATCH --job-name=elasticnet_survival
#SBATCH --partition=frida
#SBATCH --time=10:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail

DATASET="${1:-PPMI}"

source /shared/home/david.calhas/ppmi_diferre/venv/bin/activate

PYTHONUNBUFFERED=1 /shared/home/david.calhas/ppmi_diferre/venv/bin/python script.py --dataset $DATASET |& tee ${DATASET}.txt

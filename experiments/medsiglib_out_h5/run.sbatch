#!/bin/bash
#SBATCH --job-name=medsiglib_out_h5
#SBATCH --output=medsiglib_out_h5_%j.out
#SBATCH --time=24:00:00
#SBATCH --partition=frida
#SBATCH --gpus=A100:1
#SBATCH --mem=40G

srun --container-image=/shared/home/tilen.gabrscek/containers/cuda_img.sqfs \
    --container-mounts=/shared/home/tilen.gabrscek/repos/:/root/repos,/shared/workspace/lui/ \
    /root/repos/diferre/.venv/bin/python /root/repos/diferre/experiments/medsiglib_out_h5/script.py
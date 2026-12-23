#!/bin/bash
# One L40S or H200, on whichever free partition starts first. Submit with cluster/submit.sh, which excludes all other GPU types.
# Interrupted jobs are requeued and training resumes from its last checkpoint.
#SBATCH -p mit_normal_gpu,mit_preemptable
#SBATCH -G 1
#SBATCH -c 8
#SBATCH --mem=40G
#SBATCH -t 06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o /home/<cluster-user>/orcd/pool/ncm/logs/%x-%j.log
cd ~/orcd/pool/ncm/code
export PY=~/orcd/pool/ncm/env/bin/python OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
echo "== $(date) $(hostname) $SLURM_JOB_PARTITION $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
nvidia-smi -L | grep -q -E "L40S|H200" || { echo "unexpected GPU type"; exit 1; }
set -e
eval "$1"
echo "== done $(date)"

#!/bin/bash
# usage (on the login node, in ~/orcd/pool/ncm/code): bash cluster/submit.sh name HH:MM:SS "<commands>"
EX=$(sinfo -h -p mit_normal_gpu,mit_preemptable -N -O "NodeList:20,Gres:60" | grep -v -E "gpu:(l40s|h200):" | awk '{print $1}' | sort -u | paste -sd, -)
sbatch -J "$1" -t "$2" --exclude="$EX" cluster/job.sbatch "$3"

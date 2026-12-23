#!/bin/bash
#SBATCH -J ncm-env
#SBATCH -p mit_data_transfer
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -o /home/<cluster-user>/orcd/pool/ncm/logs/env-%j.log
set -e
module load miniforge/25.11.0-0
cd ~/orcd/pool/ncm
python --version
[ -d env ] || conda create -y -q -p ./env python=3.12
./env/bin/python -m pip install -q --no-cache-dir torch==2.16.0 torchvision==0.29.2 numpy==2.5.5 scipy==1.18.1 pillow pytest matplotlib
./env/bin/python -c "import torch, torchvision; print(torch.__version__, torch.version.cuda, torchvision.__version__)"
echo ENV_READY

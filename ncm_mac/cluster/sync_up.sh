#!/bin/zsh
# Code and the small files the cluster needs -> ~/orcd/pool/ncm/code (this project's own folder). Never deletes there.
cd /Users/sanskritisingh/experiments/ncm
rsync -az -e "ssh -o BatchMode=yes" --exclude __pycache__ src tests data assets cluster orcd-login:orcd/pool/ncm/code/
rsync -az -e "ssh -o BatchMode=yes" --ignore-existing --relative runs/{tok_joint,tok_single,tok_space,gen_ncm,gen_ncm_10k,gen_maskgit,gen_maskgit_4500}/{*.pt,config.json} orcd-login:orcd/pool/ncm/code/

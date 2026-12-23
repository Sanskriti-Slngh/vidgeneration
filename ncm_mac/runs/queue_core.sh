#!/bin/zsh
# Core runs, one GPU job at a time. NCM vs MaskGIT are compute-matched (~60 min each on an M5).
set -e
cd /Users/sanskritisingh/experiments/ncm
PY=.venv/bin/python
run() { local name=$1; shift; echo "$(date '+%H:%M:%S') start $name"; "$@" > runs/$name.log 2>&1; echo "$(date '+%H:%M:%S') done $name"; }
run gen_ncm      $PY src/train_gen.py --model ncm     --tok runs/tok_joint  --steps 4500  --out runs/gen_ncm
run tok_single   $PY src/train_tok.py --schedule single --steps 8000 --batch 16 --out runs/tok_single
run gen_maskgit  $PY src/train_gen.py --model maskgit --tok runs/tok_single --steps 10000 --out runs/gen_maskgit
run gen_ncm_ar   $PY src/train_gen.py --model ncm_ar  --tok runs/tok_joint  --steps 4500  --out runs/gen_ncm_ar

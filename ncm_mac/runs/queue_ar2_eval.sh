#!/bin/zsh
# After gen_ncm_ar2 finishes: evaluate it (validation, N=1024) and take clean timings.
cd /Users/sanskritisingh/experiments/ncm
PY=.venv/bin/python
until [ -f runs/gen_ncm_ar2/final_val.json ]; do sleep 30; done
sleep 20
echo "$(date '+%H:%M:%S') start ar2 eval"
$PY src/evaluate.py --split val --n_fvd 1024 --n_ssim 256 --k 1 --bs 256 --jobs '[
{"run":"runs/gen_ncm_ar2","name":"NCM-AR","sampler":{"temperature":1.0}},
{"run":"runs/gen_ncm_ar2","name":"NCM-AR","tag":"oracle","oracle_levels":6,"sampler":{"temperature":1.0}},
{"run":"runs/gen_ncm_ar2","name":"NCM-AR","tag":"oracle","oracle_levels":4,"sampler":{"temperature":1.0}},
{"run":"runs/gen_ncm_ar2","name":"NCM-AR","sampler":{"temperature":0}}
]' > results/ar2_eval.log 2>&1
echo "$(date '+%H:%M:%S') done ar2 eval; start speed"
$PY src/speed.py --bs 32 --jobs '[
{"run":"runs/gen_maskgit","name":"MaskGIT","sampler":{"steps":1,"temperature":0}},
{"run":"runs/gen_ncm_ar2","name":"NCM-AR","sampler":{"temperature":1.0},"slow":true}
]' >> results/speed.log 2>&1
echo "$(date '+%H:%M:%S') done speed"

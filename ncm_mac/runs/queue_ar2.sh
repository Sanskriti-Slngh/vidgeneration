#!/bin/zsh
# After the test evaluation: clean speed benchmark, then the two-stream within-level AR diagnostic.
cd /Users/sanskritisingh/experiments/ncm
PY=.venv/bin/python
while pgrep -f "src/evaluate.py --split test" >/dev/null; do sleep 20; done
echo "$(date '+%H:%M:%S') start speed"
$PY src/speed.py --bs 32 --jobs '[
{"run":"runs/gen_ncm","name":"NCM","sampler":{"temperature":1.0}},
{"run":"runs/gen_ncm","name":"NCM","sampler":{"temperature":0.4}},
{"run":"runs/gen_ncm","name":"NCM","sampler":{"temperature":0}},
{"run":"runs/gen_ncm","name":"NCM","sampler":{"soft":true}},
{"run":"runs/gen_ncm","name":"NCM","sampler":{"temperature":0,"max_levels":6}},
{"run":"runs/gen_maskgit","name":"MaskGIT","sampler":{"steps":8,"temperature":1.0}},
{"run":"runs/gen_maskgit","name":"MaskGIT","sampler":{"steps":8,"temperature":0.4}},
{"run":"runs/gen_maskgit","name":"MaskGIT","sampler":{"steps":8,"temperature":0}},
{"run":"runs/gen_maskgit","name":"MaskGIT","sampler":{"steps":4,"temperature":1.0}},
{"run":"runs/gen_maskgit","name":"MaskGIT","sampler":{"steps":16,"temperature":1.0}},
{"run":"runs/gen_maskgit","name":"MaskGIT","sampler":{"steps":32,"temperature":1.0}},
{"run":"runs/gen_ncm_ar","name":"NCM-AR v1","sampler":{"temperature":1.0},"slow":true}
]' > results/speed.log 2>&1
echo "$(date '+%H:%M:%S') done speed; start gen_ncm_ar2"
$PY src/train_gen.py --model ncm_ar2 --tok runs/tok_joint --steps 4500 --accum 2 --out runs/gen_ncm_ar2 > runs/gen_ncm_ar2.log 2>&1
echo "$(date '+%H:%M:%S') done gen_ncm_ar2"

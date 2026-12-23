#!/bin/zsh
# The evaluation commands behind results/metrics.jsonl and results/speed.jsonl, in the order they were run.
# Run one at a time with nothing else on the GPU. Each appends to results/*.jsonl.
cd /Users/sanskritisingh/experiments/ncm
PY=.venv/bin/python

# --- validation sweeps (FVD on 1024 videos) ---
$PY src/evaluate.py --split val --n_fvd 1024 --n_ssim 0 --jobs '[
{"ref":"recon","tok":"runs/tok_joint","name":"recon-joint"},
{"run":"runs/gen_ncm","name":"NCM","sampler":{"temperature":1.0}},
{"run":"runs/gen_ncm","name":"NCM","sampler":{"temperature":0.8}},
{"run":"runs/gen_ncm","name":"NCM","sampler":{"temperature":0.6}},
{"run":"runs/gen_ncm","name":"NCM","sampler":{"temperature":0.4}},
{"run":"runs/gen_ncm","name":"NCM","sampler":{"temperature":0}},
{"run":"runs/gen_ncm","name":"NCM","sampler":{"temperature":1.0,"top_p":0.9}}]'

# soft decisions + oracle coarse levels (NCM)
J='[{"run":"runs/gen_ncm","name":"NCM","sampler":{"temperature":1.0,"soft":true}}'
for k in 1 2 3 4 5 6 7; do J="$J,{\"run\":\"runs/gen_ncm\",\"name\":\"NCM\",\"tag\":\"oracle\",\"oracle_levels\":$k,\"sampler\":{\"temperature\":1.0}}"; done
for k in 2 4 6 7; do J="$J,{\"run\":\"runs/gen_ncm\",\"name\":\"NCM\",\"tag\":\"oracle\",\"oracle_levels\":$k,\"sampler\":{\"temperature\":0}}"; done
$PY src/evaluate.py --split val --n_fvd 1024 --n_ssim 256 --k 1 --jobs "$J]"

# decode only the first k true levels; repeat-last-frame
$PY src/evaluate.py --split val --n_fvd 1024 --n_ssim 256 --k 1 --jobs '[
{"ref":"recon","tok":"runs/tok_joint","name":"recon-trunc","tag":"trunc","levels":4},
{"ref":"recon","tok":"runs/tok_joint","name":"recon-trunc","tag":"trunc","levels":5},
{"ref":"recon","tok":"runs/tok_joint","name":"recon-trunc","tag":"trunc","levels":6},
{"ref":"recon","tok":"runs/tok_joint","name":"recon-trunc","tag":"trunc","levels":7},
{"ref":"copy_last","name":"copy-last"}]'

# MaskGIT sweep, low-temperature MaskGIT, early-stopped NCM
$PY src/evaluate.py --split val --n_fvd 1024 --n_ssim 0 --jobs '[
{"ref":"recon","tok":"runs/tok_single","name":"recon-single"},
{"run":"runs/gen_maskgit","name":"MaskGIT","sampler":{"steps":8,"temperature":1.0}},
{"run":"runs/gen_maskgit","name":"MaskGIT","sampler":{"steps":4,"temperature":1.0}},
{"run":"runs/gen_maskgit","name":"MaskGIT","sampler":{"steps":16,"temperature":1.0}},
{"run":"runs/gen_maskgit","name":"MaskGIT","sampler":{"steps":32,"temperature":1.0}},
{"run":"runs/gen_maskgit","name":"MaskGIT","sampler":{"steps":8,"temperature":0.7}},
{"run":"runs/gen_maskgit","name":"MaskGIT","sampler":{"steps":8,"temperature":0.4}},
{"run":"runs/gen_maskgit","name":"MaskGIT","sampler":{"steps":8,"temperature":0}},
{"run":"runs/gen_ncm","name":"NCM","tag":"early","sampler":{"temperature":0,"max_levels":5}},
{"run":"runs/gen_ncm","name":"NCM","tag":"early","sampler":{"temperature":0,"max_levels":6}},
{"run":"runs/gen_ncm","name":"NCM","tag":"early","sampler":{"temperature":1.0,"max_levels":5}},
{"run":"runs/gen_ncm","name":"NCM","tag":"early","sampler":{"soft":true,"max_levels":6}}]'

# within-level AR v2 (two-stream)
$PY src/evaluate.py --split val --n_fvd 1024 --n_ssim 256 --k 1 --bs 128 --jobs '[
{"run":"runs/gen_ncm_ar2","name":"NCM-AR","sampler":{"temperature":1.0}},
{"run":"runs/gen_ncm_ar2","name":"NCM-AR","tag":"oracle","oracle_levels":6,"sampler":{"temperature":1.0}},
{"run":"runs/gen_ncm_ar2","name":"NCM-AR","tag":"oracle","oracle_levels":4,"sampler":{"temperature":1.0}},
{"run":"runs/gen_ncm_ar2","name":"NCM-AR","sampler":{"temperature":0}}]'

# --- test set (FVD on 2048 videos, SSIM/PSNR best of 10 on 256) ---
$PY src/evaluate.py --split test --n_fvd 2048 --n_ssim 256 --k 10 --jobs '[
{"ref":"copy_last","name":"copy-last-frame"},
{"ref":"recon","tok":"runs/tok_joint","name":"recon (multiscale tokenizer)"},
{"ref":"recon","tok":"runs/tok_single","name":"recon (single-scale tokenizer)"},
{"run":"runs/gen_ncm","name":"NCM","sampler":{"temperature":1.0}},
{"run":"runs/gen_ncm","name":"NCM","sampler":{"temperature":0.4}},
{"run":"runs/gen_ncm","name":"NCM","sampler":{"temperature":0},"k":1},
{"run":"runs/gen_ncm","name":"NCM","sampler":{"soft":true},"k":1},
{"run":"runs/gen_ncm","name":"NCM","sampler":{"temperature":0,"max_levels":6},"k":1},
{"run":"runs/gen_maskgit","name":"MaskGIT","sampler":{"steps":8,"temperature":1.0}},
{"run":"runs/gen_maskgit","name":"MaskGIT","sampler":{"steps":8,"temperature":0.4}},
{"run":"runs/gen_maskgit","name":"MaskGIT","sampler":{"steps":8,"temperature":0}}]'

# --- clean timings ---
$PY src/speed.py --bs 32 --jobs '[
{"run":"runs/gen_ncm","name":"NCM","sampler":{"temperature":1.0}},
{"run":"runs/gen_ncm","name":"NCM","sampler":{"temperature":0.4}},
{"run":"runs/gen_ncm","name":"NCM","sampler":{"temperature":0}},
{"run":"runs/gen_ncm","name":"NCM","sampler":{"soft":true}},
{"run":"runs/gen_ncm","name":"NCM","sampler":{"temperature":0,"max_levels":6}},
{"run":"runs/gen_maskgit","name":"MaskGIT","sampler":{"steps":8,"temperature":1.0}},
{"run":"runs/gen_maskgit","name":"MaskGIT","sampler":{"steps":8,"temperature":0.4}},
{"run":"runs/gen_maskgit","name":"MaskGIT","sampler":{"steps":4,"temperature":1.0}},
{"run":"runs/gen_maskgit","name":"MaskGIT","sampler":{"steps":16,"temperature":1.0}},
{"run":"runs/gen_maskgit","name":"MaskGIT","sampler":{"steps":32,"temperature":1.0}},
{"run":"runs/gen_maskgit","name":"MaskGIT","sampler":{"steps":1,"temperature":0}},
{"run":"runs/gen_ncm_ar2","name":"NCM-AR","sampler":{"temperature":1.0},"slow":true}]'

$PY src/analyze.py

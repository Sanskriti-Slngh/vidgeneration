#!/bin/zsh
# Follow-up stage B (after the critique). Each model is evaluated on validation (1024 videos) right after it
# trains. Every step first waits until no other memory-heavy job (another session's ollama runs) is active.
source runs/lib.sh
while [[ ! -f runs/.stageA_done ]]; do sleep 5; done   # start after stage A

# 1. MaskGIT with the same number of training videos as NCM (72k), not the same wall-clock
TRAIN runs/gen_maskgit_4500 $PY src/train_gen.py --model maskgit --tok runs/tok_single --steps 4500 --out runs/gen_maskgit_4500
EV --split val --jobs '[
{"run":"runs/gen_maskgit_4500","name":"MaskGIT (72k videos)","sampler":{"steps":8,"temperature":1.0}},
{"run":"runs/gen_maskgit_4500","name":"MaskGIT (72k videos)","sampler":{"steps":8,"temperature":0.4}},
{"run":"runs/gen_maskgit_4500","name":"MaskGIT (72k videos)","sampler":{"steps":8,"temperature":0}}]'

# 2. NCM + MaskGIT refinement inside each level (tests within-level independence directly)
TRAIN runs/gen_ncm_mask $PY src/train_gen.py --model ncm_mask --tok runs/tok_joint --steps 4500 --out runs/gen_ncm_mask
for i in {1..5}; do G; $PY src/reveal_curve.py --runs runs/gen_ncm_mask runs/gen_maskgit > results/reveal_curve.log 2>&1 && break; sleep 20; done
EV --split val --jobs '[
{"run":"runs/gen_ncm_mask","name":"NCM-mask","sampler":{"temperature":1.0,"steps":1}},
{"run":"runs/gen_ncm_mask","name":"NCM-mask","sampler":{"temperature":1.0,"steps":2}},
{"run":"runs/gen_ncm_mask","name":"NCM-mask","sampler":{"temperature":1.0,"steps":4}},
{"run":"runs/gen_ncm_mask","name":"NCM-mask","sampler":{"temperature":1.0,"steps":8}},
{"run":"runs/gen_ncm_mask","name":"NCM-mask","sampler":{"temperature":0.4,"steps":8}},
{"run":"runs/gen_ncm_mask","name":"NCM-mask","sampler":{"temperature":0,"steps":1}},
{"run":"runs/gen_ncm_mask","name":"NCM-mask","sampler":{"temperature":0,"steps":8}}]'

# 3. Spatial-only hierarchy: every level keeps all 10 frames (InfinityStar / VideoAR-style), only space is coarsened
TRAIN runs/tok_space $PY src/train_tok.py --schedule space --steps 8000 --out runs/tok_space
TRAIN runs/gen_ncm_space $PY src/train_gen.py --model ncm --tok runs/tok_space --steps 4500 --out runs/gen_ncm_space
EV --split val --jobs '[
{"ref":"recon","tok":"runs/tok_space","name":"recon (space-only tokenizer)"},
{"run":"runs/gen_ncm_space","name":"NCM space-only","sampler":{"temperature":1.0}},
{"run":"runs/gen_ncm_space","name":"NCM space-only","sampler":{"temperature":0.4}},
{"run":"runs/gen_ncm_space","name":"NCM space-only","sampler":{"temperature":0}},
{"run":"runs/gen_ncm_space","name":"NCM space-only","sampler":{"soft":true}}]'

# 4. Deterministic bounces (one possible future): NCM vs MaskGIT, same 72k training videos each
TRAIN runs/gen_ncm_det $PY src/train_gen.py --model ncm --tok runs/tok_joint --det --steps 4500 --out runs/gen_ncm_det
TRAIN runs/gen_maskgit_det $PY src/train_gen.py --model maskgit --tok runs/tok_single --det --steps 4500 --out runs/gen_maskgit_det
EV --split val_det --jobs '[
{"ref":"copy_last","name":"copy-last (det)"},
{"ref":"recon","tok":"runs/tok_joint","name":"recon multiscale (det)"},
{"ref":"recon","tok":"runs/tok_single","name":"recon single-scale (det)"},
{"run":"runs/gen_ncm_det","name":"NCM (det)","sampler":{"temperature":1.0}},
{"run":"runs/gen_ncm_det","name":"NCM (det)","sampler":{"temperature":0.4}},
{"run":"runs/gen_ncm_det","name":"NCM (det)","sampler":{"temperature":0}},
{"run":"runs/gen_maskgit_det","name":"MaskGIT (det)","sampler":{"steps":8,"temperature":1.0}},
{"run":"runs/gen_maskgit_det","name":"MaskGIT (det)","sampler":{"steps":8,"temperature":0.4}},
{"run":"runs/gen_maskgit_det","name":"MaskGIT (det)","sampler":{"steps":8,"temperature":0}}]'

# 5. NCM with as many training videos as the original MaskGIT (160k): does more training close the gap?
TRAIN runs/gen_ncm_10k $PY src/train_gen.py --model ncm --tok runs/tok_joint --steps 10000 --out runs/gen_ncm_10k
EV --split val --jobs '[
{"run":"runs/gen_ncm_10k","name":"NCM (160k videos)","sampler":{"temperature":1.0}},
{"run":"runs/gen_ncm_10k","name":"NCM (160k videos)","sampler":{"temperature":0.4}},
{"run":"runs/gen_ncm_10k","name":"NCM (160k videos)","sampler":{"temperature":0}},
{"run":"runs/gen_ncm_10k","name":"NCM (160k videos)","sampler":{"soft":true}},
{"run":"runs/gen_ncm_10k","name":"NCM (160k videos)","sampler":{"temperature":0,"max_levels":6}}]'
echo done

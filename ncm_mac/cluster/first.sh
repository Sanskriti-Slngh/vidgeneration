# First GPU job: is the port right, how fast is training, and experiment 2 on the models trained on the Mac.
set -e
mkdir -p results
$PY -m pytest -q tests 2>&1 | tail -3
$PY cluster/bench_train.py 2>&1 | grep -v -i warn || true
$PY src/evaluate.py --split test --n_fvd 2048 --n_ssim 256 --k 10 --bs 256 --skip_done --out results/h200_check.jsonl --jobs '[
{"run":"runs/gen_ncm_10k","name":"NCM (160k videos)","sampler":{"temperature":1.0,"soft":true,"soft_from":3}},
{"run":"runs/gen_ncm_10k","name":"NCM (160k videos)","sampler":{"temperature":1.0}},
{"run":"runs/gen_maskgit","name":"MaskGIT","sampler":{"steps":8,"temperature":1.0}}]' 2>&1 | grep '^{' | cut -c1-260
[ -f assets/probe_nets.pt ] || $PY src/train_probe.py --steps 4000
H='"sampler":{"random_levels":[0,1,2]}'; A='"sampler":{"temperature":1.0}'; S='"sampler":{"random_levels":[]}'
$PY src/probe_eval.py --controls --jobs "[
{\"run\":\"runs/gen_ncm_10k\",\"name\":\"NCM 160k, first 3 random\",$H},{\"run\":\"runs/gen_ncm_10k\",\"name\":\"NCM 160k, all random\",$A},{\"run\":\"runs/gen_ncm_10k\",\"name\":\"NCM 160k, fully soft\",$S},
{\"run\":\"runs/gen_ncm\",\"name\":\"NCM 72k, first 3 random\",$H},{\"run\":\"runs/gen_ncm\",\"name\":\"NCM 72k, all random\",$A},
{\"run\":\"runs/gen_maskgit\",\"name\":\"MaskGIT 160k, 8 steps T=1\",\"sampler\":{\"steps\":8,\"temperature\":1.0}},
{\"run\":\"runs/gen_maskgit\",\"name\":\"MaskGIT 160k, 8 steps T=0.7\",\"sampler\":{\"steps\":8,\"temperature\":0.7}},
{\"run\":\"runs/gen_maskgit\",\"name\":\"MaskGIT 160k, 32 steps T=1\",\"sampler\":{\"steps\":32,\"temperature\":1.0}},
{\"run\":\"runs/gen_maskgit_4500\",\"name\":\"MaskGIT 72k, 8 steps T=1\",\"sampler\":{\"steps\":8,\"temperature\":1.0}}]" 2>&1 | grep -v -i warn

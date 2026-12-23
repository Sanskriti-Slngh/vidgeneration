#!/bin/zsh
# Clean timings for the settings added on 2026-12-19. Starts when queue_soft.sh has exited; nothing else may use the GPU.
source runs/lib.sh
while pgrep -f 'zsh runs/queue_(final|soft)[.]sh' > /dev/null; do sleep 10; done
[[ -f runs/.soft_done ]] || exit 1
G
N='"run":"runs/gen_ncm_10k","name":"NCM (160k videos)"'; M='"run":"runs/gen_maskgit","name":"MaskGIT"'; D='"run":"runs/gen_maskgit_4500","name":"MaskGIT (72k videos)"'
$PY src/speed.py --jobs "[
{$N,\"sampler\":{\"temperature\":1.0}},{$N,\"sampler\":{\"temperature\":0.4}},{$N,\"sampler\":{\"temperature\":0}},{$N,\"sampler\":{\"soft\":true}},{$N,\"sampler\":{\"temperature\":0,\"max_levels\":6}},
{$M,\"sampler\":{\"steps\":8,\"temperature\":0.7}},{$M,\"sampler\":{\"steps\":8,\"temperature\":1.0,\"soft\":true}},{$M,\"sampler\":{\"steps\":8,\"temperature\":0.4,\"soft\":true}},{$M,\"sampler\":{\"steps\":1,\"temperature\":0,\"soft\":true}},
{$D,\"sampler\":{\"steps\":8,\"temperature\":1.0}},{$D,\"sampler\":{\"steps\":8,\"temperature\":0.4}},{$D,\"sampler\":{\"steps\":8,\"temperature\":0}}]" 2>&1 | grep '^{'

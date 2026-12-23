#!/bin/zsh
# After queue_hybrid.sh: do the hybrid samples vary like the true futures do? Then a clean timing (nothing else on the GPU).
source runs/lib.sh
while pgrep -f 'zsh runs/queue_hybrid[.]sh' > /dev/null; do sleep 3; done
[[ -f runs/.hybrid_done ]] || exit 1
G
N='"run":"runs/gen_ncm_10k","name":"NCM (160k videos)"'; M='"run":"runs/gen_maskgit","name":"MaskGIT"'
H() { print -r -- "{$N,\"sampler\":{\"temperature\":1.0,\"soft\":true,\"soft_from\":$1}}" }
$PY src/diversity.py --jobs "[{$N,\"sampler\":{\"temperature\":1.0}},{$N,\"sampler\":{\"temperature\":1.0,\"soft\":true}},$(H 1),$(H 2),$(H 3),$(H 4),{$M,\"sampler\":{\"steps\":8,\"temperature\":1.0}},{$M,\"sampler\":{\"steps\":8,\"temperature\":0.7}},{$M,\"sampler\":{\"steps\":32,\"temperature\":1.0}}]" 2>&1 | grep -v -i warn
$PY src/speed.py --jobs "[$(H 2),$(H 3)]" 2>&1 | grep '^{'
touch runs/.diversity_done

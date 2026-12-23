#!/bin/zsh
# NCM's best score uses "soft decisions" (the decoder gets the expected code vector). Give MaskGIT the same option,
# and score MaskGIT's best many-step settings on the test set too. Starts when queue_final.sh has exited.
source runs/lib.sh
while pgrep -f 'zsh runs/queue_final[.]sh' > /dev/null; do sleep 10; done
M() { print -r -- "{\"run\":\"runs/gen_maskgit\",\"name\":\"MaskGIT\",\"sampler\":$1}" }
D() { print -r -- "{\"run\":\"runs/gen_maskgit_4500\",\"name\":\"MaskGIT (72k videos)\",\"sampler\":$1}" }
N() { print -r -- "{\"run\":\"runs/gen_ncm_10k\",\"name\":\"NCM (160k videos)\",\"sampler\":$1}" }
S1='{"steps":1,"temperature":0,"soft":true}'; S8='{"steps":8,"temperature":1.0,"soft":true}'; S84='{"steps":8,"temperature":0.4,"soft":true}'; S80='{"steps":8,"temperature":0,"soft":true}'
EV --split val --jobs "[$(M $S1),$(M $S8),$(M $S84),$(M $S80),$(D $S1),$(D $S8),$(D $S84),$(D $S80)]"
EV --split val --jobs "[$(N '{"soft":true,"max_levels":6}'),$(N '{"temperature":0.6}')]"
EV --split test --n_fvd 2048 --k 10 --jobs "[$(M $S8),$(M $S84),$(M '{"steps":16,"temperature":1.0}'),$(M '{"steps":32,"temperature":1.0}'),$(M '{"steps":8,"temperature":0.7}')]"
EV --split test --n_fvd 2048 --k 1 --jobs "[$(M $S1)]"
touch runs/.soft_done
echo "soft evaluations done $(date)"

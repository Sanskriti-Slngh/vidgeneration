#!/bin/zsh
# Last step of the follow-ups (2026-12-19). Waits for the follow-up queue to exit (one GPU job at a time), then:
#  1. validation: does the longer-trained NCM now generate fine levels that help? (true coarse levels given)
#  2. test set: the longer-trained NCM and the equal-data MaskGIT, same protocol as the headline table.
source runs/lib.sh
while pgrep -f 'zsh runs/queue_followup_(fix|b)[.]sh' > /dev/null; do sleep 10; done
[[ -f runs/gen_ncm_10k/final_val.json ]] || { echo "$(date) queue ended without gen_ncm_10k" >> runs/followup_failures.log; exit 1 }
L() { print -r -- "{\"run\":\"runs/gen_ncm_10k\",\"name\":\"NCM (160k videos)\",\"sampler\":$1}" }
for k in 4 6; do EV --split val --oracle_levels $k --jobs "[$(L '{"temperature":0}'),$(L '{"temperature":1.0}')]"; done
D() { print -r -- "{\"run\":\"runs/gen_maskgit_4500\",\"name\":\"MaskGIT (72k videos)\",\"sampler\":$1}" }
EV --split test --n_fvd 2048 --k 10 --jobs "[$(L '{"temperature":1.0}'),$(L '{"temperature":0.4}'),$(D '{"steps":8,"temperature":1.0}'),$(D '{"steps":8,"temperature":0.4}'),$(D '{"steps":8,"temperature":0}')]"
EV --split test --n_fvd 2048 --k 1 --jobs "[$(L '{"temperature":0}'),$(L '{"soft":true}'),$(L '{"temperature":0,"max_levels":6}')]"
touch runs/.final_done
echo "final evaluations done $(date)"

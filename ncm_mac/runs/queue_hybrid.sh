#!/bin/zsh
# Can NCM give varied futures at close to its soft-decision quality? Sample levels < soft_from at T = 1, soft decisions
# for the rest (no retraining). Tuned on validation. Starts when queue_fewstep.sh has exited.
source runs/lib.sh
while pgrep -f 'zsh runs/queue_fewstep[.]sh' > /dev/null; do sleep 5; done
N() { print -r -- "{\"run\":\"runs/gen_ncm_10k\",\"name\":\"NCM (160k videos)\",\"sampler\":{\"temperature\":1.0,\"soft\":true,\"soft_from\":$1}}" }
EV --split val --jobs "[$(N 1),$(N 2),$(N 3),$(N 4),$(N 6)]"
EV --split test --n_fvd 2048 --k 10 --jobs "[$(N 1),$(N 2),$(N 3),$(N 4)]"
touch runs/.hybrid_done

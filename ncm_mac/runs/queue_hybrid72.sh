#!/bin/zsh
# Is it the decoding alone? The mixed setting (first levels random, rest soft) on the NCM trained on 72k videos.
source runs/lib.sh
N() { print -r -- "{\"run\":\"runs/gen_ncm\",\"name\":\"NCM\",\"sampler\":{\"temperature\":1.0,\"soft\":true,\"soft_from\":$1}}" }
EV --split val --jobs "[$(N 2),$(N 3)]"
EV --split test --n_fvd 2048 --k 10 --jobs "[$(N 3)]"

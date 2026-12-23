#!/bin/zsh
# Fair speed comparison: MaskGIT (160k videos) with few steps at lower temperatures, tuned on validation.
source runs/lib.sh
M() { print -r -- "{\"run\":\"runs/gen_maskgit\",\"name\":\"MaskGIT\",\"sampler\":{\"steps\":$1,\"temperature\":$2}}" }
EV --split val --jobs "[$(M 4 0.7),$(M 4 0.4),$(M 4 0),$(M 2 0.4),$(M 2 0)]"

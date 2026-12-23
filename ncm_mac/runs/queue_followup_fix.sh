#!/bin/zsh
# 2026-12-19: multi-step MaskGIT decoding was really one pass (NaN Gumbel noise; fixed in src/generators.py).
# Redo every affected evaluation first, then carry on with stage B (finished steps are skipped, training resumes).
source runs/lib.sh
J() { print -r -- "{\"run\":\"$1\",\"name\":\"$2\",\"sampler\":{\"steps\":$3,\"temperature\":$4}}" }
M=runs/gen_maskgit; N=runs/gen_maskgit_4500; N2="MaskGIT (72k videos)"
EV --split val --jobs "[$(J $M MaskGIT 8 1.0),$(J $M MaskGIT 1 1.0),$(J $M MaskGIT 8 0.4),$(J $M MaskGIT 8 0),$(J $M MaskGIT 1 0)]"
EV --split val --jobs "[$(J $N $N2 8 1.0),$(J $N $N2 8 0.4),$(J $N $N2 8 0)]"
touch runs/.fix_part1_done
Q=runs/gen_ncm_mask
EV --split val --jobs "[{\"run\":\"$Q\",\"name\":\"NCM-mask\",\"sampler\":{\"temperature\":1.0,\"steps\":8}},{\"run\":\"$Q\",\"name\":\"NCM-mask\",\"sampler\":{\"temperature\":1.0,\"steps\":2}},{\"run\":\"$Q\",\"name\":\"NCM-mask\",\"sampler\":{\"temperature\":1.0,\"steps\":4}},{\"run\":\"$Q\",\"name\":\"NCM-mask\",\"sampler\":{\"temperature\":0.4,\"steps\":8}},{\"run\":\"$Q\",\"name\":\"NCM-mask\",\"sampler\":{\"temperature\":0,\"steps\":8}}]"
touch runs/.fix_part2_done
EV --split val --jobs "[$(J $M MaskGIT 4 1.0),$(J $M MaskGIT 16 1.0),$(J $M MaskGIT 32 1.0),$(J $M MaskGIT 8 0.7)]"
EV --split test --n_fvd 2048 --k 10 --jobs "[$(J $M MaskGIT 8 1.0),$(J $M MaskGIT 8 0.4),$(J $M MaskGIT 8 0),$(J $M MaskGIT 1 0)]"
touch runs/.fix_part3_done
# Control: same confidence-based selection, but the model never sees the codes it kept ("blind")
EV --split val --jobs "[{\"run\":\"$Q\",\"name\":\"NCM-mask\",\"sampler\":{\"temperature\":1.0,\"steps\":8,\"blind\":true}},{\"run\":\"$M\",\"name\":\"MaskGIT\",\"sampler\":{\"temperature\":1.0,\"steps\":8,\"blind\":true}}]"
# MaskGIT on 72k videos got only 3 decoding settings against NCM's 12: add two
EV --split val --jobs "[$(J $N $N2 16 1.0),$(J $N $N2 8 0.7)]"
touch runs/.fix_part4_done
# Space-only NCM scored almost the same at every temperature: which levels cause that? Also gives it the same
# "stop early" settings the time-and-space NCM had. Skipped until the model exists.
if [[ -f runs/gen_ncm_space/gen.pt ]]; then
  S() { print -r -- "{\"run\":\"runs/gen_ncm_space\",\"name\":\"NCM space-only\",\"sampler\":$1}" }
  EV --split val --oracle_levels 1 --jobs "[$(S '{"temperature":0}'),$(S '{"temperature":1.0}')]"
  EV --split val --oracle_levels 4 --jobs "[$(S '{"temperature":0}')]"
  EV --split val --jobs "[$(S '{"temperature":0,"max_levels":6}'),$(S '{"temperature":0,"max_levels":5}')]"
  touch runs/.fix_part5_done
fi
zsh runs/queue_followup_b.sh

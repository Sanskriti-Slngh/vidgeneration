#!/bin/zsh
# Experiments 2 and 3 (2026-12-19) on the Mac. 2: trajectory and digit identity scored separately. 3: every choice of random levels.
source runs/lib.sh
R() {  # run until success; exit code 75 = gave way to another job on purpose
  local fails=0 rc
  while (( fails < 4 )); do
    G; "$@" 2>&1 | grep -v -i -E "warn|rms_norm"; rc=$pipestatus[1]
    (( rc == 0 )) && return 0
    (( rc == 75 )) || { fails=$((fails + 1)); sleep 10 }
  done
  echo "$(date) giving up on $*" >> runs/exp23_failures.log; return 1
}
[[ -f assets/probe_nets.pt ]] || R $PY src/train_probe.py --steps 3000 || exit 1
J() { print -r -- "{\"run\":\"runs/$1\",\"name\":\"$2\",\"sampler\":$3}" }
R $PY src/probe_eval.py --n 256 --k 10 --controls --jobs "[
$(J gen_ncm_10k 'NCM 160k, first 3 random' '{"random_levels":[0,1,2]}'),$(J gen_ncm_10k 'NCM 160k, all random' '{"temperature":1.0}'),$(J gen_ncm_10k 'NCM 160k, fully soft' '{"random_levels":[]}'),
$(J gen_maskgit 'MaskGIT 160k, 32 steps T=1' '{"steps":32,"temperature":1.0}'),$(J gen_maskgit 'MaskGIT 160k, 8 steps T=1' '{"steps":8,"temperature":1.0}'),$(J gen_maskgit 'MaskGIT 160k, 8 steps T=0.7' '{"steps":8,"temperature":0.7}'),
$(J gen_ncm 'NCM 72k, first 3 random' '{"random_levels":[0,1,2]}'),$(J gen_ncm 'NCM 72k, all random' '{"temperature":1.0}'),$(J gen_maskgit_4500 'MaskGIT 72k, 8 steps T=0.4' '{"steps":8,"temperature":0.4}'),$(J gen_maskgit_4500 'MaskGIT 72k, 8 steps T=1' '{"steps":8,"temperature":1.0}')]" && touch runs/.exp2_done
# first k levels random; one level random; all but one random
R $PY src/factorial.py --run runs/gen_ncm_10k --only 0,255,7,1,2,4,8,16,32,64,128,3,15,31,63,127,254,253,251,247,239,223,191 && touch runs/.exp3_core_done
R $PY src/factorial.py --run runs/gen_ncm_10k && touch runs/.exp3_all_done

# Shared helpers for the follow-up queues. Another session on this Mac runs ollama jobs (~7.5 GB) on and off;
# every step waits until they are gone, and a step that crashes (out of memory) is retried, resuming from ckpt.pt.
cd /Users/sanskritisingh/experiments/ncm
PY=.venv/bin/python
G() { zsh runs/wait_for_memory.sh > /dev/null }
# TRAIN <out_dir> <command...> : until the run has written its final file, wait for memory and (re)start it.
# Exit code 75 = it gave way to another job on purpose; only real crashes count towards the limit.
TRAIN() {
  local out=$1 fails=0 rc; shift
  while (( fails < 8 )); do
    [[ -f $out/final_val.json || -f $out/final_eval.json ]] && return 0
    G; "$@" --polite >> $out.log 2>&1; rc=$?
    (( rc == 0 || rc == 75 )) || { fails=$((fails + 1)); sleep 10 }
  done
  echo "$(date) giving up on $out" >> runs/followup_failures.log
}
# EV <evaluate.py args...> : same; jobs that already finished are skipped
EV() {
  local fails=0 rc
  while (( fails < 5 )); do
    G; $PY src/evaluate.py --polite --skip_done --n_fvd 1024 --n_ssim 256 --k 1 "$@" >> results/followup_eval.log 2>&1; rc=$?
    (( rc == 0 )) && return 0
    (( rc == 75 )) || { fails=$((fails + 1)); sleep 10 }
  done
  echo "$(date) giving up on eval $*" >> runs/followup_failures.log
}

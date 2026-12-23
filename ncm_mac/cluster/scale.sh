# Scaling study. Every run = one (method, size, number of training videos). Finished runs are skipped; stopped ones resume.
# usage (inside job.sbatch): source cluster/scale.sh; T ncm M 500 3e-4        -> runs/s_ncm_M_500k_lr3e-4
set -e
mkdir -p results
typeset -A DIM=([S]="256 6 4" [M]="512 8 8" [L]="768 12 12") 2>/dev/null || declare -A DIM=([S]="256 6 4" [M]="512 8 8" [L]="768 12 12")
TOK() { [ "$1" = ncm ] && echo runs/tok_joint || echo runs/tok_single; }
# T method size thousand_videos lr [seed] [batch]
T() {
  local m=$1 z=$2 kv=$3 lr=$4 seed=${5:-0} b=${6:-64}
  local out=runs/s_${m}_${z}_${kv}k_lr${lr}$([ "$b" != 64 ] && echo _b$b)$([ "$seed" != 0 ] && echo _seed$seed)
  set -- ${DIM[$z]}
  [ -f $out/final_val.json ] && { echo "have $out"; return 0; }
  echo "== train $out $(date)"
  $PY src/train_gen.py --model $m --tok $(TOK $m) --D $1 --layers $2 --heads $3 --batch $b --lr $lr --seed $seed --steps $((kv * 1000 / b)) \
    --warmup $((b == 64 ? 1000 : 500)) --workers 7 --ckpt_every 1000 --val_every 5000 --out $out > $out.log 2>&1 || { tail -20 $out.log; return 1; }
  tail -1 $out/final_val.json; $PY -c "import json;r=json.load(open('$out/final_val.json'));print('$out',r['val_loss'],r['val_ce'],round(r['train_sec']/60,1),'min')"
}
# EVAL run_dir: decoding settings are chosen on validation (1,024 videos); the test set gets the same list.
EVAL() {
  local r=$1 j n
  n=$(basename $r)
  if [[ $n == *ncm* ]]; then
    j=$($PY -c "import json;print(json.dumps([dict(run='$r',name='$n',sampler=s) for s in ([dict(random_levels=list(range(8)))]+[dict(random_levels=list(range(k))) for k in (0,1,2,3,4,5)]+[dict(temperature=0),dict(temperature=0.7)])]))")
  else
    j=$($PY -c "import json;print(json.dumps([dict(run='$r',name='$n',sampler=dict(steps=s,temperature=t)) for s,t in ((1,0),(4,0.7),(8,1.0),(8,0.7),(8,0.4),(16,1.0),(16,0.7),(32,1.0),(32,0.7))]))")
  fi
  $PY src/evaluate.py --split val --n_fvd 1024 --n_ssim 0 --bs 256 --skip_done --out results/scale.jsonl --jobs "$j" 2>&1 | grep '^{' | cut -c1-200
  $PY src/evaluate.py --split test --n_fvd 2048 --n_ssim 256 --k 10 --bs 256 --skip_done --out results/scale.jsonl --jobs "$j" 2>&1 | grep '^{' | cut -c1-200
}

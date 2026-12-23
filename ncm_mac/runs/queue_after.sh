#!/bin/zsh
# Runs after queue_core.sh: does NCM improve much with 2x training? (continue gen_ncm for 4500 more steps)
cd /Users/sanskritisingh/experiments/ncm
while pgrep -f queue_core.sh >/dev/null; do sleep 30; done
echo "$(date '+%H:%M:%S') start gen_ncm_2x"
.venv/bin/python src/train_gen.py --model ncm --tok runs/tok_joint --init runs/gen_ncm --warmup 100 --lr 3e-4 --steps 4500 --out runs/gen_ncm_2x > runs/gen_ncm_2x.log 2>&1
echo "$(date '+%H:%M:%S') done gen_ncm_2x"

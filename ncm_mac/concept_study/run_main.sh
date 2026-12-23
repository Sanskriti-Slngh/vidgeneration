#!/bin/zsh
cd /Users/sanskritisingh/experiments/ncm
.venv/bin/python concept_study/codelength.py --seeds 0 1 2 2>&1 | grep --line-buffered -v -i "warn\|rms_norm" > concept_study/results/main.log
exit $pipestatus[1]

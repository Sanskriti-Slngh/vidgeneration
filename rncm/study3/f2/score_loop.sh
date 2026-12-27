#!/bin/bash
# CPU scoring of F2 std items as they finish (protocol §2.1); exits when all 10 Phase 2 conditions are scored or skipped
PY=/i/tiyavideoproj/vidgeneration/errorsource/venv/Scripts/python.exe
J=/i/tiyavideoproj/vidgeneration/rncm/study3/f2/f2_jobs.py
L=/i/tiyavideoproj/vidgeneration/rncm/runs/s3/f2
cd /i/tiyavideoproj/vidgeneration
while true; do
  left=0
  for S in 40 41; do for c in seq20_T1.00 par4_T0.85 par4_T0.70 seq20_T0.85 seq20_T0.70; do
    d=$L/GLAT_s${S}_$c
    if [ -f $d/SKIPPED_budget ] || [ -f $d/DONE_score ]; then continue; fi
    left=1
    if [ -f $d/DONE_gen ]; then CUDA_VISIBLE_DEVICES=-1 $PY $J score --dir GLAT_s${S}_$c > $L/score_s${S}_$c.log 2>&1; fi
  done; done
  [ $left = 0 ] && break
  sleep 30
done
echo "scoring finished $(date)"

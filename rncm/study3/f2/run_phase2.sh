#!/bin/bash
# F2 Phase 2 runner for one seed (PROTOCOL_F2.md §2: job order seq T1.0, par4 T0.85, par4 T0.7, seq T0.85, seq T0.7)
S=$1
PY=/i/tiyavideoproj/vidgeneration/errorsource/venv/Scripts/python.exe
J=/i/tiyavideoproj/vidgeneration/rncm/study3/f2/f2_jobs.py
L=/i/tiyavideoproj/vidgeneration/rncm/runs/s3/f2
cd /i/tiyavideoproj/vidgeneration
[ -f $L/profile_s$S/profile.json ] || $PY $J profile --seed $S > $L/profile_s$S.log 2>&1
for c in "seq20 1.0" "par4 0.85" "par4 0.7" "seq20 0.85" "seq20 0.7"; do
  set -- $c
  $PY $J std --seed $S --sched $1 --T $2 > $L/std_s${S}_$1_T$2.log 2>&1
done
echo "phase2 seed $S finished $(date)"

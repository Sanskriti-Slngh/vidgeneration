#!/bin/sh
# full CGC diagnostic run (PROTOCOL_CGCDIAG.md): 6 models in sequence; no model starts once the ledger reaches 0.9 h
PY=/i/tiyavideoproj/vidgeneration/errorsource/venv/Scripts/python.exe
cd /i/tiyavideoproj/vidgeneration/rncm
export RNCM_THREADS=2
for a in C0_s40 C0_s41 SGSS_s40 SGSS_s41 LAT40SG_s40 LAT40SG_s41; do
  h=$($PY -c "import json;print(json.load(open('results/s3/cgcdiag/gpu_ledger.json'))['total_h'])")
  if $PY -c "import sys;sys.exit(0 if float('$h')>=0.9 else 1)"; then echo "STOP: ledger $h h >= 0.9"; break; fi
  echo "== $a (ledger $h h) $(date +%T)"
  $PY study3/cgcdiag/cgc_diag.py --arm $a 2>&1 | grep -v "UserWarning\|warnings.warn\|rms_norm"
done
echo "ALL DONE $(date +%T)"

#!/bin/zsh
# Follow-up stage A (after the critique): overfit sanity check; decoder sensitivity (first 22 jobs already done:
# runs/jobs_corrupt.json, results/corrupt_eval.log); fully random / near-miss fine levels vs NCM's generated ones.
source runs/lib.sh
TRAIN runs/overfit_ncm $PY src/train_gen.py --model ncm --tok runs/tok_joint --fixed 128 --steps 2000 --warmup 200 --out runs/overfit_ncm
for i in {1..5}; do G; $PY src/overfit_check.py --run runs/overfit_ncm > results/overfit_check.log 2>&1 && break; sleep 20; done
EV --split val --jobs '[
{"ref":"recon","tok":"runs/tok_joint","name":"corrupt multiscale, fine levels","tag":"corrupt_fine","corrupt":{"p":1.0,"levels":[6,7],"mode":"random"}},
{"ref":"recon","tok":"runs/tok_joint","name":"corrupt multiscale, fine levels","tag":"corrupt_fine","corrupt":{"p":1.0,"levels":[4,5,6,7],"mode":"random"}},
{"ref":"recon","tok":"runs/tok_joint","name":"corrupt multiscale, fine levels","tag":"corrupt_fine","corrupt":{"p":1.0,"levels":[6,7],"mode":"near"}},
{"ref":"recon","tok":"runs/tok_joint","name":"corrupt multiscale, fine levels","tag":"corrupt_fine","corrupt":{"p":1.0,"levels":[4,5,6,7],"mode":"near"}},
{"ref":"recon","tok":"runs/tok_single","name":"corrupt single-scale","tag":"corrupt","corrupt":{"p":1.0,"levels":null,"mode":"near"}}]'
touch runs/.stageA_done
echo done

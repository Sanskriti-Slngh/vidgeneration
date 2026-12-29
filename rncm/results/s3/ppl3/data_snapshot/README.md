# PPL-3 data snapshot (2026-12-28 21:3x PST, pushed on request, mid-tier)

A copy of every small PPL-3 output so far: files under 3 MB from `runs/s3/ppl3/` and `runs/s3/eval/P3_*`. It leaves out
chunk files, model checkpoints (`ckpt.pt`, `gen*.pt`) and the 86 MB `fwd2.pt` sample tensors; those stay local under `rncm/runs/`
(gitignored). Paths below mirror the originals.

These are raw outputs, not analysis. `p3_analyze.py` has not been run on them. No verdict has been computed.

State at snapshot time:
- Trainings finished: C0ST_s40, C0ST_s41, LAT40SG_s41 (`gen_<arm>/log.jsonl`, `config.json`, `final_eval.json`).
- LAT40SG_s40: crashed at step ~4500 (ledger-file race, `train_LAT40SG_s40.crash1.log`). Checkpoint at step 4000 kept
  locally; not resumed yet.
- Primary evaluations done and scored: C0ST_s40, LAT40SG_s41 (`eval/<arm>/`, `runs/s3/eval/P3_<arm>__dev3t/`).
  Not run: C0ST_s41, LAT40SG_s40.
- ctxdep (direct context dependence) done for LAT40, C0, GLAT, DP, CA, CB, CAB at both seeds, except CA_s40, which hit
  its wall limit (`eval/<arm>/ctxdep.pt`).
- cost (generator calls / FLOPs / latency): `results/s3/ppl3/cost.json`.
- Phase 4 (compact, flatcalls, p3short): not run.
- Ledger 6.857 of 8.0 union GPU-hours (`results/s3/ppl3/gpu_ledger.json`).

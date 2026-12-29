# PPL-3 data snapshot (final, 2026-12-28 after the budget stop)

A copy of every small PPL-3 output: files under 3 MB from `runs/s3/ppl3/` and `runs/s3/eval/P3_*` (stored under `run_outputs/`, because `.gitignore` ignores any `runs/` folder). It leaves out chunk
files, model checkpoints (`ckpt.pt`, `gen*.pt`) and the 86 MB `fwd2.pt` sample tensors; those stay local under
`rncm/runs/` (gitignored). Paths mirror the originals with `runs/` renamed `run_outputs/`.

- **Analysis:** `results/s3/ppl3/p3_analysis.json`. **Report:** `study3/ppl3/REPORT_PPL3.md`.
- **Trainings:** all four complete (`gen_<arm>/log.jsonl`, `config.json`, `final_eval.json`, `tput.jsonl`).
- **Primary evaluations:** complete for C0ST_s40 / s41 and LAT40SG_s41. LAT40SG_s40 has every part except p3
  (coordination; stopped at the budget), scored under `_partial` markers.
- **ctxdep:** every PPL-2 prior arm and both new arms, at both seeds.
- **Phase 4:** not run.
- **Scheduler, pause controller and test logs:** `sched.log`, `pause_state.json` (in results), `test_pause_R.log`, `test_rt*.log`.

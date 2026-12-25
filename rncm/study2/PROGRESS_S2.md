# Study 2 progress log

## 2026-12-25: design phase (no GPU)

- Read Study 1 (commit 938a0eb): the report, the prereg, the code and the raw results.
- CPU-only audit analyses `audit/a1`–`a4` on Study 1's saved outputs and its dev pool. No Study 1 file was modified.
  - A2 hit 11 native CPU crashes on this VM. It resumed from cached chunks under `tools/supervise.py`.
  - The crash entries are in `audit/cpu_crash_log_audit.jsonl`; `results/cpu_crash_log.jsonl` was restored to its committed state.
- Literature review: about 21 papers read in part, through a fetch tool that returned roughly 40k characters verbatim plus a summary of the rest. Read status is tagged in LITERATURE.md.
- Design documents written: AUDIT, LITERATURE, NOVELTY, ARCHITECTURE, HYPOTHESES, EXPERIMENT_ROADMAP, DECISION_TREE, COMPUTE, RISKS, README (executive summary).
- GPU ledger unchanged at 13.93 h. No training, no download, the final pool untouched.
- **Stopped for reviewer approval.**

## 2026-12-25: reviewer approval of a modified 12 GPU-h plan; preregistration

- Approved: modified 12 GPU-h plan (36 / 72 h not approved); pools dev2, det2, mcal2; confirm2 and Study 1 final sealed.
- Preregistration written **before any Study 2 experiment**: `rncm/prereg/S2.md` (D1 coarse-dependence diagnostic with
  H-A…H-D and repair-mechanism labels; attribution screen H1–H6, H3b; controlled H9 and consequence-class CI_fine; H0;
  seed-noise rule; reviewer's priority order; safeguards). Amendment headers added to HYPOTHESES, EXPERIMENT_ROADMAP,
  DECISION_TREE, COMPUTE (provisional estimate §6).
- Deviation from the design documents, made before any result: new tokenizer arms train on Study 1's data stream
  (identical data to A and B), and all 240k generators share one stream / seed, to match training data as the reviewer asked.

## 2026-12-25: implementation (S2-0) and launch

- Preregistration commit: **892bd6e** (before any experiment). Code / tests: 347e61c, a2b683a, c216798.
- S2-0 passed:
  - unit tests (`results/s2/unit_tests.json`);
  - resume equivalence for B_res, A_ovr, the hierarchical generator and the fine-only generator (`results/s2/resume_repro.json`);
  - profiling and FLOPs (`profile.json`, `flops_arms.json`);
  - 200-step smoke runs of every arm and generator mode;
  - a 1,500-step collapse check (B, B_flat, B_res: no collapse; the usage of 1 at 200 steps was a short-schedule artifact);
  - D1 smoke on 256 contexts (GPU + CPU stages).
- Pools built: det2 512 (all fully determined), dev2 2,048, mcal2 512.
- Scheduler launched at ledger 0.49 h: D1 on B, tokenizers B_flat and A_att first.
- Implementation choices fixed **before any result is read** (not in the prereg text, no threshold affected):
  - **MES reference value:** comparisons of an A-family arm with A use A_ref240's value; comparisons with B use B_ref240's;
    the H1 main effects use A_ref240's value; D1 uses DET_gen of the same arm (as prereg).
  - **Holm-adjusted CIs:** bootstrap p-values (two-sided, share of resamples on the other side of 0, ×2), step-down order,
    and each test's CI at level 1 − α/(m − rank + 1).
  - **Scoring is chunked** (256 contexts; 32 for COV) because native CPU crashes are frequent during scoring (about 20 per
    scoring job).
  - **H6 data source:** H6 uses Study 1's A and B generators on det2 (job h6_S1A / h6_S1B); the 240k arms get the same
    table as a secondary readout.
- Process error, corrected: a supervisor started by hand without the Study 2 environment appended 17 crash entries to
  Study 1's `results/cpu_crash_log.jsonl`. They were moved to `results/s2/cpu_crash_log.jsonl`, and the Study 1 file was
  restored with git.

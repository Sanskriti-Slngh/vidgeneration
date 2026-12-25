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

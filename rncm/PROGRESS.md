# R-NCM: progress log

This file is the index of the research directory. It records every completed step, every decision and the preregistration hashes.

## Documents (v3)

| file | content |
|---|---|
| `REVIEW_RESPONSE.md` | **the user's 10 criticisms, with verdicts, evidence and changes**, plus the measured limits of the new metrics |
| `ARCHITECTURE.md` | Part A: critical review, including the GAZER/RMDM comparison (§A9) and the remaining hypothesis H-EF (§A10). Part B: the v3 design |
| `EXPERIMENT_ROADMAP.md` | protocol, E0, study 1 (arms A/B/C/D), conditional later studies |
| `DECISION_TREE.md` | branches; [auto] vs [USER] |
| `COMPUTE.md`, `compute.py` | v2 calculator, audit of v1 (`compute_v1.py`, kept) |
| `RISKS.md` | v2 risks plus v3 additions |
| `RESEARCH_CONTRIBUTIONS.md` | novelty kept separate by kind: architecture, objective, protocol |
| `LITERATURE.md` | v2 review plus §10 (v3 reading) |
| `tools/` | `gibbs_exact.py`, `info_terms.py`, `swap_select.py`, `metrics.py`, `splits.py`, `validate_metrics.py`, `coverage_ceiling.py`, `run_retry.py` |
| `tests/` | `test_gibbs_exact.py` (9 tests), `test_info_terms.py` (5), `test_swap_select.py` (6), `test_metrics_splits.py` (5) |
| `results/` | `gibbs_exact.json`, `info_terms.json`, `metric_validation.json`, `coverage_ceiling.json`, `compute.json`, `compute_v1.json`, `cpu_crash_log.jsonl` |

## Log

### 2026-12-23 (a): v2 planning. Commit b3113a0

The literature review, the critical review and the roadmap v2. Stage-S request: 89 GPU-h. **Not approved by the user.**

### 2026-12-23 (b): v3 after the user's review (CPU only)

**Verdicts.** All 10 criticisms were checked and confirmed (REVIEW_RESPONSE.md). Two further problems were found:
- `probe.track` mis-orders digits after crossings (8.3% of frames);
- v2's "final" seed was the used `ncm_mac` test pool.

**Exact and unit checks** (all pass, on CPU). Interpreter exit segfaults afterwards; this is the torch environment defect, T13.

| tool | result |
|---|---|
| `gibbs_exact.py` | 9 tests |
| `info_terms.py` | 5 tests |
| `swap_select.py` | 6 tests |
| `metrics.py` and `splits.py` | 5 tests |

**Metric validation** on the `metric_cal` pool, 512 contexts, thresholds from one half, rates on the other:

| metric | result |
|---|---|
| ILL | false alarms 1.2%; 88–96% detection between 4.4 and 8.7 px from legality; 100% beyond |
| IDN | swaps 92.7% detected (old metric 0); morphs 29% (**unresolved, deferred**) |
| coverage ceiling | K = 16, M = 64: 0.72 at ε = 4 px |

The metric debugging was timeboxed at the user's request. Deferred: morph detection, a tracker for blurred generated frames, FVD checks.

**Literature.** Read: Li & Cai, EB-Sampler, Goyal et al., ReMDM, RMDM, GAZER, Li & Shen; HMAR from search. SCAN is blocked.
- Withdrawn: "first fine-to-coarse revision" and "distribution-preserving revision".
- Remaining hypothesis: H-EF (ARCHITECTURE.md §A10).

**Compute.** `compute.py` v2: E0 + study 1 = 13.2 GPU-h (FLOP estimate). Requested cap 16 GPU-h.

**Process.** No GPU work was launched. No file outside `rncm/` was changed. The torch CPU convolution defect is logged in `results/cpu_crash_log.jsonl`: 21 of 22 attempts crashed.

## Status

| item | status |
|---|---|
| AP0: E0 + study 1, cap 16 GPU-h | **awaiting user approval** |
| E0 (CPU parts) | metrics, samplers, information terms, selection and splits done; simulator, leakage, overfit and profiling remain |
| study 1, S2 and later | not started |

## Preregistration hashes

None yet. `prereg/E0.md` and `prereg/S1.md` are hashed here before their GPU parts start.

## Earlier lines (closed, preserved)

| line | outcome |
|---|---|
| frozen-NCM correction | closed (`../ncm_bidir/REPORT_adaptive.md`) |
| ncm_bidir | stopped at G3 |
| A-NCM | plan never approved |
| R-NCM v2 | superseded by v3 (git b3113a0) |

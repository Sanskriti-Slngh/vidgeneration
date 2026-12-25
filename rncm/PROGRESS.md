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

### 2026-12-23 (c): E0 executed (approved: E0 + study 1, cap 16 GPU-h)

**User approval**, 2026-12-23: E0 and study 1, implementation and training, capped at 16 GPU-h. D's generator is always trained. Pause only for design changes, failed gates or budget increases.

**New code.**

| file | role |
|---|---|
| `simcoupled.py` | the coupled simulator |
| `models.py` | tokenizers A / Q, AOGen, samplers |
| `train_tok.py`, `train_gen.py` | tokenizer and generator training |
| `probes.py` | information probes |
| `s1_tokdiag.py` | tokenizer diagnostics |
| `s1_eval.py` | generation evaluation |
| `s1_report.py` | report and figures |
| `evalmetrics.py` | metrics on generated futures |
| `e0_checks.py` | E0 checks |
| `profile_s1.py` | throughput profiling |
| `build_evalsets.py` | dev and metric_cal evaluation sets |
| `tools/ledger.py` | GPU-hour ledger: union of job intervals, hard stop at 16 h |
| `tools/supervise.py` | restarts a job after a native crash |
| `prereg/S1.md` | the study-1 preregistration |

**E0 results.**

| item | result |
|---|---|
| simulator | χ² vs `make_batch` over 200k videos each (Holm p 0.16 / 0.37 / 0.73): pass. Coupling exact on 10k pairs per kind. 0 held-out pairs in 10⁶ draws. Truth and references legal under the new 11-layer graphs |
| leakage | AO output bit-identical under masked-code swaps; zero gradient on masked-only codes; decoders depend on codes only; Gumbel tables reproducible; every 16-pass sampler uses exactly 16 passes: pass |
| metric re-check (GPU, 1,024 metric_cal) | ILL false alarms 1.56%, IDN 0.90% (limit 2.5%): pass |
| FVD sanity (dev) | real vs real 22.9 < copy-last 383.6: pass |
| profiling | fp16 (bf16 4–8× slower on Turing). Projection 12.6 GPU-h + probes, ≤ 16: no scaling; A0 admissible |
| overfit | **FAIL as implemented (`results/e0_checks.json`, verdict unchanged).** First attempt, ~1.5k steps: A 19.5, B 20.0, C 18.2 dB. Re-run to the 8k-step cap declared before seeing the result: A 31.8, B 37.9 dB (pass). **C 29.68 dB** on the members of its 64 training pairs, which is what `e0_checks.py` measures for C, so below 30. Other parts pass: C reaches 34.1 dB on its 64 single videos; swap error 0.21 px (floor 0.39 + 1); AO recovers 100% of codes at r = 0.5. **Chain stopped; user decision needed** |

**Implementation fixes found in E0** (bugs or instrument repairs; no criterion changed).

1. **Legality geometry.** `probe.Truth`'s graph contains the velocity drawn at frame 4, which the context does not show. The graphs and references now start before frame 4's wall check (instrument repair).
2. **Arm A grid.** Every level is upsampled to the (10, 8, 8) latent.
3. **Forward s = 4** used 15 passes (G0 skipped a step). Now at least one token per pass.
4. **Q tokenizers (B/C/D) did not learn.** Training stalled at the mean frame; even without the quantizer the loss was flat for 400 steps, and with it every group collapsed to one code within 50 steps. Diagnosed step by step (`runs/e0/debug_q*.py`):
   - a decoder that attended to the encoder features directly did learn;
   - so the cause was content-free queries (all tokens began with the mean feature) plus commitment-driven collapse.

   Fixes, all shared by B, C and D:
   - **positional prior.** Each query, and each token key on the decoder side, adds the Fourier position of a cell of A's level grid.
   - **content initialization.** Each query starts from the encoder latent area-pooled to its cell, plus its learned embedding.
   - **cosine codebook.** ℓ2-normalized codes.
   - **quantizer warm-up.** Continuous until step min(1000, total / 5), then data-initialized codes.
   - **dead-code restarts.** Threshold 1e-3; A gets the same rule.

   With these the loss falls steadily and code usage recovers. **These change how the Q tokenizer starts (its inductive bias), not what it is trained for.** They are reported for the user's review (prereg/S1.md §4).
5. **Native crashes.** This VM's crashes also occur in pure Python (a dict insert in `probe._graph`), not only in CPU convolutions. Mitigations:
   - evaluation graphs are built in cached chunks;
   - long jobs run under `tools/supervise.py`.

## Status

| item | status |
|---|---|
| AP0: E0 + study 1, cap 16 GPU-h | **approved 2026-12-23** |
| E0 | all items pass except the overfit gate: C 29.68 dB on its pair members, criterion > 30 dB. **Verdict FAIL preserved** |
| reviewer decision (2026-12-24) | reviewer-approved exploratory continuation of study 1 (prereg/S1.md §7); tokenizer modifications accepted, spatial initialization treated as an architectural modification |
| pre-training changes | resume equivalence (RNG + simulator state in checkpoints; check PASS), identity-aware swap outcomes, held-out reconstruction and locality readouts, ledger records every attempt |
| study 1 | **complete 2026-12-25 03:03** (exploratory; E0 overfit and D-TECH FAIL preserved); report `REPORT_S1.md`; stopped at AP1 |
| S2 and later | not started |
| GPU ledger | 1.56 h of 16 at training start (E0 1.52 h + resume check) |

## Preregistration hashes

- `prereg/S1.md` (with §7, the 2026-12-24 decision): sha256 `7dce3fbb02f677bdf40c5577a4f569f60015771a7b5938f25d59b6311ff260ae`, hashed before S1a training. Later additions to that file go in new sections only.

## Earlier lines (closed, preserved)

| line | outcome |
|---|---|
| frozen-NCM correction | closed (`../ncm_bidir/REPORT_adaptive.md`) |
| ncm_bidir | stopped at G3 |
| A-NCM | plan never approved |
| R-NCM v2 | superseded by v3 (git b3113a0) |

## Study 1 log (2026-12-24)

- **14:25** S1a started: tokenizers A and B concurrently (each under `tools/supervise.py`, `SUPERVISE_GPU=1`). Two concurrent jobs: 0.215 / 0.235 s per step vs 0.272 s for one step of each in sequence.
- **Bug fixed (diagnostics).** `s1_tokdiag.py`, `probes.py` and `s1_eval.py` imported `train_gen` by name and got `ncm_mac/src/train_gen.py` (which `models.py` puts first on `sys.path`). They now load rncm's file by path. Found by a smoke run of the diagnostics on the E0 C tokenizer (`results/s1/tokdiag_C_e0smoke.json`, a code check, not a result).
- **Memory fix and restart.** The new held-out pair reconstruction in the training evaluation decoded 256 videos at once in fp32; the caching allocator then held 23.4 GB of the shared 24 GB GPU. The evaluation now decodes in chunks of 64 and empties the cache. A and B were stopped just after their step-7,000 and step-6,000 checkpoints and resumed (RNG-exact resume); the steps redone after the checkpoints count in the ledger.
- **Tokenizer ceiling items.** `s1_eval.py` adds `sim_truth` (simulator videos) and `recon_truth` (the arm's tokenizer reconstruction of the same videos; COV/PREC on 16 fresh simulator futures of contexts 0..255 rendered with the context glyphs, identical across arms). `s1_report.py` reports per-context generator − ceiling gaps and compares them between arms (secondary).
- **Intervention examples.** `s1_tokdiag.py` saves `fig_swap_<arm>.png` (first 6 held-out single-intervention pairs: a, b, swap, decode a).
- **Bug fixed (evaluation).** `s1_eval.py` encoded all 2,048 dev contexts in one call (> 20 GiB). It now encodes in chunks of 256. Found by a reduced-size smoke run of `s1_eval` gen + score on the E0 overfit generator (`runs/s1/smoke_eval.py`; all items, scoring, dp checks, corrective information and edits ran).
- **Metric floor on dev (limitation, no threshold change).** Simulator truth scored through the detector: ILL 2.9% on dev contexts 0..1023 (0.0% with exact positions; flagged worst deviations 4.4–8.5 px vs tolerance 4.361), vs 1.56% false alarms on metric_cal in E0 (difference p ≈ 0.06). The `sim_truth` item reports this floor next to every arm.
- **Report curves** now plot PSNR from L0, L0–1, L0–2 and all levels, usage of every level, perplexity, held-out pair reconstruction; rows re-executed after a resume are counted once.
- **16:26–17:29** A, B, C finished; D started 16:26; tokdiag A, B done; probes A started.
- **17:39 STOP: technical gate D-TECH.** C's held-out pairs: share degenerate **0.862** (> 0.5). Chain stopped, the user decides (prereg/S1.md §8). Ledger 4.81 h.
- **Train/eval mismatch ruled out** (`runs/s1/diag_swap_gap.py`, `results/s1/dtech_swap_gap.json`): on 512 pairs, swap PSNR vs b 21.1–21.2 dB and recon 25.2–25.3 dB identically for train vs test digits, train vs eval mode, fp16 vs fp32; the training loss path gives l_swap 0.068, the value training reached. C's swap loss was optimized to ~0.07 BCE, which is ~21 dB: the objective plateaued far from accurate swaps.
- **Collapse flag artifact.** `swap_select.diagnostics` sets collapse_flag when both kinds' typical selected sets are empty (Jaccard of two empty sets = 1.0). Maximum token load is 0.20 (C) / 0.23: no dump token. The flag is not a gate; recorded, code unchanged.
- **Decision (user): continue study 1 as exploratory** (prereg/S1.md §9). D-TECH FAIL preserved; no retraining of C, no architecture change, A0 not run. Added `gen_budget{g}` / `recon_budget{g}` items, budget / predictability tables and cross-arm figures (`s1_eval.py`, `s1_report.py`; smoke-tested on the E0 overfit generator). Scheduler resumed with `--continue_after_dtech`.
- **Memory (shared GPU).** Generators A and B hold about 6 GB each after encoding 512 validation videos in one call at start-up (all three running jobs are this study's). `train_gen.py` now encodes in chunks of 128 and empties the cache after start-up and after each validation, for the generators started later (C, D); A and B were left running (no result changes; memory use only).
- **22:20 Reordered: generator evaluations before probes.** Probes A took 90 min on the shared GPU (two 200k-video probes plus ~4,300 masked passes); the scheduler queued all probes before the evaluations, which would have delayed the primary readouts past 02:00. The probes feed only the H-EF signature (not promotable after D-TECH). The scheduler was stopped (its jobs kept running), probes B (11 min in) and C (1 min in) were stopped, and the scheduler restarted with probes last and a check that skips jobs already running (process command lines). Probes B and C re-run at the end; their partial intervals stay in the ledger. probes_A completed (`results/s1/probes_A.json`).
- **02:20 Evaluations complete for A–D**; `s1_report.py` made resumable (disk cache for bootstraps and Frechet distances: this VM's native crashes hit numpy LAPACK / indexing at random) and run; `REPORT_S1.md` drafted. Post-hoc decoder-robustness test (`runs/s1/decoder_robustness.py`, `results/s1/posthoc_decoder_robustness.json`) explains C/D's generation failure. Probes B, C, D still running.
- **03:03 Study 1 complete.** All scheduled jobs done (probes B 02:25, C 02:54, D 03:03). GPU ledger **13.93 h of 16**. Report re-run with probes; `REPORT_S1.md` final. The preregistered H-EF signature rule is met mechanically for C vs D via TC_1, but C's and D's TC estimates are negative (impossible for true TC), so it is recorded as an estimator artifact; H-EF not promoted (D-TECH FAIL preserved). Stopped at AP1; nothing further launched.

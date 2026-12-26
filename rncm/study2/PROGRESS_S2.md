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

### H0 metric validity: result (2026-12-25 15:32; CPU, mcal2 n = 512); criteria from prereg section 6, unchanged
- **False alarms: pass.** Every appearance-only degradation with sharpness ratio ≥ 0.35 stays within 10% for both metrics.
  - ILL: blur0.5 −0.8 pp, blur1.0 +1.6, ghost +1.4, morph0.2 +0.2, morph0.4 −0.2.
  - IDN: blur0.5 0.0, blur1.0 −0.2, ghost +0.8.
- **Blur outside the valid range.** Blur ≥ 1.5 has sharpness ratio 0.30 or lower, below the 0.35 limit, and both metrics
  saturate there (ILL 0.97–1.00, IDN 0.87–1.00, det_px 8.8–11.4).
  - So ILL and IDN are uninterpretable for any arm or condition whose sharpness ratio is < 0.35. The report shows sharpness
    next to every ILL / IDN value.
- **Detection: FAIL on three faults.**
  - ILL detects a single-frame 8 px jitter in only 41% of videos (miss 59%; 6 px: 4%). It detects a frozen frame in only
    2.5% (miss 97%).
  - IDN detects a digit swap in 92% (pass) but morph α = 0.8 in only 16% (miss 84%).
- **Consequence (prereg section 6: restrict the metric's use; no threshold changed):**
  - ILL is a valid **false-alarm-safe** legality measure but is **insensitive to isolated single-frame position faults and
    to freezes**. An ILL improvement or equivalence therefore cannot exclude such faults.
  - The report pairs ILL with DET (determined contexts) and jerk wherever single-frame errors matter (D1 repair curves, H9).
  - IDN detects swaps but not near-complete glyph morphs. IDN equivalence does not exclude identity drift by morphing.
- Bug found by the eval2 smoke job (16:04): with `--limit`, eval2 wrote its 256-context `sim_truth.pt` / `dev2_i3d_real.npy`
  to the cache shared with the full evaluations, which would then have reused them. Fixed: smoke runs use
  `runs/s2/eval/_smoke_shared/`, and the stray files were moved there. No full evaluation had run yet.
- 17:04: d1score_B hit the supervisor's restart cap (81 native CPU crashes, exit 0xC0000005, in about 1 h). The crashes
  of the two parallel CPU jobs occur at the same moments, so the cause looks system-wide. Scoring resumes per chunk, so
  the CPU-job restart caps were raised to 2,000 (the wall limits still bound the jobs) and the job was requeued.
  No result is affected.

### Tokenizers trained (dev2 256-video eval; PSNR at prefixes up to levels 0, 1, 2, 3)
- B_flat (2.77 h wall): 11.59 / 12.12 / 14.66 / **29.37** dB; usage 620 / 973 / 1024 / 1024.
- A_att (3.09 h wall): 15.76 / 17.84 / 20.57 / **24.65** dB; usage 622 / 958 / 1023 / 1024.
  Its VQ loss ran higher than A's (about 4 vs 1). The step-1 loss was identical to A, as zero-init requires.
- For reference, Study 1 final evals (Study 1 dev pool, so not exactly comparable):
  - A: 15.20 / 15.91 / 18.70 / 22.04 dB.
  - B: 16.12 / 18.39 / 22.08 / 26.29 dB.
- B_ref240 sanity check: dev2 fwd2 ILL 0.507, IDN 0.783. This is consistent with Study 1 B's 240k checkpoint of its 480k
  schedule (ILL 0.476, IDN 0.737, Study 1 pool). The gap to Study 1's final B (ILL 0.360) is the shorter schedule fixed by
  the prereg.

### D1 results (Study 1 A and B: complete; B_ref240 core: complete). Preregistered rules, applied by s2_analyze.py
- Holm family {U, M, Rnd} × {A, B}. Values are px improvements on det2, with MES = 10% of DET_gen.
  - A: DET_gen 2.59 px.
    - U = +0.66 [Holm CI 0.54, 0.79]: supported.
    - M = −0.18 [−0.25, −0.11]: equivalent. Masking the coarse prefix slightly *reduces* the error.
    - Rnd = +1.29 [1.11, 1.47]: supported.
  - B: DET_gen 1.70 px.
    - U = +0.21 [0.14, 0.30]: supported.
    - M = −0.09 [−0.14, −0.04]: equivalent.
    - Rnd = +0.63 [0.53, 0.74]: supported.
- Plan following (dev2, 2,002 free contexts; altvalid prefix at k = 1):
  - A: PFR C3 = 0.64 [0.61, 0.66], C3g 0.42, C1 0.06.
  - B: PFR C3 = 0.81 [0.79, 0.83], C3g 0.79, C1 0.015.
  - The 1,646 "far" contexts, where the alternative future is > ε from the recorded one, give the same picture.
- Context following (det2, other-context prefix):
  - A: CF = 0.49 [0.44, 0.54].
  - B: CF = 0.84 [0.81, 0.88].
- Labels:
  - A: H "mixed" (U supported but M equivalent: no H-A, H-B or H-C). Mechanism **USE-NO-COMPENSATE**.
  - B: H "mixed". Mechanism **USE-AND-COMPENSATE**.
  - B_ref240 (240k-schedule generator, its own family): U inconclusive, M equivalent, Rnd inconclusive, PFR 0.23
    [0.21, 0.25], CF 0.95. Label **H-C influential but redundant**, mechanism MIXED. H-D awaits B_fine (H3b).
- Analysis made resumable (per-part pickles under results/s2/analysis_parts; run under supervise.py). The plain run
  segfaulted repeatedly; the supervised run needed 35 attempts.
- 19:27, launch order only: the B_res and A_ovr tokenizers, the two longest jobs, now launch before the short
  evaluation / generator jobs. The original order would have started B_res after about 1.5 h of short jobs, lengthening
  the critical path and leaving GPU slots idle. No item, schedule, criterion or budget priority changed.

### 21:30 interim analysis (references, B_fine, D1 on A_ref240)
- **REF gate:** B_ref240 better than A_ref240 on ILL by 0.36 [0.34, 0.38]: supported (ILL 0.507 vs 0.867).
- **D1 on A_ref240:**
  - DET_gen 3.52. U +1.01 supported. M −0.10 equivalent. Rnd +1.52 supported.
  - PFR C3 0.31, CF 0.40.
  - Labels: mixed / USE-NO-COMPENSATE.
- **H3b:** B_ref240 vs B_fine is **supported**.
  - ILL +0.24 [0.21, 0.27]; DET +0.88 px; COV +0.17.
  - IDN −0.06 (inconclusive; B_fine slightly better).
- **H-D (rule):** M equivalent for B_ref240, and B_ref240 better than B_fine, so **supported**.
- **Caveat from the preregistered null-plan control.** B_ref240 decoded with the same null coarse plan as B_fine
  (B_ref240-null) vs B_fine: ILL +0.03, DET +0.14, COV +0.02. All are inconclusive or equivalent, so B_ref240's advantage
  over B_fine **mostly disappears**.
  - B_fine's handicap is largely the decoder: the true fine codes decoded with the null coarse plan give PSNR 20.9 dB and
    ILL 0.114, against 26.3 dB and 0.021 with the true coarse codes.
  - So H3b / H-D measure "generating coarse codes the decoder needs", not necessarily "the coarse plan helps generate the
    fine level".

### 23:30 B_flat, A_att results, and an A_att failure audit
- **H3:** B_ref240 vs B_flat is supported on every metric (ILL +0.27, IDN +0.15, DET +0.89 px, COV +0.24).
- **D1 on B_flat:** H-B / IGNORE.
  - U equivalent, M equivalent, Rnd supported; PFR 0.08, CF 0.88.
  - B_flat's fine levels ignore its (meaningless) first groups, as designed.
- **B_flat generator:** ILL 0.77, IDN 0.94, DET 2.87, COV 0.46, FVD 504. Recon of the truth is the best of any arm
  (29.3 dB, ILL 0.020).
- **H5 (rule):** "supported (capacity does not explain B)", with closure −0.29 [−0.35, −0.24].
  - But A_att is far *worse* than A_ref240: ILL 0.97 vs 0.87, DET 9.55 vs 3.79 px, COV 0.08 vs 0.39.
  - The A_att generator failed, so H5 says little about capacity. Reported as such.
- **A_att audit (not preregistered; a diagnostic to rule out a bug):**
  - A_att's tokenizer reconstructs well (ILL 0.026, PSNR 24.6 dB).
  - Its generator's validation CE at 240k is 5.41 / 5.48 / 5.51 / 5.68 nats per level, against 4.60 / 4.06 / 3.93 / 4.25
    for A_ref240, so its codes are much harder to predict.
  - Same encode path as every arm (C.encode in train and eval), so no pipeline bug was found.
  - Code stability under 1/255 pixel noise (`study2/audit/code_stability.py` → `results/s2/code_stability.json`;
    finest level shown):

    | arm | A | A_ovr | A_T | B | A_att | B_flat | B_res |
    |---|---|---|---|---|---|---|---|
    | codes unchanged | 0.97 | 0.99 | 0.93 | 0.95 | 0.88 | 0.85 | 0.84 |

  - Marginal entropy is similar for all arms.
  - Unstable codes coincide with weaker generators for A_att and B_flat, but instability alone does not predict the
    size of A_att's failure. Observation only.
- **Process (the user saw Windows "instruction referenced memory" dialogs).**
  - These are the 0xC0000005 crashes of our CPU jobs: 570 so far today.
  - tools/supervise.py now sets SetErrorMode(NOGPFAULTERRORBOX), so supervised jobs no longer raise a dialog per crash.
- **00:15, priority guard.**
  - The scheduler's free-memory check skips the 8.4 GB H9 / H6 / evaluation jobs while 7.2 GB generators still fit. That
    let B_ctxA (item 8) and B_ref240 seed 41 (section 1.1, last) start ahead of H9 (item 7), with the ledger at 9.4 h.
  - Seed 41 was stopped after 2 minutes (my own job), and now depends on H9, H6 and every arm's evaluation having been
    generated, so it cannot take budget from a higher-priority item. B_ctxA kept running.
  - The interrupted attempt's open ledger entry was closed at its real end (0.032 h, counted) so the watchdog does not
    keep extending it. Its partial log was kept as `log_interrupted_0015.jsonl`.
- **00:40, budget gate for seed 41, fixed before its decision point.**
  - Measured: generators take about 1.35 h; evaluation, scoring and D1-core take about 0.3 h.
  - The seed-41 run therefore needs about 1.6 union-h. It launches only if, when its other dependencies are met, the live
    ledger plus 1.6 h is ≤ 11.8 h (the watchdog's launch stop). The marker `runs/s2/allow_s41` is created then.
  - Otherwise it is not started, because it would be terminated at 12.0 h with nothing usable. The seed-noise rule
    (prereg 1.1) is then reported as unmeasured, and decoder adaptation (item 9) does not run (it needs ≥ 1.0 h after
    seed 41).

### 01:30 analysis (A_T, A_ovr, H6 done; B_res scoring, H9, B_ctxA evaluation pending)
- **H2 (temporal resolution) is rejected.** A_T closure is −0.23 [−0.29, −0.17].
  - A_T is worse than A_ref240: IDN, DET and COV are harmful; ILL is inconclusive.
  - fwd2 ILL 0.95, DET 6.8 px, COV 0.22.
- **A_ovr (A's grids, override composition instead of residual)** is the strongest arm measured so far.
  - fwd2: ILL 0.437, IDN 0.474, DET 2.03 px, COV 0.76, FVD 219.
  - B_ref240: ILL 0.507, IDN 0.783, DET 1.98, COV 0.70, FVD 344.
  - A_ref240: ILL 0.867, IDN 0.769, DET 3.79, COV 0.39, FVD 394.
  - Preregistered H1 (composition vs aggregation main effects) awaits B_res's scoring.
- **H6 (natural-error compounding, Study 1 generators) is supported.**
  - Ratio of full-sample error to the worst single level: A 1.53 [1.48, 1.58] (≥ 1.3), B 1.06 [1.05, 1.07] (≤ 1.15).
- **Status:** ledger 10.55 h. The seed-41 budget gate will not open: 10.55 + 1.6 > 11.8.

### 02:00 reviewer audit (post hoc, CPU only, saved measurements; no preregistered verdict revised)
- **Holm.** The earlier classify() read each rank-level CI (α/(m − rank + 1)) on its own and did not stop at the first
  non-rejection.
  - Now: step-down adjusted p-values, p_holm(i) = max_{j≤i} min(1, (m − j + 1) p(j)). Supported / harmful require a Holm
    rejection.
  - The old rule is kept as `class_interval_only`. Re-run over every family: **no class changed**.
- **Completeness.**
  - Every scored array has the expected context count (det2 512, dev2 2,048, COV 256).
  - 625 cached chunks were checked: none is older than the item it scores.
  - Spot re-scoring of three items (d1/B det2 masked, d1/B_ref240 dev2 other, eval/A_ovr fwd2; one 256-context chunk
    each, ILL / IDN / DET) reproduced the stored values exactly.
  - Missingness: ILL 0 everywhere; DET 2.05% on dev2 for every arm; IDN 0.7–13.9% (undeterminable identities), varying by
    arm and condition. Reported per metric.
- **Tokenizer gate (prereg 4.2) was not enforced in code.** See `results/s2/posthoc.json` → `tokenizer_gate`, and
  REPORT_S2.md.
- **Post hoc coarse-information analysis:** `study2/audit/posthoc_s2.py` → `results/s2/posthoc.json`.

## 02:20 2026-12-26: H9 generation done; duplicate-launch guard for the manual scoring runs
- h9_B finished (0.70 h wall), h9_A finished (0.69 h wall). d1core_B_ctxA started at 02:05 (live 11.26 h). This is the last GPU job; seed 41 stays gated (no allow_s41).
- score_B_res and score_B_ctxA were started manually at about 01:55 to use spare CPU. The scheduler still listed them as pending and would have started duplicates writing the same files when a CPU slot freed. `runs/s2/failed/score_{B_res,B_ctxA}` now hold **skip markers (not failures)**, so the scheduler passes over them. A watcher removes each marker once its DONE_score exists.
- CPU is at 100% (16 cores), so H9 scoring is not started by hand. It runs in the scheduler's order after d1score_A_ovr / d1score_B_res.

## 02:30 2026-12-26: scheduler bookkeeping fix (live total counted CPU jobs)
- All GPU work is done. Ledger: 11.425 h, the authoritative union of every GPU-holding process.
- **Bug.** `s2_sched.live_total` added [launch, now] for *every* running job, CPU-only scoring included. Those jobs run with
  CUDA_VISIBLE_DEVICES=-1 and open no ledger Job.
  - The scheduler's "live" total therefore rose at wall-clock rate during CPU-only scoring: 11.44 → 11.60 h in 10 minutes.
  - It would have reached the 12.0 h hard stop at about 02:50, killing the CPU scoring (H9, D1) and exiting.
  - The cap itself was never in danger: the GPU was idle.
- **Fix** (`study2/s2_sched.py`): `live_total` counts only `kind == "gpu"` running jobs. The cap (12.0), the stop-launch
  threshold (11.8) and the ledger are unchanged.
- **Restart.**
  - Stopped only the scheduler processes (PIDs 21156 / 26476), not their children. d1score_A_att and d1score_A_ovr keep
    running under their supervisors.
  - Wrote skip markers (`runs/s2/failed/d1score_{A_att,A_ovr}`, not failures) so the restarted scheduler cannot launch
    duplicates. A watcher removes each marker once its DONE_score exists.
  - The restarted scheduler (02:27) reports live 11.425 h = ledger. It started d1score_B_res and h9score_B. Seed 41 stays
    gated (no allow_s41).

## 04:20 2026-12-26: CI_fine scoring made resumable
- d1score_B_ctxA finished at 04:13 (manual run; its skip marker was removed).
- **h9score_B stalled.** No progress from 03:26 to 04:14 in the final CI_fine stage.
  - The IDN pass over 57,880 position-equivalent candidates (226 batches of 256) was **not cached**, so it could only
    finish within one crash-free process.
  - This VM's native CPU crashes hit every 8–80 s, and every restart also reloaded the 2.4 GB `ci_gen.pt`.
- **Fix** (`study2/h9_ci.py`):
  - one cached `.npy` per batch, written atomically;
  - `torch.load(..., mmap=True)` for `ci_gen.pt`.
- Same computation, batching and order as before; scoring code and criteria unchanged. After the fix, 37 of 227 batches
  finished in about 3 minutes.

## 04:45–05:30 2026-12-26: Study 2 complete
- h9score_B (04:35) and h9score_A (04:44) are done, so every authorized item is complete.
- Stopped my own scheduler at 04:44, since only the gated seed-41 jobs were left. Logged in sched.log.
- Final `s2_analyze.py` (analysis.json), `audit/posthoc_s2.py` (posthoc.json; completeness now covers H9: 703 items) and
  `make_figs_s2.py A B` (arms_fwd2.png, h9_{A,B}_det2.png).
- **Results added to REPORT_S2.md:**
  - H9 not supported: 7 of 8 cells equivalent; B full ILL +0.037 inconclusive (estimate < MES).
  - CI_fine (c) ≤ 0 with the CI including 0 in both arms, so the upward-revision precondition fails.
  - H1 supported by rule, but its B half is B_res, a near-chance generator (CE ≈ 6.3 nats at G1–G2).
  - H4 inconclusive.
  - D1-core for A_T, A_att, A_ovr, B_res, B_ctxA.
- **Post hoc observation:** every residual-sum tokenizer (A, A_att, A_T, B_res) gives a poor or near-chance 240k generator,
  and every non-residual one (B, A_ovr, B_flat) a usable one. Single seed.
- Final ledger: 11.425 union GPU-hours of 12.0. No further study is started.

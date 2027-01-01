# Approach D: preregistration (SD-HRC)

> **Post-result notice (added 2027-01-01, after D1).** D1 is complete: A PASS, A-SUFFICIENT not met, C1 PASS, C2 FAIL,
> reading **R2**. D3 was not run, and no generative improvement has been established. The outcome is recorded in
> **§10**, below everything else, and in `APPROACH_D_POSTMORTEM.md`. Nothing in §0–§9 was changed: they remain the
> record as written before the results (the original status lines below included).

- **Status:** APPROVED 2027-01-01 (option A, 1.90 union GPU-h; 2.20 after run 1; §0). Proposed 2026-12-31, branch `sd-approach-d`. Written after D0 (§15.4) and **before any Approach D
  training or result**.
- **D0b pilot:** the arm set, including the block-matched control as the primary structural control, was fixed and
  committed **before the D0b pilot's result was available**. D0b is an exploratory, untrained, CPU check; its result is
  appended to `APPROACH_D_DESIGN.md` §2 afterwards. D0b uses dev2 256..511, disjoint from the primary evaluation set.
- **What approval would start:** the approval marker `runs/hrc/SD_D_APPROVED` is NOT created. Nothing is launched.
- **Freezing:** on approval, every number in this file is frozen. No threshold, size, seed, key or rule may change
  after any D result.

## 0. Approval record and pre-result clarifications (added 2027-01-01, before any Approach D training or result)

**Approval.** On 2027-01-01 the user approved Approach D, option A, for up to **1.90 union GPU-hours**, with these
conditions (verbatim):
1. Preserve all preregistered thresholds.
2. Freeze the encoder and codebook exactly as specified.
3. Use the block-matched random graph as the primary control.
4. Keep the dense decoder identical across arms.
5. If the structural criterion fails, stop before adaptive training.
6. If structural success occurs but adaptive gates do not improve, report that honestly.
7. Do not automatically launch S4 or spend the remaining budget.

- **Ledger at approval:** 9.3672 union h. **D_LIMIT_H = 9.3672 + 1.90 = 11.2672 h**, enforced before every GPU
  phase and every GPU job (`hrc_sd_d.D_LIMIT_H`).
- **Condition 4** is implemented as the cross-decoding arm: every arm's plans (key 80_001) are realized by the same
  untouched SDd_s<seed> decoder.

**Clarification 1 (counting error, no design change).**
- §3 says recipe v2 gives "14 rows" per batch to A, B and P. The actual count is
  `hrc_loss.role_counts(32, v2)` = A 5 + B 5 + P 5 = **15** of 32.
- The defining rule, "the rows recipe v2 assigns to A, B and P", is implemented, so there are 15 plan rows. The
  plan-row weight w_plan = 3.0 is unchanged.

**Clarification 2 (D3 controller defect, found by the preregistered CPU test before any result).**
- `sd_d_adapt_constraint_cpu` (implementation plan §3, test 8) requires the Lagrangian to hold ADAPT's expected density
  within ±0.02 of 0.20 after 300 steps, on a toy with a loss favouring 0 edges.
- With the preregistered settings (logits +3/−3, η_μ = 0.05, gate LR 3e-3, AdamW), the test **fails**. Expected density
  goes 0.33 → 0.16 → 0.14 → 0.35 → 0.16 → 0.04 → 0.09 over 1,000 steps; μ oscillates between about +1.1 and −2.5.
  - Cause: dual ascent plus Adam momentum oscillates through the gate network's global `w` path.
  - The positive control (S1's price alone) collapses to density 0 by step 250, as S1 did.
  - The initial expected density is also 0.356, above the 0.30 ceiling: P(open) of a −3 logit is 0.198 for each of
    442 edges.
- Consequence: run as preregistered, ADAPT would very likely trip the §7.5 constraint stop or fail B-VALID (**B-FAIL**)
  because of the controller, not the hypothesis.
- **D1/D2 are unaffected.** D3 is blocked (the runner needs `runs/hrc/SD_D3_APPROVED`) until the user reviews a fix.
  No D3 setting is changed without that review.

**Amendment 1 (user-approved 2027-01-01, after run 1 and before any arm comparison was computed).**
- **Run 1.** Every arm at both seeds hit the §7.4 decoder-damage stop at step 250: video rec_full on discovery
  contexts was +39.3 to +39.7 nats (s40) and +28.7 to +29.1 (s41) above step 0. The rise was graph-independent.
  - It matches the early transient of S1's identical-LR fine-tune: SDd_s40 was +31 at step 500, then recovered to
    below its start by step 3,000.
  - Run 1 produced no evaluation. It is preserved in `results/hrc/sd_d/run1_safety_stop/` (commit 2950734).
- **Resumption.** Not possible: the stop fired before the step-250 checkpoint was written. No weights, optimizer,
  scheduler or RNG state exist. The trainer now writes `ckpt.pt` before each validation.
- **Amended §7.4** (the user's safeguards, verbatim):
  - "Move the decoder-damage decision to step 1,000. Don't stop simply because reconstruction temporarily increases
    during early training."
  - "Use the same final-step criterion for every arm: More than 10 nats worse than initialization: fail. Otherwise:
    proceed to the remaining evaluation."
  - "Keep numerical failures, NaNs and genuine implementation failures as immediate stop conditions."
  - Implementation: final-step video rec_full − step-0 video rec_full > 10 nats (discovery contexts) → FAILED: the
    model is kept but not evaluated, and its contrasts are None. Non-finite loss, encoder, graph or tokenizer hash
    change, and discovery-context leaks still abort at once.
- **Unchanged (user safeguard B):**
  - seeds 40 and 41;
  - the MEAS and RANDB graphs (same hashes);
  - the DENSE and EMPTY controls;
  - encoder freezing;
  - the training objective;
  - 1,000 steps and the data stream;
  - every threshold of §6;
  - the ADAPT rules (D3 is not approved).
- **Evaluation order (implementation only; no metric, set or key changes).** The RM-CE stage, which decides H-A, runs
  and is analyzed (`d1_rmce.json`) before generation. The structural question is therefore answered even if the budget
  stops before generation.

**Compute after run 1 (the user's rerun instruction, 2027-01-01: "Verify the 2.2-hour cap and overall 16-hour cap").**
- **Approach D allowance: 2.20 union h.** D_LIMIT_H = 9.3672 + 2.20 = **11.5672 h**.
- **Enforcement:**
  - before every GPU phase and every GPU job: ledger + estimate ≤ D_LIMIT_H;
  - during every D job: a job stops if the ledger exceeds D_LIMIT_H (exit 6, resumable). Training checks every 25 steps
    and saves `ckpt.pt` first. Evaluation checks after every batch or item; each item file is written only when complete,
    so a stop loses at most the item in progress, which the rerun recomputes.
  - The HRC ledger cap of 16.0 h is enforced independently by `tools/ledger.py`: a job cannot start at ≥ 16 h, and
    `tick()` raises `BudgetExceeded` above it.
- Run 1 used 0.28 h (ledger 9.6475 h). Remaining under D_LIMIT_H: 1.92 h.

**Disclosure: GPU use by CPU tests (found 2027-01-01 while re-running the tests).**
- The shared detector `evalmetrics.detect` always moves frames to CUDA. The CPU cross-decoding test and the CPU
  end-to-end evaluation smokes (before run 1) therefore ran the detector briefly on the GPU: seconds, a few hundred
  frames, outside the ledger.
- Fixed: on the CPU, detection now refuses. Tests use an explicit stub with constant detections, and every CPU test
  asserts that CUDA was never initialized. Real detections run only inside ledger-accounted GPU evaluation jobs,
  exactly as in S1.

**Implementation fixes from the final readiness review (2027-01-01, before the rerun; no design change).**
- The mid-job cap check of training and evaluation ran only inside a real ledger job, so no CPU test exercised it.
  Both scripts now accept `--test_ledger_h` (a fake ledger total; CPU only, refused on the GPU), which drives the same
  check. New tests: `sd_d_midjob_cap_train_cpu` and `sd_d_midjob_cap_eval_cpu`.
- Resume bug: `ckpt.pt` is written before the validation of its step, but a resumed run continued at the next step and
  skipped that validation. A resumed run now first runs a missing validation for its checkpoint step. Validation
  consumes no training randomness, so the training trajectory is unchanged. `sd_d_midjob_cap_train_cpu` checks that the
  validations and weights match an uninterrupted run.
- The evaluation's RM-CE swap item now also runs the cap check after each batch.
- The ledger holds four jobs from 2026-12-30/31 that were never closed (their processes no longer exist). `total()`
  counts each of them up to its last tick; every Approach D guard and the ledger's own 16 h check use `total()`.
- `sd_d_midjob_cap_train_cpu` first failed on its weight comparison (a 2-ulp relative bound copied from the 5-step
  resume test). A diagnostic showed two identical uninterrupted 26-step CPU runs differ in ~8e5 elements by up to
  1.19e-7, and the resumed run differed less (4.9e5 elements, same maximum). The test's tolerance is now 1e-6 absolute
  + 1e-6 relative (software-test tolerance set after that failure; no scientific threshold changed). It then passed.
- Integration smoke (`hrc/tests/sd_d_integration_smoke.py`, CPU): the real runner, phase list, parallel launcher and
  live ledger total (read only) launched the real scripts for the four arms at both seeds from the real SDd
  checkpoints and graphs, with arguments rewritten to CPU and tiny sizes. Launch order exact, all 16 jobs exit 0,
  budget checked before each of the six GPU phases, graphs / init / streams correct, RM-CE analysis before generation,
  status `complete_no_d3`, no ADAPT job, CUDA never initialized.

**Rerun approval (2027-01-01).** The user's words: "I approve launching Approach D training and RM-CE evaluation under
the existing 2.2 GPU-hour cap and 16-hour global cap. Proceed with: MEAS and RANDB, seeds 40 and 41. DENSE and EMPTY,
seeds 40 and 41. RM-CE evaluation and structural analysis. … One modification: pause the runner after RM-CE evaluation.
Do not automatically launch generation evaluation yet. First, verify the actual GPU generation and scoring path using a
small real GPU smoke test with the real detector, not stub detections. … Then wait for separate approval before full
generation evaluation. D3 and S4 remain unauthorized."
- Runner: a new gate `gate_gen` before `eval_D1_gen` needs `runs/hrc/SD_D_GEN_APPROVED`. Without it the runner stops
  after `d1_rmce.json` with status `rmce_complete_gen_awaiting_approval` (tested in `sd_d_budget_runner_cpu`).
- Generation smoke: `hrc/tests/sd_d_gen_gpu_smoke.py` calls the real GPU evaluation stage with the real detector, on
  the four trained seed-40 arms and 4 primary contexts. It writes into a separate root (`runs/hrc/sd_d_gensmoke`),
  then runs the real CPU score and analyze stages. Its output, `results/hrc/sd_d/gen_gpu_smoke.json`, is a path check,
  not a result. Ledger-accounted, estimate 0.05 h, inside the 2.20 h allowance.

## 1. Hypotheses

- **H-A (structural).** After identical fine-tuning with a frozen encoder, the model restricted to the measured
  graph (MEAS, ρ = 0.20) has lower held-out RM-CE than the same model restricted to a block-matched random graph of
  identical density (RANDB).
- **H-B (adaptive).** Learned gates, initialized at the measured graph and held at density 0.20 by a Lagrangian
  constraint (ADAPT), reach lower held-out RM-CE than the frozen measured graph, without degrading generation, and
  keep the density constraint.
- **H-C1 (generative non-inferiority).** Videos sampled with MEAS are not worse than with DENSE by more than 0.03 in
  LEGAL or VREF.
- **H-C2 (generative benefit of structure).** Videos sampled with MEAS are better than with RANDB *and* with EMPTY,
  under both self-decoding and cross-decoding.

## 2. Arms (both seeds 40 and 41; all start from SDd_s<seed>; all 1,000 steps)

| arm | stage | graph | status |
|---|---|---|---|
| MEAS | D1 | D0 `measured_0.20` of the seed (110 edges; top context-mean I on dev2 0..255) | confirmatory |
| RANDB | D2 | block-matched random: MEAS's exact counts in the z¹→z¹, z¹→z², z²→z¹, z²→z² blocks, uniform within blocks, seed 66_000 + 1000·si (si = 0 for s40, 1 for s41) | confirmatory control |
| DENSE | D2 | all 552 edges | confirmatory reference |
| EMPTY | D2 | no edges | confirmatory reference |
| ADAPT | D3 | learned hard-concrete gates, logits +3 on MEAS edges and −3 elsewhere, Lagrangian density target 0.20 | confirmatory **conditional on H-A passing** |
| RANDU | D2 | D0 `random_0.20_0` (uniform) | only under budget option B (§8); secondary |
| ρ = 0.10, 0.40 | — | not trained | exploratory: CPU masking of the trained DENSE arm only |

Identical across arms of a seed:
- the initial state dict (except the `fixed_graph` buffer and, for ADAPT, the gate biases);
- the frozen encoder and codebook (`post.*`);
- the data stream `simcoupled.Source(1000·seed + 700)`;
- batch 32 with recipe-v2 role counts;
- RM masks and role draws made independently of the graph;
- AdamW, trunk LR 1.2e-4, warm-up 100 steps, cosine to 0, gradient clip 1.0;
- 1,000 steps, no performance-based early stopping;
- the evaluation contexts and keys.

## 3. Training objective (fixed)

- **Plan rows.** The 14 rows per batch that recipe v2 assigns to A, B and P. Each row draws |H| ~ U{1..24} and a
  uniform H. Loss: 24/|H| · Σ_{j∈H} −log p_G(z*_j | c, z*_{H^c}), with z* = argmax of the frozen q. Weight
  w_plan = 3.0.
- **Video rows.** Unchanged from SDd's training: q samples, dense video path.
- **Dropped:** the A and B KL rows, the P rows, the leave-few-out rows and the L0 price.
- **ADAPT only:** + μ(ρ̂ − 0.20), with μ updated by dual ascent (η_μ = 0.05 per step; μ₀ = 0), and gate LR 3e-3.

## 4. Evaluation sets and sample sizes

| use | dev2 contexts | size |
|---|---|---|
| graph discovery (D0; not re-run) | 0..255 | 256 |
| training validation (safety stops only) | 0..255 | 256 |
| D0b pilot (exploratory) | 256..511 | 256 |
| secondary evaluation (D0's set) | 256..1279 | 1,024 |
| **primary evaluation** | **1280..2047** | **768** |
| coverage (COV) | 1280..1407 | 128 × 16 plans |
| DENSE dependence map (representation readout) | 256..383 | 128 |

- **Keys.**
  - RM-CE: S1's per-context masks (`pm_masks_for`, seed 62_001), 8 per context.
  - Generation: plan keys 80_001, 80_002, 80_003, each with one realization key (80_501, 80_502, 80_503).
  - Realization consistency: plan 80_001 with a second realization key, 80_511.
  - Cross-decoding: plan 80_001 realized by the common decoder (SDd of the same seed) with key 80_601.
  - COV: plan key 80_011 and realization key 80_611, ×16 per context.
- **Statistics.** Paired bootstrap over contexts, 2,000 resamples, 95% percentile CI. Per-context values are averaged
  over keys first. Each seed is tested separately, and every rule requires **both** seeds.

## 5. Metrics

- **Primary:**
  - RM-CE(z*) under the arm's own graph, in nats per context;
  - LEGAL and VREF from `hrc_eval.score_det`, f22 schedule (4 plan + 4 realization passes, identical for every arm).
- **Secondary (reported with CIs; not gating):**
  - retention_trained = (RM-CE_EMPTY − RM-CE_X) / (RM-CE_EMPTY − RM-CE_DENSE);
  - DET_px (determined-frame trajectory error);
  - VREF_dist;
  - IDN (identity consistency);
  - COV / ceiling;
  - realization consistency;
  - per-|H| RM-CE curves;
  - f22-pattern conditional CE;
  - the gated bound;
  - sample-versus-argmax agreement;
  - ADAPT graph statistics (density mean and SD, Jaccard with MEAS, edges added and removed, added edges' rank in
    DENSE's I);
  - DENSE's post-training Jaccard(top-110 I, MEAS);
  - training and inference FLOPs, union hours.
- **Exploratory:**
  - `sd_generate` (dependency-aware schedule) for the sparse arms;
  - ρ = 0.10 / 0.40 CPU masking of DENSE;
  - RANDU (option B);
  - secondary-set results.

## 6. Decision rules (mechanical; `hrc_sd_d_eval.decide`)

Δ-notation: Δ(X − Y) = metric(X) − metric(Y), with per-context pairing.
- For RM-CE, lower is better: Δ_RM(Y, X) = RM-CE(Y) − RM-CE(X) > 0 means X is better.
- For LEGAL and VREF, higher is better.

A missing arm or comparator gives **None**, never a pass.

### 6.1 Structural (H-A); primary set; both seeds

- **A-PASS:** Δ_RM(RANDB, MEAS) ≥ **1.0** nat per context **and** CI lower bound > 0, at both seeds.
- **A-FAIL:** otherwise.
- **A-SUFFICIENT** (label; reported with A): retention_trained(MEAS) ≥ **0.75** at both seeds.
- Option B only: **A-U** = Δ_RM(RANDU, MEAS) ≥ 1.0 with CI lower bound > 0 at both seeds, reported as "survives
  training vs uniform random".

### 6.2 Adaptive (H-B); only if A-PASS; primary set; both seeds

- **B-VALID:**
  - ADAPT's expected density is within [0.10, 0.30] at every validation (steps 250, 500, 750, 1000), **and**
  - its final binary density (mean over primary contexts) is within [0.15, 0.25].
- **B-PASS:**
  - B-VALID, **and**
  - Δ_RM(MEAS, ADAPT) ≥ **0.5** with CI lower bound > 0, **and**
  - non-inferiority to MEAS: the CI lower bounds of LEGAL(ADAPT) − LEGAL(MEAS) and of VREF(ADAPT) − VREF(MEAS) are
    ≥ −0.03,
  - at both seeds.
- **B-NEUTRAL:** B-VALID, and neither B-PASS nor B-WORSE.
- **B-WORSE:** B-VALID, and Δ_RM(MEAS, ADAPT) ≤ −0.5 with CI upper bound < 0 at either seed.
- **B-FAIL:** B-VALID fails (constraint not maintained), or an ADAPT early stop occurred (§7).
- **Not run** (A-FAIL): reported as "not run, conditional on A".

### 6.3 Generative (H-C); primary set; both seeds; f22

- **C1-PASS (non-inferiority):** the CI lower bounds of LEGAL(MEAS) − LEGAL(DENSE) and of VREF(MEAS) − VREF(DENSE) are
  ≥ **−0.03**, under self-decoding, at both seeds.
- **C1-FAIL:** otherwise.
- **C2-PASS (benefit of structure).** For at least one metric M ∈ {LEGAL, VREF}, at both seeds:
  1. under self-decoding, M(MEAS) − M(RANDB) ≥ **0.02** with CI lower bound > 0, **and**
     M(MEAS) − M(EMPTY) ≥ **0.02** with CI lower bound > 0;
  2. under cross-decoding, both contrasts have CI lower bound > 0.
- **C2-DECODER-ONLY:** (1) holds but (2) does not. The generation difference is attributed to decoder drift, not
  plan structure. **Not** a C2 pass.
- **C2-FAIL:** (1) does not hold.

### 6.4 Combined readings and what each licenses (pre-specified)

| reading | condition | licensed statement | next step (separate approval) |
|---|---|---|---|
| **R1: structure, preserved quality, generative benefit** | A-PASS, C1-PASS, C2-PASS | measured selective dependencies are predictive, survive training against a block-matched control, and improve sampled videos over random and empty graphs without losing quality relative to dense | S4 as a generalization test |
| **R2: predictive structure without generative benefit** | A-PASS, C1-PASS, C2-FAIL or C2-DECODER-ONLY | the structure is real and sparse models lose no quality, but in this domain it does not change generated videos | **S4 required** for any generative claim |
| **R3: sparsity costs quality** | A-PASS, C1-FAIL | predictive structure exists, but restricting to it harms generation | diagnose (decoder drift versus plan) before any S4 with fixed graphs |
| **R4: structure not required** | A-FAIL | after training, the block-matched random graph does as well: the D0 advantage was a property of the initialization or of level-block structure | no measure-then-prune claim; S4 only with a redesigned structural hypothesis |
| adaptive add-on | B-PASS / B-NEUTRAL / B-WORSE / B-FAIL | respectively: adaptation improves on the frozen measured graph; preserves it and adds nothing; hurts; cannot hold the constraint | B-NEUTRAL or worse means the paper uses the fixed measured graph |

Never licensed by D:
- "hierarchical / coarse-to-fine dependencies": the measured graphs are mostly within-level; this needs a
  block ablation, not in this budget;
- any claim from RM-CE about videos;
- any claim from ORACLE-type or posterior plans;
- any result on the sealed sets.

## 7. Stop rules

1. **Budget.** Before every GPU phase: ledger + the phase estimate ≤ D_LIMIT_H = (ledger at approval) + (the approved
   cap, §8). Otherwise `budget_stop`: no launch, status recorded.
2. **Approval.** GPU phases refuse without `runs/hrc/SD_D_APPROVED` and `H.require_gpu_approval`.
3. **Integrity (abort everything):**
   - any change of the encoder hash;
   - an arm's loaded graph hash differing from the registered graph;
   - any evaluation context < 256;
   - a non-finite loss.
4. **Decoder-damage safety stop (per arm).**
   - Trigger: at step 250 or 500, the dense-path video reconstruction on discovery contexts is worse than at step 0
     by more than **10 nats** per video.
   - Action: stop that arm, mark it FAILED (its contrasts become None) and report. The sibling arms continue.
   - This is a safety rule, not selection: it uses discovery contexts only and applies identically to every arm.
5. **ADAPT constraint stop.** If ADAPT's expected density leaves [0.10, 0.30] at step 250 or 500, stop ADAPT: B-FAIL.
6. **Stage gate.** D3 (ADAPT) runs only if A-PASS holds at both seeds after D1/D2 analysis. Otherwise D3 is not run,
   saving about 0.33 h.
7. **Failure handling.** On any job failure the runner finishes the sibling job, stops, and records the status.
   Resume uses the saved `ckpt.pt` (ulp-precise resume test).
8. **No other early stopping.** Every arm runs exactly 1,000 steps. No checkpoint selection: the final step is
   evaluated.

## 8. Compute budget (union GPU hours)

| item | option A (recommended) | option B (+RANDU) |
|---|---|---|
| D1/D2 training: MEAS, RANDB, DENSE, EMPTY × 2 seeds × 1,000 steps (2 concurrent) | 0.84 | 1.05 |
| D1/D2 evaluation: RM-CE (primary + secondary), generation 3 keys, realization consistency, cross-decoding, COV, DENSE struct | 0.56 | 0.70 |
| D3 (conditional): ADAPT × 2 seeds, training + evaluation | 0.33 | 0.33 |
| margin | 0.17 | 0.20 |
| **cap** | **1.90** | **2.28** |

- Basis: S1 ledger entries (3,000-step fine-tune, 0.63 h per window of two runs; about 150 s per 2,048 generated
  samples; likelihood and struct timings). These are estimates; the runner enforces the cap.
- The ledger is at 9.37 h. Option A takes it to at most 11.27 h, leaving 4.73 h below the 16-h cap. S4 (about 4 h,
  not approved) would still fit.
- If the stage gate skips D3, option A's maximum is 1.57 h.
- This exceeds the 1.3–1.5 h estimate given before verification. The additional cost comes from:
  - the DENSE and EMPTY arms trained at the same budget (needed for C1 and C2);
  - 3 keys per context (needed for power);
  - cross-decoding (needed to separate plans from decoder drift).
  A cheaper variant would drop EMPTY (−0.33 h), but C2 could then not be tested. **Not recommended.**

## 9. Reporting commitments

- Every arm and seed is reported, including failed and stopped arms.
- Rules are applied mechanically by `decide()`. Its tests (`sd_d_decide_cpu`) are committed before any GPU phase.
- The outcome section (§16.x of PROTOCOL_HRC.md) is written after all results, with nothing above it changed.
- The D0 and S1 results and files are untouched.

## 10. Post-result record (added 2027-01-01 after D1 was complete; nothing above was changed)

This section is separate from the preregistration proper. It records what happened and how the rules above applied.
It changes no hypothesis, threshold, set, key or rule.

### 10.1 Execution

- **Run 1:** every arm stopped at step 250 under the original §7.4. Preserved in `results/hrc/sd_d/run1_safety_stop/`.
- **Amendment 1** (§0) then moved the damage decision to the final step.
- **Run 2:** all 8 arms completed 1,000 steps. The final-step damage was −2.1 to −3.1 nats for every arm, so no arm
  failed.
- **Evaluation:** RM-CE, generation, scoring and analysis completed, with generation approved separately.
- **Compute:** 1.1886 union GPU-h of the 2.20 h allowance (ledger 9.3672 → 10.5558 h).
- **Superseded rules** (for readers of §0–§9):
  - §7.4's step-250/500 trigger, replaced by amendment 1;
  - §0's first D_LIMIT_H of 11.2672 h and §8's 1.90 h cap, replaced by 2.20 h and 11.5672 h;
  - §3's "14 rows", which is 15 (clarification 1).

### 10.2 Decisions (`results/hrc/sd_d/d1.json`, applied mechanically by `decide()`; reproduced independently in `results/hrc/sd_d/audit/audit_d1.json`)

| rule | s40 | s41 | decision |
|---|---|---|---|
| A: Δ_RM(RANDB, MEAS) ≥ 1.0, CI lower bound > 0 | +1.71 [1.51, 1.90] | +2.10 [1.86, 2.36] | **PASS** |
| A-SUFFICIENT: retention(MEAS) ≥ 0.75 | 0.718 | 0.808 | **not met** |
| B (ADAPT) | — | — | **not run**: D3 not authorized (`SD_D3_APPROVED` absent; §0 clarification 2). `d1.json` shows `null` |
| C1: LEGAL and VREF (MEAS − DENSE) lower bounds ≥ −0.03 | LEGAL −0.001, VREF +0.004 | LEGAL −0.025, VREF +0.007 | **PASS** |
| C2: MEAS − RANDB and MEAS − EMPTY ≥ 0.02 with lower bound > 0 (self), lower bound > 0 (cross) | no contrast meets it | no contrast meets it | **FAIL** |
| reading | | | **R2: predictive structure without generative benefit** |

### 10.3 Interpretation and labels

- **Licensed:** "the structure is real and sparse models lose no quality, but in this domain it does not change
  generated videos" (§6.4, R2). Its next step is "S4 required for any generative claim". S4 is not approved.
- **Not established:**
  - any generative improvement from a selective graph;
  - H-B (D3 not run);
  - sufficiency of the measured graph (A-SUFFICIENT not met).
- **Label pre-specified in `APPROACH_D_DESIGN.md` §7 row 10, not applied by `decide()`:**
  - the sample-versus-argmax agreement was 0.708 (s40) and 0.600 (s41), below 0.9;
  - C1 and C2 are therefore **"confounded by code mismatch"**.
- **Post hoc reading (not a preregistered test):** the upper CI bounds of all eight C2 self-decoding contrasts are below
  the 0.02 benefit margin (largest 0.0195). A benefit of the preregistered size is excluded at 95%, not merely
  undetected.

### 10.4 Limitations recorded after the result

1. **The random-graph comparison uses one preregistered block-matched graph per seed.**
   - Every CI is a bootstrap over **contexts**, not over random-graph draws, so A's uncertainty statement does not
     include draw-to-draw variation.
   - Untrained D0b draws varied by 0.17 and 0.32 nats, against gaps of 1.60 and 2.36.
   - Trained variation was not measured.
2. RANDB matches the block counts, not the degree sequence. At s40 the measured graph has hub sources: out-degree SD
   3.76 against 1.38.
3. Two seeds, each a full replication (model, graph, stream).
4. The secondary metrics' CIs were not produced by the preregistered analysis. They were added with the same bootstrap
   in `results/hrc/sd_d/d1_secondary_ci.json` and are not gating.
5. The full audit (implementation, reproduction, bugs versus limitations) is in `APPROACH_D_POSTMORTEM.md`.

### 10.5 D3 closed as NOT RUN (2027-01-01, user decision)

- The user closed D3 (adaptive gates, H-B) as **NOT RUN**. Its controller was not repaired and not launched;
  `runs/hrc/SD_D3_APPROVED` was never created. `sd_d_adapt_constraint_cpu` stays failing, as recorded in §0.
- H-B is untested. Its question (a *learned* context-independent graph) is carried by arm LCI of the
  context-dependent direction (`CONTEXT_DEPENDENT_EXPERIMENT_MATRIX.md`), not by D3.
- Approach D is complete: D0, D0b and D1 are the whole record.

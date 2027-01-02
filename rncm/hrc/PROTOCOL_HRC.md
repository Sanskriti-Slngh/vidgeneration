# HRC protocol: Phase A (implemented, CPU) and Phase B (prepared, awaiting approval)

**Current status (2027-01-01; the title and the 2026-12-30 block below are historical).**
- This protocol has grown past Phase A / B: Phase B and the later studies §10–§16 were approved and run.
- Latest completed stage: **Approach D, D1** (§16.5): reading R2, predictive structure without generative benefit.
  D3 was not run. Nothing is currently running.
- **Ledger:** `results/hrc/gpu_ledger.json`, cap 16.0 union GPU-h (raised from 8.0 by the user on 2026-12-30); 10.5558 h
  used on 2027-01-01.
- **Sealed:** confirm3, confirm2 and the Study 1 pool remain sealed.
- **Proposed, not approved:** `hrc/CONTEXT_DEPENDENT_DEPENDENCIES_DESIGN.md`.

**Status (2026-12-30; historical).**
- Phase A is approved and implemented. All CPU correctness tests are in `results/hrc/tests_phaseA.json`.
- **Phase B is not approved. No GPU training or evaluation has run.** Every GPU entry point refuses to start unless
  `runs/hrc/PHASE_B_APPROVED` exists; this is tested.
- **Preserved:** confirm3, confirm2 and the Study 1 pool stay sealed. Every earlier result, threshold and verdict is preserved,
  including the Stage 0 NO-GO, which applies to training-free revision on G-FLAT only.
- **Ledger:** `results/hrc/gpu_ledger.json`, cap 8.0 GPU-h. The closed ledgers are never written.

**Code:** `rncm/hrc/`

| file | contents |
|---|---|
| `hrc_model.py` | model |
| `hrc_loss.py` | objective |
| `hrc_sample.py` | samplers |
| `hrc_lik.py` | likelihood, rates and predictability |
| `hrc_train.py` | training |
| `hrc_eval.py` | GPU items and CPU scoring |
| `hrc_analyze.py` | verdicts |
| `hrc_cost.py` | FLOPs and parameters |
| `hrc_baseline_cm.py` | compute-matched baselines |
| `hrc_run_phaseB.py` | orchestrator |
| `dryrun_pipeline.py` | CPU dry run of the evaluation chain |
| `tests/test_hrc.py` | Phase A tests |

## 1. Architecture as implemented

**Variables:** c, z¹, z² and v. This section only summarizes; the code docstrings are normative.

| variable | definition |
|---|---|
| c | A_ovr context latent of frames 0–4: 320 tokens of 64 channels, always visible |
| z¹ | K1 = 8 slots, each categorical over 256 codes |
| z² | K2 = 16 slots, each categorical over 256 codes |
| v | the 340 A_ovr codes of frames 5–14, the same observation layer as G-FLAT and G-HIER |

The levels differ only in where they sit in the factorization (z² conditions on z¹, never the reverse), in their size, and in
their nested-dropout roles. **Nothing assigns semantic content to a level.** What each level holds is measured (§4).

**M, the generator used at inference.**
- It subclasses AOGen and constructs AOGen's parameters first. With the same seed, its backbone is initialized exactly as
  G-FLAT's (tested).
- Sequence: `[c | z¹ | z² | v]`, 684 tokens (G-FLAT: 660).
- It accepts **any** visibility pattern over z¹, z² and v. A hidden slot is replaced by its level's [MASK] embedding and
  carries no information about its value (tested).
- This is the interface for coarse-given-fine conditionals and revision. It is **disabled** in the primary run (role V,
  share 0).

**E, the posterior encoder, used in training and for posterior plans only.**
- It gives q(z¹ | c, v) and q(z² | c, v, z¹).
- Structure: 8 + 16 queries cross-attending to the true code embeddings. Stage 2's memory also holds the drawn z¹.

**Parameters.** Generator 12.972 M (G-FLAT 12.635 M, +2.7%). Encoder 2.501 M, training only. Total 15.473 M (+22%).
- This deviates from the proposal's "M + E within ±5%". The generator was kept identical to G-FLAT's backbone, as for every
  earlier plan arm (G-LAT, SS: generator plus a training-only encoder).
- The encoder's cost is fully counted in training FLOPs (§5).
- **For review:** a 7-layer generator plus a 1.5 M encoder would meet the ±5% total at the cost of a weaker realizer.

**Sampling: 8 generator passes per sample, the same as G-FLAT.**

| stage | passes | commits per pass |
|---|---|---|
| z¹ | 2 | 2, 6 |
| z² given z¹ | 2 | 5, 11 |
| v given the plan | 4 | 26, 74, 110, 130 (the PPL arms' realization schedule) |

All draws are keyed (study2 `csampler.keyed`) with separate plan and realization seeds. Revision is not in the sampler.

## 2. Objective (fixed before training; `hrc_loss.py`)

### 2.1 Roles
Each row takes one role. Each role's loss is its mean over its rows times its weight. The whole batch is one M forward plus
one E forward.

| role | share | rows per batch of 32 | visible to M | term (nats per video) | weight | gradient into E |
|---|---|---|---|---|---|---|
| R | 0.35 | 11 | c, z¹, z²; v under an ARDM mask | L_ARDM(v \| c, z) | 1 | straight-through |
| R1 | 0.10 | 3 | c, z¹ | L_ARDM(v \| c, z¹) | 0.25 | straight-through |
| R2 | 0.05 | 2 | c, z² | L_ARDM(v \| c, z²) | 0.10 | straight-through |
| R0 | 0.05 | 1 | c | L_ARDM(v \| c) | 0.10 | none |
| A | 0.15 | 5 | c only | KL(q(z¹) ‖ p_fac(z¹ \| c)) | 1 | exact |
| B | 0.15 | 5 | c, z¹ (input detached) | KL(q(z²) ‖ p_fac(z² \| c, z¹)) | 1 | exact (through q(z²)) |
| P | 0.15 | 5 | c; level ℓ under an ARDM mask (ℓ = 1: z² hidden; ℓ = 2: z¹ visible) | CE(sg q, M) | 1 | none |
| V | **0** | 0 | c, z², part of v; z¹ masked | CE(sg q(z¹), M) | — | none (disabled) |

**Changes from the proposal's role table, made before any training:**
- **R0 and R2 were added.** They are needed to measure NOPLAN, the posterior gain G (T2b), the fine-only condition and bypass.
- **R goes back to 0.35** (the proposal had 0.45 after removing V).
- **The R1 / R2 / R0 / P weights were fixed here;** the proposal had left them open.

### 2.2 Realizer term, a discrete-time form of the masked-diffusion bound
- **Estimator:** L_ARDM = N · mean over hidden positions of CE, where k ~ U{1..N} positions are hidden uniformly at random
  and N = 340.
- **Its expectation is the order-averaged negative log-likelihood** (Uria et al. 2014; Hoogeboom et al. 2022):
  - E[L_ARDM] = E_σ[−Σ_t log p(v_σ(t) | v_σ(<t))] ≥ −log p_mix(v), by Jensen.
  - Its per-row weight N/k is bounded, unlike the 1/t weight of the continuous form.
- **Full bound:** L_bound = E_q[L_ARDM] + KL¹ + E_q[KL²] ≥ −log p(v | c), with p(v | c) = Σ_z p_fac(z | c) p_mix(v | z, c).
- **Verified exactly** on an enumerable toy model (test `bound_ardm_exact_toy`, 405 videos):
  - the estimand equals the order-averaged NLL;
  - both inequalities hold;
  - the withdrawn per-token scale violates the bound.

### 2.3 Terms that are not part of the bound
- 10% corruption of visible v codes in the R-type rows (G-FLAT's recipe).
- Free bits, λ = 0.5 nats per slot, applied to the batch-mean KL of each slot. **Gradients are split:**
  - E gets the gradient of max(λ, KL(q ‖ sg p));
  - M's prior always gets the gradient of KL(sg q ‖ p) (tested).
  - The logged and evaluated rate is the plain KL.
- The auxiliary rows R1, R2, R0 and P.
- Straight-through gradients for z.

### 2.4 Loss scale
The total is divided by 340. This is a constant: it does not change the minimizer or the relative weights.

## 3. Training (Phase B; `hrc_train.py`)

**Recipe: G-FLAT's.**
- 240k videos as 7,500 steps of 32.
- AdamW 4e-4, betas (0.9, 0.95), weight decay 0.01; 2% warm-up then cosine; gradient clip 1.0; fp16 with GradScaler.
- Data stream Source(1000 · seed); torch seed = seed; seeds 40 and 41; frozen A_ovr tokenizer.

**Protections.**
- Approval marker plus the HRC ledger.
- Resumable checkpoint every 500 steps with every RNG stream. A run interrupted and resumed on CPU sees an **identical data stream at every step**. Its final parameters
  differ by 4.5×10⁻⁷, against 3.1×10⁻⁷ between two uninterrupted CPU runs; CPU float reductions are not
  bit-reproducible across processes (tested).
- Pause file (exit 5), STOP file (exit 6), wall limit (exit 4).
- A non-finite loss raises.
- Validation every 500 steps on 256 dev2 contexts: rates, active slots, posterior gain, prior hit rates.
- `gen_120k.pt` is saved at the midpoint.

## 4. Evaluation and the four separate verdicts (`hrc_eval.py`, `hrc_analyze.py`)

### 4.0 Evaluation items
All on dev2.

| item | contents |
|---|---|
| fwd2 | sampled-plan samples with the Study 3 std item's contexts, sizes and seeds (2,048 × 1, COV 256 × 16) |
| oracle | the posterior plan of the true future, realized with the same keys |
| cond | the hierarchy conditions (below) on 512 contexts |
| fixc | 256 contexts × 8 |
| post | posteriors and plan-space influence |
| lik | 1,024 contexts |
| cost | compute and latency |

Scoring uses `evalmetrics` exactly as for the baselines. Baseline LEGAL is read from their existing files. Baseline VREF was
computed once on CPU from their **existing** samples (`hrc_eval.py basevref`, LEGAL reproduced exactly):

| baseline | LEGAL s40 / s41 | VREF s40 / s41 |
|---|---|---|
| G-FLAT | 0.519 / 0.504 | 0.707 / 0.697 |
| G-HIER | 0.536 / 0.532 | 0.716 / 0.722 |

### 4.1 Midpoint stop rule (preregistered in the proposal, unchanged)
- At `gen_120k.pt`, the run is flagged if either test fires:
  - **T1:** fewer than 25% of a level's slots are active, or a level's KL is below 2 nats;
  - **T2:** ORACLE LEGAL is below 0.55 (512 contexts), or the posterior gain G ≤ 0.
- If both seeds are flagged, both runs stop and the failure is reported. The orchestrator writes the STOP files.

### 4.2 Verdict 1, representation emergence (is there a meaningful hierarchy?)
**Conditions.** All on 512 contexts, with the posterior plan (z¹\*, z²\*) of the true future and matched realization keys:

| condition | plan given to the realizer |
|---|---|
| FULL | z¹\*, z²\* |
| COARSE (coarse-only) | z¹\*; z² hidden |
| FINE (fine-only) | z²\*; z¹ hidden |
| NOPLAN | both hidden |
| RANDZ1 | uniform random z¹; z²\* |
| RANDZ2 | z¹\*; uniform random z² |
| SWAPZ1 | context i+1's z¹; z²\* |
| REGEN | z¹\*; z² regenerated from the prior |
| SWAPZ1_REGEN | context i+1's z¹; z² regenerated from the prior |
| `_K2` variants | a second realization key set, for split-half estimates |

**Measures.**
- **T1, collapse.** Flag as in §4.1.
- **T3, z¹ carries the plan.** Flag if (COARSE − NOPLAN) < 0.5 × (FULL − NOPLAN) in LEGAL.
- **T4, nominal coarse level.** D¹ is the split-half systematic displacement of RANDZ1 vs FULL; D² is the same for RANDZ2.
  Flag if D¹ < 1.0 px or D¹ < 0.25 × D². The split-half detector is tested: about 0 for an ignored level, the true shift
  for a used one.
- **Bypass (finer levels bypassing the coarse representation).** Fine-only − full, in LEGAL and VREF. Flagged if FINE is
  within 0.02 of FULL **and** T4 flags.
- **Direct vs indirect influence of z¹.**
  - Direct, on decoding: the displacement of SWAPZ1 vs FULL, with z² held fixed.
  - Total, through regenerating z²: SWAPZ1_REGEN vs REGEN.
  - In plan space: KL(p(z² | c, z¹\*) ‖ p(z² | c, z¹′)), and the share of z² codes that stay equal under the same keys.
  - Reference: realization key noise, FULL vs FULL_K2.
- **Fix coarse, resample fine.**
  - Fix z¹ (a prior draw), resample z² 8 times, and compare with 8 independent draws.
  - Report the ratio of within-group variance for final positions and velocities, and the pairwise trajectory distance.
  - A ratio below 1 means the fixed coarse draw preserves those properties.
- **What each level captures.** Cross-fitted ridge probes (2-fold by context, α = 1, fixed) on the posterior probabilities
  of z¹, z² and both:
  - **motion** (mean velocity) and **spatial** (final positions): R², alone and added on top of the context features;
  - **identity**: digit-class accuracy against the majority class;
  - **uncertainty**: R² of the within-context deviations of the 16 F2 valid futures per context, for contexts 0–255.
- **T5, duplication (descriptive):** z¹ predicted from z² with accuracy above 0.9. Also reported: how much conditioning on
  z¹ reduces z²'s rate.

**Emergence passes** when none of T1, T3 or T4 flags, at both seeds.

### 4.3 Verdict 2, predictability (are the concepts both informative and predictable?)
- The rate per level.
- The prior's argmax hit rate and its CE.
- The PRIOR vs ORACLE gap in LEGAL. The comparison point is SS's gap of 0.24 / 0.26.
- **T6, shortcut:** the CE drop from 0 to 1 visible same-level slot. Flag if it exceeds SS's value (0.30 nats at s40) by
  more than 1 nat.
- **T7:** p_fac vs p_mask.

### 4.4 Verdict 3, realization quality
- ORACLE LEGAL and VREF, against the baselines.
- **T2 at the end:** flag if ORACLE LEGAL < 0.60 or G ≤ 0.

### 4.5 Verdict 4, generation superiority (the PRIMARY criterion; preregistered, unchanged)
- **GO** if, at both seeds, HRC PRIOR − G-HIER ≥ 0.03 with the 95% CI above 0, in LEGAL **and** in VREF.
- This compares against the existing 240k G-HIER checkpoints, so it is the **matched-training-data** comparison.
- The comparison against G-FLAT is reported under the same rule.
- Inference compute is reported alongside: 8 passes for both models; 1.046× G-FLAT's FLOPs; measured latency in `cost.json`.

## 5. Fair comparisons: data and compute reported separately

### 5.1 Matched training data
The existing G-FLAT and G-HIER checkpoints: same 240k videos, same stream and seeds. They are never retrained or modified.

### 5.2 Matched training compute (`results/hrc/cost_cpu.json`)
**Measured cost.** Counted with FlopCounterMode on CPU. Attention is counted through an explicit implementation, because the
CPU counter skips the fused kernel (measured). G-FLAT's CPU count of 141.40 GFLOPs per sample matches Stage 0's GPU count of
141.44.

| quantity | HRC | G-FLAT | ratio |
|---|---|---|---|
| training GFLOPs per row (all roles in one pass; encoder 0.19 GFLOPs forward) | 56.0 | 53.0 | **1.057** |
| inference GFLOPs per sample | 147.8 | 141.4 | **1.046** |
| generator passes per sample | 8 | 8 | 1 |

**Compute-matched baselines** (`hrc_baseline_cm.py`): `train_gen3` unchanged, with the schedule lengthened to 253,569
videos (7,924 steps) at the same seed and stream. About 1.06× a baseline run each.
- **Conditional:** they are trained only if HRC passes the matched-data criterion, or misses it by less than the margin.
  Otherwise they cannot change the conclusion, because a baseline given more compute is not expected to get worse.
- Estimated about 1.5 GPU-h per checkpoint, for G-HIER at both seeds, needing separate approval. G-FLAT is optional.
- **Why the half-trained checkpoint is not used as the compute control:** `gen_120k` shows the baseline's slope at half
  compute. It does not show the baseline at +5.7% compute, and the user has ruled it insufficient on its own.

## 6. Phase A tests (`tests/test_hrc.py`; results in `results/hrc/tests_phaseA.json`)
1. ARDM bound, exact on a toy model.
2. ARDM mask distribution.
3. KL, analytic vs Monte Carlo.
4. Free-bits gradient split.
5. Hidden slots carry no information.
6. Role visibility.
7. Gradient isolation and flow (every parameter receives gradient).
8. Keyed sampler: batch-independent, 8 passes, hidden slots honored.
9. T4 split-half detector.
10. lik_stats consistency, and the evaluation items running on CPU.
11. Resume equivalence of training on CPU.
12. GPU entry points refuse without approval.
13. Parameter report, and initialization identical to G-FLAT's.

**Also:**
- A CPU smoke run of training: 16 steps, with checkpoint, validation and midpoint save.
- `dryrun_pipeline.py`: the full chain gen → score → analyze, midpoint and final, for both seeds. It uses synthetic
  detections where the CUDA locator is needed.

## 7. Interpretation rules
- **The four verdicts are reported separately.** A failure is reported as the mechanism that failed (`hrc_analyze`
  diagnosis):
  - collapse (T1);
  - uninformative concepts (T2);
  - prior bottleneck (good ORACLE, poor PRIOR);
  - no non-nominal coarse level (T3/T4), with or without bypass;
  - shortcut (T6).
- **A failure is not evidence against learned conceptual hierarchies or revision in general.** It counts only against this
  implementation at this scale, and the diagnosis says which component to change.
- **On failure:** stop, report the failed mechanism, and recommend next steps. The project is not abandoned automatically.
- **Split seeds** are reported as inconclusive. No third seed is run without approval.

## 8. Follow-up: learned bidirectional revision (conditional on emergence, independent of superiority)
**Trigger.** Emergence passes at both seeds: T1, T3 and T4 do not flag. Superiority is not required.

**Arms.**
- **HRC-V:** the same recipe with role V on, at share 0.10 taken from R, so R becomes 0.25. Trained from scratch at seeds
  40 and 41 with the same budget, which isolates the learned coarse-given-fine conditional.
- **Control:** the Phase B HRC checkpoints (V = 0).

**Tests.** Stage 0's design and thresholds, transferred to learned levels.
- **(a) Detection of harmful coarse slots.**
  - Score: s_i = log p(z¹ᵢ | c, z¹₋ᵢ, z², v). It is defined only for HRC-V.
  - Labels:
    - Substitute z¹ᵢ ← the z¹ᵢ of the posterior of the nearest F2 valid future.
    - Regenerate z² and v.
    - Harmful = the substitution helps by more than 1 px, under legality and, separately, under valid-reference precision.
  - Pass: held-out AUROC ≥ 0.70.
- **(b) Revision vs best-of-N.** One sweep resamples the 2 lowest-scoring z¹ slots, refits z² and v, and accepts if the
  pseudo-likelihood rises. It is compared with best-of-N matched in passes, FLOPs and latency, and with a random-slot
  revision control.
  - Pass: at least +0.03, with the CI above 0, in LEGAL and VREF, and above random-slot revision.
- **Also reported:** whether revision changes the coarse intent when late fine evidence contradicts it, on branching intent
  with the v2 evaluator.

**Budget:** about 4 GPU-h. Needs separate approval.

## 9. Phase B runtime estimate and budget (cap 8.0 GPU-h)

| step | estimate |
|---|---|
| profile | ~0.05 h |
| training, 2 seeds concurrent | ~2.0–2.5 h wall (Study 3 G-FLAT took 1.25–1.4 h per seed; HRC is ×1.06 in FLOPs; both seeds share the GPU) |
| midpoint evaluation | ~0.1 h, overlapping training |
| final evaluation | ~0.8–1.0 h for both seeds (fixc and cond: 6,100 videos per seed) |
| ledger total | **~3.5–4.5 GPU-h** |
| CPU scoring and analysis | ~1.5–2 h, not on the ledger |

- **Earliest signals:** validation at step 500, about 10 minutes in; the midpoint verdict about 1–1.3 h in.
- **Full result:** about 5–6 h wall after approval.
- **Optional compute-matched G-HIER baselines (§5.2):** about 3 GPU-h at both seeds, concurrent, about 1.6 h wall.

## 10. Recipe v2: the corrected rerun (written 2026-12-30, before any v2 result)

**Why.** Both v1 runs collapsed by step 500. The posterior became deterministic and ignored the video:
- q's data dependence (total-variation distance) was about 1e-4;
- code-usage perplexity was about 1.1 of 256;
- KL was about 0.01 nats per level, with 0 active slots;
- gain was ≤ 0.

The failure is in optimization, not architecture. Hard straight-through slot inputs gave the realizer no early reason to read z. The continuous warm-up of the earlier LatVQ fix had not been carried over. The v1 checkpoints, logs and diagnostics are kept unchanged (`runs/hrc/gen_HRC_s{40,41}`, `results/hrc/diag`).

**Approval.** The user approved, on 2026-12-30:
- CPU implementation and validation of the two fixes;
- one corrected rerun at seeds 40 and 41 with both fixes together, conditional on the CPU checks below;
- total GPU use within the original 8.0 h cap.

**The two changes.** Nothing else changes: thresholds, midpoint rule, evaluation items, architecture and budget are all as before.
1. **Relaxed warm-up.** For steps 1–1,500 the slot inputs are Gumbel-softmax rows, with the temperature annealed linearly from 1.0 to 0.3. Hard straight-through draws are used from step 1,501.
2. **Role RH.** RH takes a share of 0.10 from R (R becomes 0.25) and has weight 0.25. On RH rows:
   - v is entirely hidden;
   - z¹ and z² are visible;
   - the realizer term is the order-averaged CE over all 340 positions.

   So M has to reconstruct the video from (c, z¹, z²) alone.

**CPU conditions for the rerun.** The rerun launches only if all of the following hold.
- **(a) No bypass.** Every v code replaced, with corruption at the training rate, leaves RH-row logits bit-identical, and changing z¹ or z² changes them. Test: `v2_no_bypass_on_hidden_rows`.
- **(b) Gradients reach both levels.** RH rows alone send non-zero gradient to E's level-1 and level-2 paths and to M's slot embeddings of both levels, during the warm-up (τ = 1.0 and 0.3) and after it (hard straight-through). Test: `v2_hidden_rows_reach_both_levels`.
- **(c) v1 and the existing tests are intact.** v1's role assignment, loss and gradients are bit-identical to before (`v2_recipe_v1_unchanged`), the warm-up schedule is as specified (`v2_relaxed_warmup_rows`), and every Phase A test still passes.
- **(d) The encoder stays non-collapsed during initialization.** Matched CPU runs of v1 and v2 use the same settings:
  - seed 39, batch 8, 2,400 videos (300 steps);
  - warm-up shortened to 150 steps, with the temperature schedule compressed accordingly;
  - validation every 100 steps on 64 dev2 contexts.

  v2 passes if, at every validation, both of these hold for both levels:
  - Hq ≥ 0.5 nats per slot;
  - ≥ 16 distinct codes across the 64 contexts.

  In addition, the final checkpoint's data dependence of q (`hrc_diag` code usage, total-variation distance) must be ≥ 10× v1's.

  If v1 does not collapse at this scale either, check (d) cannot tell the recipes apart. It is then reported as non-discriminative, and the decision rests on (a)–(c) and on the GPU run's own step-500 diagnostics.

**The rerun.** `hrc_run_phaseB.py --recipe v2`:
- arms HRCv2_s40 and HRCv2_s41; the v1 arms are untouched;
- the same 240k videos, midpoint rule and evaluation, under the same ledger cap.

**Diagnostics.** Steps 500, 1,500 and 3,750 are reported separately for v1 and v2 (`hrc_diag.py`): entropy, code usage, gain, KL and gradient flow.

**If v2 collapses again** (midpoint T1 at both seeds), the runs stop under the existing rule and the work returns for review. No further training modification is made without approval. Revision training is not started.

### 10.1 Outcome of the CPU conditions (2026-12-30 12:50): rerun NOT launched; returned for review
Results: `results/hrc/v2_cpu_check.json`; logs `results/hrc/logs/cpu_collapse_check_v{1,2}.log`, `tests_v2_full.log`.

- **(a) no bypass: PASS.** Replacing every v code leaves the RH-row logits bit-identical; changing z¹ or z² changes them.
- **(b) gradients reach both levels: PASS.** RH rows alone send gradient to E level 1, E level 2, M z¹ and M z², both during the warm-up and after it.
- **(c) v1 bit-identical and all tests intact: PASS.** All 20 tests pass. `free_bits_split_gradients` first failed with KeyError('RH'), because its own shares dict lacks the new role. The fix treats a missing role as share 0 (`hrc_loss`); the test itself is unedited.
- **(d) non-collapse at CPU scale: FAIL as written.**
  - The per-validation part passes for v2: Hq ≈ 5.2 nats and ≥ 213 distinct codes at both levels, at steps 100, 200 and 300. v1 fails it, so the check discriminates.
  - The data-dependence ratio v2/v1 is 16.1× at z¹ (pass) but only 1.17× at z² (fail, needs ≥ 10×). At this scale, v1's level 2 had not collapsed (Hq2 5.10, usage perplexity 148), so a ratio against v1 says little at that level. The criterion assumed v1 would collapse at both levels.
  - The criterion is not changed after the result.
- **Also observed (descriptive).** v2's KL falls during the CPU run: KL1 0.56 → 0.09 → 0.03 and KL2 1.39 → 0.48 → 0.27 nats, with q close to uniform. Gain stays positive (0.066, 0.075, 0.058 nats vs v1 0.012, 0.000, −0.012). So v2 avoids v1's deterministic collapse, but at 300 CPU steps its posterior carries little information. The other collapse route (q ≈ p, high entropy) is not ruled out.

### 10.2 Exploratory exception: the v2 rerun is approved despite (d) (user, 2026-12-30)
The user approved one corrected v2 rerun at seeds 40 and 41, within the existing cumulative 8.0 GPU-h cap, as an **explicit exploratory exception**: the small CPU control did not reproduce v1's level-2 (fine-level) collapse, so criterion (d) could not be met at level 2.

The following are preserved exactly as recorded: the failed v1 results (§10, `hrc_analysis_mid.json`, `hrc_analysis.json`, `results/hrc/diag/HRC_s*`) and the failed criterion (d) (§10.1, `v2_cpu_check.json`).

Unchanged:
- the midpoint T1/T2 thresholds and the architectural-superiority thresholds;
- both fixes, exactly as specified in §10;
- revision stays disabled, and all confirmation pools stay sealed.

Added for this rerun (instrumentation only; the training objective is unchanged):
1. **Operational midpoint stop.** Training pauses at step 3,750 (`hrc_train --pause_at_midpoint`, exit 7, resumable). It waits for the midpoint evaluation, the midpoint analysis and the diagnostics. It resumes only if the rule does not stop it (`hrc_run_phaseB.py --recipe v2`).
2. **Diagnostics at steps 500, 1,500, 1,600, 1,750, 2,000 and 3,750.** Steps 1,600 and 1,750 get extra preserved checkpoints and validations, around the switch from relaxed to hard inputs at step 1,500. Training-log rows every 100 steps also record the batch Hq, KL and distinct codes through the switch.
3. **Collapse type per level** (descriptive; `hrc_diag.py`), distinguishing:
   - *single-code collapse:* usage perplexity < 2 and video dependence < 0.01;
   - *high-entropy uninformative collapse:* many codes in use, but no video-specific information;
   - *informative:* KL_level ≥ 0.5 nats **and** the true-vs-shuffled gain's 95% CI lower bound > 0;
   - *partial:* anything else.
4. **Per level, separately:** video dependence (total variation), active slots, entropy, KL, reconstruction-gradient magnitude into E and into M's slot embeddings, the level's own posterior gain, and its true-vs-shuffled gain.
5. **True vs shuffled vs no concepts under matched randomness** (`hrc_lik`: rec_shuf_full, rec_z1_shuf, rec_z2_shuf).
   - The shuffled concepts are the posterior plan of another video in the batch. Context, keyed masks and target are the same; only the concepts differ.
   - This runs in every validation (per-video arrays in `val_step<N>.npz`), at the midpoint and in the final likelihood item. The final analysis reports it under `realization.true_shuffled_none`.
   - High entropy or code usage alone is never counted as evidence of useful representations.
6. **If both seeds fail the midpoint:** stop and diagnose. No further training modification is made automatically.

### 10.3 Outcome of the v2 rerun (2026-12-30 14:59): stopped by the midpoint rule at both seeds
Files:
- `results/hrc/hrc_analysis_HRCv2_mid.json` (rule);
- `results/hrc/hrc_analysis_HRCv2.json` (verdict: stopped_by_midpoint_rule);
- `results/hrc/diag/HRCv2_s4{0,1}_diag.json`.

Checkpoints and validations are preserved in `runs/hrc/gen_HRCv2_s4{0,1}/`. GPU ledger total: 1.59 of 8.0 h.

| at gen_120k (step 3,750) | s40 | s41 | threshold |
|---|---|---|---|
| active share z¹ / z² | 1.00 / 1.00 | 1.00 / 1.00 | ≥ 0.25 (T1) |
| KL z¹ / z² (nats) | 3.64 / 5.23 | 3.64 / 4.80 | ≥ 2.0 (T1) |
| posterior gain G (nats) | 8.27 | 9.78 | > 0 (T2) |
| ORACLE LEGAL | **0.258** | **0.229** | ≥ 0.55 (T2) |
| NOPLAN LEGAL | 0.154 | 0.164 | (reference) |
| T1 / T2 | pass / **flag** | pass / **flag** | |

- **Emergence:** T1 passes. Both levels are *informative* at every step from 1,500 on. The posterior concepts carry video-specific information that the realizer uses. Against concepts shuffled under matched randomness, the gain at step 3,750 is:
  - z¹ alone: +14.6 / +15.2 nats;
  - z² alone: +11.5 / +13.4 nats;
  - both levels: +25.4 / +26.3 nats.

  All 95% CIs exclude 0. The v1 failure (posterior collapse) is resolved.
- **The stop is T2, on sample quality.**
  - The concepts help: ORACLE beats NOPLAN by about +0.07 to +0.10 LEGAL.
  - But absolute LEGAL is far below 0.55.
  - For reference, the 0.55 threshold is above the *fully trained* baselines (G-FLAT 0.519 / 0.504, G-HIER 0.536 / 0.532). No baseline LEGAL is on file at step 3,750.
  - Per §10.2 item 6, no modification was made. The paused runs were not resumed.
- **Code usage is shrinking but has not collapsed.** From step 1,500 to step 3,750:
  - distinct z¹ codes fell from 211 to 60 (s40) and from 181 to 32 (s41);
  - z¹ usage perplexity fell from 45 to 6 (s40) and from 38 to 10 (s41);
  - distinct z¹ tuples stay high (206 / 255 of 256);
  - video dependence stays about 0.44 (z¹) and 0.35 (z²).

## 11. Exploratory continuation of HRCv2: post-hoc amendment (user approval 2026-12-30; written before any continuation result)
**Status: EXPLORATORY and post hoc.**
- The preregistered midpoint rule stopped HRCv2 at both seeds (T2, §10.3). That failure stands permanently: `hrc_analysis_HRCv2_mid.json` and `hrc_analysis_HRCv2.json` (stopped_by_midpoint_rule) are not modified.
- This amendment continues both seeds from their step-3,750 checkpoints to 7,500, inside the cumulative 8.0 GPU-h cap.
- Every result is written under the prefix **HRCv2x**, labelled EXPLORATORY. The original midpoint analysis is embedded unchanged in `hrc_analysis_HRCv2x.json`.
- Nothing changes in training: no architectural changes, no loss tuning, no new hyperparameters, and no threshold changes (THR unchanged). The recipe is v2 and the schedule is the original 7,500-step one.
- Approval marker: `runs/hrc/CONTINUATION_HRCv2_APPROVED`.

### 11.1 Audit before resuming (`hrc_audit_continuation.py` -> `results/hrc/audit_continuation.json`)
1. **Recipe actually used.**
   - `config.json`'s top-level `shares` recorded the module constant `HL.SHARES` (v1's shares) for the v2 runs.
   - Training used `HL.RECIPES["v2"]["shares"]` (R 0.25, RH 0.10), as `recipe_spec` in the same file shows.
   - The training logs confirm it: every one of the 38 rows per seed has `rec_RH`; `tau` anneals from 1.0 to 0.3 through step 1,500 and is None afterwards. v1's log has no `rec_RH`.
   - Correction (metadata only): `config.json` now records the actual shares, with the original kept as `config_as_logged.json`. `hrc_train.py` records the recipe's shares from now on.
   - A resumed launch no longer overwrites `config.json`; it writes `config_resume_step<N>.json` instead.
2. **GradScaler.** Skipped optimizer updates (scheduler steps minus AdamW steps):

   | run | skipped / steps | share |
   |---|---|---|
   | HRCv2_s40 (to 3,750) | 1 / 3,750 | 0.03% |
   | HRCv2_s41 (to 3,750) | 1 / 3,750 | 0.03% |
   | HRC_s40 (v1, to 7,000) | 3 / 7,000 | 0.04% |
   | HRC_s41 (v1, to 7,000) | 2 / 7,000 | 0.03% |

   - On every skipped update the LambdaLR scheduler still advanced. This is G-FLAT's recipe line for line, so the baselines share the property.
   - The effect on the schedule is at most 1–3 steps of 7,500, so the schedule is **not** changed.
   - From now on, log rows record `amp_scale` and `amp_skipped_cum`. This is observation only; training is unchanged.
3. **Restore.** Both step-3,750 checkpoints contain the model, optimizer (249 parameter states), scheduler (`last_epoch` 3,750, LR 2.0e-4, exactly the original 7,500-step cosine schedule with 150 warm-up steps), scaler (scale 65,536) and all RNG streams (torch CPU / CUDA, Python, NumPy, data source).
   - The model state round-trips and equals `gen_120k.pt`.
   - The data-stream state equals a fresh `Source(1000 · seed)` advanced by 3,750 batches of 32, recomputed on CPU.
   - The CPU test `continuation_resume_cpu` checks the rest. A paused run, with the midpoint rule's STOP file present, resumes with `--exploratory_continuation` and follows the uninterrupted run's data and losses exactly (deviation 0.0). STOP and `config.json` stay byte-identical, and the midpoint checkpoint is preserved. Without a checkpoint, the flag refuses.

### 11.2 Continuation path (explicit; never a silent skip of the midpoint rule)
- **Training.** `hrc_train.py --exploratory_continuation` resumes the HRCv2 runs in place.
  - It requires the approval marker and an existing `ckpt.pt`.
  - It first copies the checkpoint to `ckpt_step03750_midpoint_preserved.pt`.
  - It leaves the rule's `STOP` file untouched and watches `STOP_CONTINUATION` instead.
  - All of the HRCv2 directory's checkpoints, validations and the midpoint marker are kept.
- **Evaluation and analysis.** The prefix HRCv2x is registered in `hrc_common.CONTINUATIONS`.
  - Its arms read the HRCv2 run directories.
  - They pass the midpoint gate explicitly: the gate logs it and writes an `EXPLORATORY_CONTINUATION` marker into the evaluation directory.
  - The original HRCv2 arms still stop at the gate (tested).
  - Midpoint diagnostics are not overwritten: the continuation's diagnostics go to `results/hrc/diag/HRCv2x_s<seed>_diag.json`.
- **Orchestrator.** `hrc_run_continuation.py`.

### 11.3 Evaluation (unchanged items plus labelled additions)
- **Final.** The §4 items on `gen.pt` (fwd2, oracle, cond, fixc, post, lik, cost, visual) and the §4 analysis blocks, run unchanged.
- **Learning curves (`curve2`).** At every preserved checkpoint (500, 1,000, 1,500, 1,600, 1,750, 2,000, 2,500, …, 3,500, 3,750, 4,000, …, 7,500), on dev2 contexts 0..255 with the fwd2 / oracle keys. Each condition is reported as LEGAL, VREF, position error (DET_px) and identity failure (IDN):
  - posterior concepts (ORACLE);
  - independently predicted concepts (PRIOR);
  - no concepts (NOPLAN).

  Also reported:
  - COV / ceiling of 64 × 16 PRIOR draws (the first 64 contexts of the fwd2 COV protocol, same keys);
  - the training-validation representation measures at the same steps (posterior gain per level, true vs shuffled, KL, active slots, entropy, distinct codes, prior hit).

  `curve2` contains the §4 `curve` item: same contexts, keys and PRIOR / ORACLE conditions.
- **Step-3,750 comparison (descriptive).** G-FLAT and G-HIER are evaluated at their **existing** step-3,750 checkpoints.
  - Checkpoints: `runs/s3/gen_GFLAT_s4{0,1}/gen_120k.pt`, `runs/s2/gen_A_ovr/gen_120k.pt` (G-HIER s40), `runs/s3/gen_GHIER_s41/gen_120k.pt`.
  - Protocol: Study 3's own fwd2 code path (`hrc_baseline_mid.py`, `eval3.batched_sample`), with the same 2,048 contexts × 1 and COV 256 × 16 and the same keys.
  - Reproduction check first: the same code on the final checkpoints must reproduce the baselines' existing fwd2 samples (256 contexts).
  - HRC at step 3,750 gets the same fwd2 and oracle items (arms `HRCv2x_s<seed>_at3750`).
  - No baseline is retrained.
- **Passes diagnostic (`passes8`).** **DIAGNOSTIC, not compute-matched.**
  - 8 instead of 4 video-realization passes (`cosine_counts(340, 8)`), with the concept draw held fixed.
  - PRIOR plans use the fwd2 plan keys (fwd2's plans), and ORACLE plans use the posterior keys. 2,048 contexts, realization keys R_VAL.
  - Comparison is paired against the 4-pass fwd2 / oracle samples. 8 realization passes make 12 generator passes per sample, against G-FLAT's 8.

### 11.4 The four questions, answered separately (rules fixed now, before any continuation result)
**A. Representation: did the model discover two genuinely useful and distinct concept levels?**

Yes only if all of the following hold at both seeds:
- not T1;
- each level alone beats no concepts **and** shuffled concepts under matched randomness (lik, 1,024 contexts, paired 95% CI above 0);
- z² adds information beyond z¹ (`rec_z1 − rec_full`, CI above 0);
- the levels are distinct: no T3, no T4, no T5 duplication flag, no fine-level bypass flag.

Reported with: the probes (what each level encodes), the fix-coarse / resample-fine ratios, and the direct vs indirect influence of z¹.

**B. Predictability: can the prior independently generate useful concepts from the observed context?**
- Measure: PRIOR (fwd2 rows 0..511) vs NOPLAN (cond, contexts 0..511). The realization keys are the same, so only the concepts differ.
- Yes if the paired 95% CI of PRIOR − NOPLAN is above 0 in LEGAL **or** VREF.
- Also reported:
  - PRIOR's share of the oracle benefit, (PRIOR − NOPLAN) / (FULL − NOPLAN);
  - the ORACLE − PRIOR gap;
  - prior hit rates;
  - T6 and T7.

**C. Realization: can the generator translate informative concepts into physically valid videos?**
- Two parts, reported separately:
  1. concepts help realization: ORACLE − NOPLAN LEGAL, paired CI above 0, contexts 0..511;
  2. the preregistered T2-at-end criterion (ORACLE LEGAL ≥ 0.60 and gain > 0), unchanged.
- Context: the passes diagnostic.
- Interpretation rule: poor no-concept HRC performance is **not** evidence of a realization failure. HRC trains no-concept rows on only the R0 share (0.05 of rows, weight 0.10), and it generates video in 4 passes against G-FLAT's 8.

**D. Architecture: does ordinary HRC generation outperform G-FLAT and G-HIER under matched inference compute?**
- Rule: the preregistered primary rule, unchanged. HRC PRIOR − G-HIER ≥ 0.03 with the 95% CI above 0, in LEGAL and VREF, at both seeds. The same rule is reported vs G-FLAT.
- Inference compute: 8 generator passes per sample for each model (147.8 vs 141.4 GFLOPs; HRC +4.5%).
- Compute-matched **training** controls are identified, not trained: G-FLAT with HRC's ARDM objective and masking, and baselines trained for 7,924 steps.

**All conclusions from §11 are exploratory and post hoc.** They cannot reverse the preregistered T2 midpoint failure, and any claim built on them needs a new preregistered confirmation. The sealed pools (confirm3, confirm2, the Study 1 pool) are not opened, and no further architecture variant is launched.

### 11.5 Budget
- Before the continuation: 1.59 of 8.0 GPU-h used.
- Projected:
  - training, about 0.5 h union (3,750 steps at about 0.45 s/step, both seeds concurrently);
  - evaluations, about 1 h (final items, 18 curve checkpoints, the step-3,750 arms and the passes diagnostic).
- The ledger refuses any launch that would leave less than 0.25 h.

### 11.6 Outcome (2026-12-30 17:50; EXPLORATORY, post hoc; the preregistered T2 midpoint failure stands)
Files:
- `results/hrc/hrc_analysis_HRCv2x.json`;
- `results/hrc/diag/HRCv2x_s4{0,1}_diag.json`;
- `results/hrc/baseline_at3750_repro.json` (all four baselines reproduce their existing fwd2 samples exactly: 256 / 256 identical videos);
- `results/hrc/audit_continuation.json`;
- visual grids in `results/hrc/visual/HRCv2x_*`.

GPU ledger total: 2.54 of 8.0 h.

| question (rule in §11.4) | s40 | s41 |
|---|---|---|
| A. two useful, distinct levels | **no** (T3: coarse gain 0.035 vs full 0.129 LEGAL) | **yes** (preregistered emergence passes) |
| B. prior concepts beat no concepts | yes: +0.072 LEGAL [0.029, 0.115], +0.111 VREF | yes: +0.107 LEGAL [0.064, 0.148], +0.137 VREF |
| C1. posterior concepts beat no concepts | yes: +0.129 LEGAL, +0.197 VREF | yes: +0.127 LEGAL, +0.176 VREF |
| C2. T2 at end (ORACLE LEGAL ≥ 0.60) | **no** (0.374) | **no** (0.362) |
| D. HRC PRIOR vs G-HIER (primary rule) | **no**: −0.209 LEGAL, −0.147 VREF | **no**: −0.218 LEGAL, −0.142 VREF |
| D. HRC PRIOR vs G-FLAT | **no**: −0.193 LEGAL, −0.137 VREF | **no**: −0.191 LEGAL, −0.116 VREF |

All D intervals exclude 0. Matched inference compute: 8 generator passes per sample for each model.

**Representation (lik, 1,024 contexts; nats per video, 95% CIs).**

| gain | s40 | s41 |
|---|---|---|
| z¹ true vs shuffled | +14.9 | +18.3 |
| z² true vs shuffled | +13.7 | +14.0 |
| z¹ alone vs none | +4.8 | +7.1 |
| z² alone vs none | +4.8 | +4.5 |
| z² given z¹ | +6.0 | +3.8 |

- All CIs are above 0.
- Not flagged at either seed: T1, T4, T5 and bypass.
- Every level is *informative* at every diagnosed step from 1,500 to 7,500.
- Code diversity keeps narrowing, though no slot collapses. From step 4,000 to 7,500, distinct codes fell from 56 to 24 (z¹) and 164 to 105 (z²) at s40, and from 31 to 18 (z¹) and 86 to 46 (z²) at s41. All slots stayed active; z² had 15 of 16 at s41.
- Probes: both levels add spatial information over the context (R² +0.24 to +0.31). Neither encodes identity, which stays at chance.

**Predictability.**
- Prior concepts deliver 56% (s40) and 85% (s41) of the posterior concepts' LEGAL benefit.
- The ORACLE − PRIOR gap is +0.047 / +0.048 LEGAL.
- Prior hit rate: z¹ 0.55 / 0.47, z² 0.45 / 0.73. T6 is not flagged.

**Realization.**
- Posterior concepts help, but the realizer stays far below the baselines' sample quality (ORACLE LEGAL 0.36–0.37 vs the baselines' 0.50–0.54).
- *Passes diagnostic (not compute-matched):* 8 realization passes do not help. PRIOR changes by −0.012 / −0.003 LEGAL and ORACLE by −0.027 / −0.017.
- Per §11.4, the weak no-concept performance (NOPLAN 0.26 / 0.21 LEGAL) is not taken as evidence of a realization failure.

**Step-3,750 comparison (descriptive; same protocol, contexts and keys).**

| model | LEGAL s40 / s41 | VREF s40 / s41 |
|---|---|---|
| G-FLAT | 0.350 / 0.326 | 0.588 / 0.562 |
| G-HIER | 0.431 / 0.392 | 0.670 / 0.625 |
| HRC PRIOR | 0.214 / 0.200 | 0.438 / 0.409 |
| HRC ORACLE | 0.248 / 0.219 | 0.507 / 0.486 |

- No baseline reaches the 0.55 midpoint threshold at step 3,750.
- HRC still trails both baselines at that step: by 0.13–0.22 LEGAL, CIs excluding 0.

**Learning curves (`curve2`).**
- All curves rise through step 7,500.
- HRC at step 7,500 (ORACLE LEGAL 0.36 / 0.34, PRIOR 0.34 / 0.31) is about where G-FLAT / G-HIER were at step 3,750.
- PRIOR COV / ceiling rises from 0.36 (step 3,750) to 0.54 / 0.53.
- Identity failure falls from 0.82–0.88 to 0.65–0.74.

**Reading.**
- In this exploratory continuation, HRC learns informative, predictable concepts at both levels. At s41 they are also hierarchically distinct.
- Converting concepts into valid videos is the limiting stage. Ordinary HRC generation does not outperform G-FLAT or G-HIER at matched inference compute.
- None of this reverses the preregistered midpoint failure.
- Compute-matched training controls (G-FLAT with HRC's ARDM objective and masking; 7,924-step baselines) were not trained and need approval.

## 12. Exploratory follow-up experiments E2 and E1 (user approval 2026-12-30; preregistered here before either is launched)

**12.0 Status.** Exploratory. These experiments come after the HRCv2x results (§11.6), so they are post hoc with respect to Phase B.
- Every earlier verdict stands: the preregistered T2 midpoint failure of HRCv2 (§10), and every §11 result and label.
- Experiment 3 (G-FLAT / G-HIER at matched total training compute, 7,924 steps) is **deferred, not removed**. It will be needed if HRC becomes competitive, and it is not run without a new approval.
- No other architecture variant is trained. The §4 and §11.4 thresholds are unchanged. confirm3, confirm2 and the Study 1 pool stay sealed.

**12.1 Budget.**
- The cap is 16.0 union GPU-hours in `results/hrc/gpu_ledger.json`: 8.0 until this approval, with 2.54 h used when it was raised. The approval record is `results/hrc/budget_approval_16h.txt`.
- Order: E2 training (both seeds concurrently), then E1 training (both seeds concurrently). E2 evaluation may overlap E1 training.
- A GPU job is not launched with less than 0.25 h of room. If the budget runs short, evaluation is reduced, in this order: (i) intermediate `post`/probe checkpoints beyond 3,750 / 7,059 / final; (ii) curve checkpoints, thinned to every 1,000 steps. Training length is never reduced.

**12.2 Exposure accounting.**
- `role_counts(32, SHARES_V2)` gives R 8, R1 3, R2 2, R0 1, RH 3, A 5, B 5, P 5 (verified 2026-12-30). That is **17 direct video-reconstruction rows per step**: rows whose loss is a reconstruction of v.
- G-FLAT / G-HIER: 32 per step × 7,500 = 240,000. HRCv2x at 7,500 steps: 127,500.
- Matched exposure: ceil(240,000 / 17) = **14,118 steps**, which gives 240,006 rows.

**12.3 E2: fresh HRC v2 at matched video exposure** (arm `HRCe2_s<seed>`, seeds 40 and 41).
- Command: `hrc_train.py --name HRCe2_s<seed> --seed <seed> --recipe v2 --videos 451776`. Since 451,776 = 14,118 × 32, `total` = 14,118.
- Unchanged:
  - the architecture (HRCGen + PostEnc);
  - recipe v2: shares, loss weights, free bits 0.5, corruption 0.1, P / A / B roles;
  - the optimizer: AdamW 4e-4, betas (0.9, 0.95), wd 0.01, clip 1, fp16 with GradScaler;
  - batch 32, torch seed = seed, data stream `Source(1000·seed)`, tokenizer A_ovr.
- **Learning-rate schedule:** linear warm-up over 2% of the total steps, cosine to 0 at the last step. This is the recipe's rule, unchanged. Warm-up is **282 steps** (150 in the 7,500-step runs) and the cosine ends at step **14,118**.
- **Relaxed (Gumbel-softmax) warm-up:** the recipe constant is kept, not rescaled: **1,500 steps**, τ annealed linearly 1.0 → 0.3, then hard straight-through draws. Its purpose is to prevent early collapse, which depends on the early steps, not on the total length.
- No midpoint pause or stop rule. A STOP file would only be an operational halt.
- Preserved checkpoints:
  - every 500 steps;
  - step 3,750 (step-matched to the earlier comparisons);
  - step 7,059 (120,003 direct video rows, exposure-matched to the baselines' step-3,750 checkpoints);
  - the final step 14,118.
- Note: E2 at step 7,500 is not HRCv2x at step 7,500. Both have the same exposure, but E2 is at an earlier phase of a longer LR schedule. The comparison is reported as a schedule effect.

**12.4 E1: G-FLAT with HRC's reconstruction objective and mask distribution** (arm `GFLATardm_s<seed>`, seeds 40 and 41).
- **Unchanged from G-FLAT** (`study3/train_gen3.py --arm flat`):
  - the network `Mo.AOGen` (660 tokens, 12.635 M), initialized from torch seed = seed;
  - data stream `Source(1000·seed)` and tokenizer A_ovr;
  - 7,500 steps of 32, AdamW 4e-4, betas (0.9, 0.95), wd 0.01, 2% warm-up (150 steps) then cosine, clip 1, fp16;
  - 10% visible-code corruption.
- Every row is a direct video row: 32 per step, 240,000 in total, the same exposure as G-FLAT.
- **Changed: only the mask distribution and the loss estimator.** They are set to those of HRC's video rows, with no concepts:
  - The 32 rows take HRC's video roles in HRC's video proportions: `role_counts(32, {R .25, R1 .10, R2 .05, R0 .05, RH .10} / 0.55)` = R 14, R1 6, R2 3, R0 3, RH 6.
  - Rows R / R1 / R2 / R0: k ~ U{1..340} positions hidden uniformly at random (`hrc_loss.ardm_mask`). Rows RH: all 340 hidden.
  - Per-row loss: the mean cross-entropy over that row's hidden positions, i.e. L_ARDM / N, the N/k-weighted ARDM estimator.
  - Batch loss: Σ_r W_r · mean over role r's rows, with W from `hrc_loss.WEIGHTS` (R 1.0, R1 0.25, R2 0.10, R0 0.10, RH 0.25). This is exactly the realizer part of `hrc_loss.step_loss` divided by N.
  - The expected loss therefore equals HRC's realizer objective with the concepts removed, whatever the row counts. Without concepts, the R / R1 / R2 / R0 rows differ only in weight.
- G-FLAT's objective, for comparison: cosine-distributed k (`flat_masks`), with cross-entropy pooled over all masked tokens of the batch.
- Preserved checkpoints: every 500 steps, `gen_120k.pt` at step 3,750, and the final step 7,500.
- E1 tests the objective without concepts. It cannot test an interaction between the objective and concept conditioning; this limitation is stated with the result.

**12.5 Evaluation.** Metrics, contexts, keys and sample counts are those already in use.
- **E2, learning curves.** `curve2` runs at every preserved checkpoint on contexts 0..255, giving LEGAL, VREF, IDN, COV / ceiling and DET_px. Conditions: PRIOR (fwd2-protocol plans), ORACLE (posterior) and NOPLAN, plus COV from 64 × 16 PRIOR draws.
- **E2, concept information and emergence.** `hrc_diag` runs at steps 1,500, 3,750, 7,059, 7,500, 10,000, 12,500 and 14,118. It reports true / shuffled / none per level, z² given z¹, active slots, code diversity, video dependence and collapse typing.
- **E2, information placement (question D).** `post` runs at steps 3,750, 7,059 and 14,118, followed by the corrected probe set of §12.8.
- **E2, final.** `fwd2, oracle, cond, fixc, post, lik, cost, visual` at step 14,118, as for HRCv2x. `passes8` is omitted because it addresses no question here.
- **E1.** The Study 3 fwd2 protocol (`study3/eval3.py` std: 2,048 dev2 contexts with keys 41_001 / 41_501, COV 256 × 16 with keys 41_002 / 41_502, the 8-pass sampler of the G-FLAT arm). It runs at the final step and at step 3,750: the code path of `hrc_baseline_mid.py`, reproduction-checked there. Curves run at every 500-step checkpoint on contexts 0..255 with the same keys, plus COV 64 × 16.
- **Baselines.** The existing final and step-3,750 evaluations of G-FLAT and G-HIER are reused, not retrained.

**12.6 Curve axes.** Every curve is reported against four axes:
- optimizer steps;
- direct video-reconstruction rows: 17 per step for HRC, 32 per step for E1, G-FLAT and G-HIER;
- total training FLOPs: per-row training GFLOPs from `results/hrc/cost_cpu.json` (HRC 56.005, G-FLAT network 53.008) × 32 rows × steps;
- measured GPU time: the training log's wall seconds. This is on a shared GPU, so it is reported as measured, with that caveat.

**12.7 Research questions and decision rules** (fixed now).
Δ means model − baseline in LEGAL and VREF. It is computed under the fwd2 protocol on 2,048 contexts with a paired bootstrap 95% CI (as in §11), at each seed.

- **A. Does matching video-reconstruction exposure close the gap?** E2 PRIOR at step 14,118 is compared with G-FLAT and G-HIER final; all three have 240,000 direct video rows.
  - *closed*: Δ ≥ −0.03 (point estimate) in LEGAL and VREF against both baselines at both seeds. *superior* additionally requires the original primary rule against G-HIER: ≥ +0.03 with CI > 0 in LEGAL and VREF at both seeds.
  - *narrowed*: not closed, but the gap to G-HIER shrinks by ≥ 50% relative to HRCv2x at 7,500 in both metrics at both seeds. The HRCv2x gaps are LEGAL −0.209 / −0.218 and VREF −0.147 / −0.142.
  - Otherwise: *not closed*.
  - Secondary comparisons: E2 at step 7,059 against the baselines at step 3,750 (120 k rows each), and E2 at step 7,500 against HRCv2x at 7,500 (the schedule effect).
- **B. Is HRC's reconstruction objective responsible for the gap?** Δ_obj = E1 − G-FLAT final.
  - *objective hurts*: Δ_obj ≤ −0.03 with the CI upper bound < 0, in LEGAL or VREF, with the same sign at both seeds.
  - *objective helps*: Δ_obj ≥ +0.03 with CI > 0 in both metrics at both seeds.
  - *not responsible*: |Δ_obj| < 0.03 in both metrics at both seeds.
  - Otherwise: *inconclusive*.
  - Also reported: the share of HRCv2x's gap to G-FLAT accounted for, (G-FLAT − E1) / (G-FLAT − HRCv2x PRIOR), per metric and seed.
- **C. Does longer training strengthen or weaken the learned hierarchy?** E2, per seed, comparing step 7,059 with step 14,118. The quantities are from `hrc_diag` and `lik`: z¹ true − shuffled, z² true − shuffled, z² given z¹, and the §4 emergence tests T3 / T4.
  - *strengthens*: none of the three gains falls by more than 5% (relative), at least one rises by ≥ 10%, and no T3 / T4 test goes from pass to fail.
  - *weakens*: any of the three gains falls by > 20% (relative), or T3 / T4 goes from pass to fail.
  - Otherwise: *stable / mixed*.
  - Code diversity (distinct codes per level) and active slots are reported alongside.
- **D. Does the model keep future-specific information in the concepts while relying on the context for already-observed information?** Posterior codes at steps 3,750, 7,059 and 14,118, probed with the §12.8 method: ridge, 2-fold by context parity, 1,000 label permutations.
  - Future-specific targets: motion (final − initial position) / 10 and final position. Measure: R² gain of context + z over context alone.
  - Observed information: digit identity, which is constant and visible in the context. Measures: identity accuracy from z alone, and the identity gain of pooled context + z over pooled context.
  - *yes*: both future-specific gains are significant (permutation p < 0.01) at both seeds, AND the identity-beyond-context gain is not significant (p ≥ 0.01) at both seeds.
  - *no, future information missing*: a future-specific gain is not significant.
  - *no, observed information duplicated*: the identity-beyond-context gain is significant.
  - Identity accuracy from z alone is reported with its CI and permutation p. No claim of zero identity information is made unless the evidence supports it.

**12.8 Identity-probe correction** (CPU; independent of GPU training; v1 results preserved).
- `post.pt`'s `z1` / `z2` are keyed **Gumbel draws** from q (`hrc_sample.posterior_plan`), not argmax codes. In `identity_probe.json` (v1) the conditions `argmax_onehot` and `knn_hamming` are therefore relabelled *sampled-code one-hot* and *sampled-code kNN* (verified in `posterior_plan`: `kd.gumbel` with tags TAG_Q1 / TAG_Q2). The saved soft `q2` is conditioned on the sampled z¹, so v1's `soft_q` for z² and for both levels is labelled *soft q, z² given sampled z¹*.
- v2 (`identity_probe_v2.json`) adds deterministic codes: z¹ = argmax q1, and z² = argmax of q(z² | c, v, z¹ = argmax z¹), recomputed on the CPU with the posterior encoder.
- For every probe, v2 reports a bootstrap 95% CI over contexts and a permutation test against chance (1,000 permutations of labels across contexts; the probe is refit on every permutation).

**12.9 Addendum (user direction 2026-12-30, written while E2 trains: no E2 result beyond its step-500 validation has been seen). Two separate dimensions, and eval-only tests of learned organization.**
The research hypothesis is that a model should discover how to organize its own future representations instead of inheriting a designed hierarchy. HRC is therefore judged on two dimensions, reported separately. Neither is folded into the other, and §12.7 A–D are unchanged.

1. **Generation quality.** E2 PRIOR at step 14,118 against G-FLAT and G-HIER final, using the §12.7 Δ and CIs.
   - *matches G-FLAT*: Δ ≥ −0.03 (point estimate) in LEGAL and VREF at both seeds.
   - The gap to G-HIER is reported alongside. Beating G-HIER is not required for this dimension.
2. **Representation quality.** *genuinely learned hierarchical organization* requires all of the following at both seeds, at step 14,118:
   - (i) each level is informative: true − shuffled gain with CI > 0 (lik);
   - (ii) z² adds beyond z¹: gain2_given_1 CI > 0;
   - (iii) the levels are distinct: the preregistered T3 and T4 tests pass;
   - (iv) question D is answered *yes*.

**Learned organization: eval-only analyses** (CPU, from the per-video `lik` arrays on 1,024 contexts, with HRCv2x at 7,500 and E2 at 7,059 / 14,118). Each comes with a direction rule fixed now. The analysis uses Spearman ρ with a 2,000-resample bootstrap CI over contexts and a 1,000-permutation p-value. Per-video uncertainty U = the mean pairwise distance of the dataset's 16 simulated futures of that context (`ev.sim_samples`).
- **Q1. Different levels for different videos?** Per-video coarse share s = gain1 / (gain1 + gain2_given_1), restricted to videos with gain > 0.
  - Reported: the spread of s, and its cross-validated predictability from video properties (U, the number of determined frames, the frame-4 state): ridge R², with a permutation p.
  - *yes*: R² > 0 with p < 0.01 at both seeds. A wide spread alone does not count, because it could be noise.
- **Q2. Does the model decide when coarse is sufficient?** Per video, whether the fine level adds information: gain2_given_1 compared against its shuffled control.
  - *yes*: the share of videos where z² adds nothing is related to U (ρ(U, gain2_given_1) > 0, CI > 0), at both seeds. That is, coarse suffices more often for less uncertain futures.
- **Q3. More detail for more uncertain futures?** ρ between U and the per-video KL of the fine level (Σ kl2_slot), and between U and the per-video number of active fine slots (KL_slot > 0.1 nats).
  - *yes*: ρ > 0 with CI > 0 for the KL at both seeds.
  - The slot counts are fixed (8 + 16), so allocation can show only as how much information each slot carries per video. Allocation within a video (which digit is uncertain) is not measured.
- **Q4. Can later concepts change earlier decisions?** Not testable here. Bidirectional revision (role V) is disabled in every run (share 0). It is the §8 follow-up and needs separate approval.
- **Q5. Does the hierarchy improve through experience?** Answered by §12.7 C over E2's checkpoints.

These are descriptive, exploratory tests. They do not change any verdict, and the HRCv2x analyses are labelled post hoc.

**12.10 Outcome (written 2026-12-31 after every §12 result; nothing above is changed).** Source: `results/hrc/exp12_analysis.json` (from `hrc_analyze_exp12.py`); probes `results/hrc/probes/HRCe2_s4*_{at3750,at7059,final}.json`; diag `results/hrc/diag/HRCe2_s4*_diag.json`. The label is EXPLORATORY: post hoc with respect to Phase B. The preregistered T2 midpoint failure of HRCv2 and every §11 result stand.

*Execution and deviations.*
- At 2026-12-31 01:15:31, every CUDA process of this project failed at the same instant with `CUDA error: unknown error`. This was a device-level fault, not a code error (logs `exp12_e2_at7059_s40.log`, `exp12_e2_final_s41.log`, `exp12_train_GFLATardm_s4*.log`).
  - The E1 trainers resumed from `ckpt.pt` at step 2,500 as planned. The resume restores the model, optimizer, scheduler, AMP scaler, RNG and data-stream state, so the run is equivalent to an uninterrupted one. About 400 steps of GPU time were repeated, so E1's measured GPU seconds are inflated.
  - The two E2 evaluation chains stopped. `hrc_run_exp12_resume.py` re-ran the same chain steps with the same arguments. `hrc_eval.py` skips items that already exist.
  - No setting, threshold or item was changed.
- Ledger: 7.64 union GPU-h of the 16 h cap. E3 (compute-matched baselines) was not run; it is deferred by the user, not removed.
- The HRCv2x probe v2 (`probe_v2_HRCv2x_s40.log`, CPU) is still running. Its identity-from-z part is complete. It does not enter any §12 verdict.

*A. Does matching exposure close the gap? **Narrowed** at both seeds (not closed, not superior).*

E2 PRIOR at step 14,118 (240 k direct video rows), Δ (paired bootstrap 95% CI), fwd2 protocol, 2,048 contexts:

| | s40 | s41 |
|---|---|---|
| E2 − G-HIER, LEGAL | −0.054 [−0.081, −0.027] | −0.065 [−0.092, −0.038] |
| E2 − G-HIER, VREF | −0.008 [−0.030, +0.015] | −0.026 [−0.049, −0.004] |
| E2 − G-FLAT, LEGAL | −0.037 [−0.065, −0.010] | −0.038 [−0.065, −0.011] |
| E2 − G-FLAT, VREF | +0.002 [−0.021, +0.024] | −0.001 [−0.023, +0.021] |
| gap to G-HIER shrink vs HRCv2x, LEGAL / VREF | 74% / 95% | 70% / 81% |

- Exposure-matched at 120 k rows (E2 at 7,059 vs the baselines at 3,750):
  - E2 − G-FLAT: LEGAL −0.023 / −0.003, VREF +0.013 / +0.008, all CIs including 0;
  - E2 − G-HIER: LEGAL −0.104 / −0.070, VREF −0.069 / −0.056.
- Compute: E2 used 25.3 training PFLOPs against 12.7 for each baseline (counted per row; E2's 32 rows per step include 15 that are not video reconstruction). At about 12.7 PFLOPs, E2 (step 7,059, mid-schedule) has LEGAL 0.32 / 0.33 on contexts 0–255, against G-FLAT final 0.51 / 0.46. Exposure matching therefore did **not** match compute. The compute question remains open (E3).
- Schedule effect at step 7,500 (256 contexts, E2 − HRCv2x): PRIOR LEGAL −0.027 / −0.066 and VREF −0.051 / −0.070, with CIs including or touching 0. This is expected, since E2 is mid-cosine at 7,500.
  - *[Erratum, 2026-12-31, see §12.11: s41 PRIOR VREF −0.070 has CI [−0.137, −0.004], which excludes 0. The sentence above is kept as originally written.]*
- Oracle (posterior codes from the true future): LEGAL 0.539 / 0.519, VREF 0.743 / 0.731, which is level with G-HIER. The remaining E2 deficit is in the prior plan, not in realization.

*B. Is the objective responsible? **Objective hurts*** (LEGAL and VREF, both seeds, every CI upper bound < 0).
- E1 (G-FLAT network and exposure, with HRC's ARDM objective and mask distribution) − G-FLAT, final:
  - s40: LEGAL −0.117 [−0.142, −0.092], VREF −0.049 [−0.071, −0.027];
  - s41: LEGAL −0.099 [−0.125, −0.073], VREF −0.065 [−0.086, −0.044].
- It accounts for 61% / 52% of HRCv2x's LEGAL gap to G-FLAT, and 36% / 56% of the VREF gap.
- At step 3,750: LEGAL −0.067 / −0.087, VREF −0.035 / −0.095.
- E1 IDN 0.55 / 0.61 (2,048 contexts). On contexts 0–255: E1 0.60 / 0.66, against G-FLAT 0.38 / 0.48.

*C. Does longer training strengthen or weaken the hierarchy? s40 **strengthens**, s41 **weakens** (mixed across seeds).*
- Gains, 7,059 → 14,118 (nats):
  - s40: z¹ true − shuffled 5.42 → 7.57 (+40%); z² true − shuffled 18.68 → 24.87 (+33%); z² given z¹ 6.75 → 7.26 (+7.5%);
  - s41: 10.37 → 14.71 (+42%); 19.03 → 24.46 (+29%); 5.83 → 6.95 (+19%).
  - No gain fell at either seed.
- s41's verdict follows the preregistered pass → fail clause: T3 passed at 7,059, where the coarse and full gains were both only 0.025 LEGAL, and fails at 14,118, coarse 0.037 vs full 0.148.
  - At s40, T3 fails at both checkpoints (0.004 vs 0.066, then 0.047 vs 0.137).
  - T4 passes at both checkpoints at both seeds (D¹ 3.19 / 3.80 px at the final).
- Code diversity contracts during training while the information gains rise. Distinct codes per level, step 1,500 → 14,118:
  - z¹: 131 → 20 at s40, 191 → 5 at s41;
  - z²: 193 → 8 at s40, 220 → 15 at s41.
  - Active slots stay 8 / 16, and video dependence (TV) is stable or rising.
- T1 (§4.1) flags at s40 final: the z¹ level KL is 1.81 nats, below 2. It does not flag at s41 (3.21).

*D. Future-specific information in z, observed information left to the context? **Yes** at both seeds, at all three checkpoints.*
- Deterministic codes, final:
  - R² gain of context + z over context: motion 0.145 / 0.140, final position 0.315 / 0.305, every p = 0.001.
  - Identity gain over pooled context: ordered −0.067 / −0.076 (p 0.36 / 0.67), unordered −0.065 / −0.071 (p 0.39 / 0.49).
- Identity from z alone is weak but not zero:
  - deterministic soft-both, ordered: 0.133 / 0.132 at 3,750 (chance 0.123, permutation p = 0.001);
  - one-hot deterministic codes are at or near chance.
- The identity criterion is a null result, and this design cannot separate "relies on the context" from "cannot carry identity". The positive future-specific gains are the informative half.

*Two dimensions (§12.9).*
1. **Generation quality: does not match G-FLAT** at either seed, by the preregistered margin.
   - The miss is LEGAL only: −0.037 / −0.038 against a −0.03 margin, with CIs excluding 0. VREF matches (+0.002 / −0.001).
   - The gap to G-HIER is −0.054 / −0.065 LEGAL and −0.008 / −0.026 VREF.
2. **Representation quality: genuinely learned hierarchical organization is not established** at either seed.
   - Passed: (i) each level informative, (ii) z² adds beyond z¹, (iv) D = yes.
   - Failed: (iii), because T3 flags at both seeds. z¹ alone recovers 34% (s40) and 25% (s41) of the full plan's LEGAL gain, against the 50% required.

*Learned organization (descriptive; E2 final, HRCv2x labelled post hoc).*
- **Q1, different levels for different videos: no** at both seeds. The coarse share varies widely (10–90%: −0.69 to 1.11 at s40), but video properties do not predict it: R² −0.03 / −0.21, p 0.21 / 0.52.
- **Q2, coarse sufficient for low-uncertainty futures: no.**
  - ρ(U, gain2_given_1) is 0.080 [0.018, 0.142] at s40 and 0.025 [−0.036, 0.082] at s41; the rule requires both seeds.
  - z² adds nothing for 28% / 30% of videos.
- **Q3, more detail for more uncertain futures: yes** at both seeds.
  - ρ(U, fine KL) 0.472 [0.422, 0.521] / 0.456 [0.405, 0.503]; HRCv2x 0.29 / 0.12; E2 at 7,059 0.39 / 0.41.
  - The fine-level ρ now exceeds the coarse-level ρ (0.35 / 0.37), whereas HRCv2x s41 had the reverse (0.12 vs 0.42). This comparison was not preregistered.
- **Q4: not testable** (revision is disabled).
- **Q5: mixed** (see C).

*Capability status after §12 (not conflated):*
- Video-specific concepts: demonstrated.
- Two useful levels: supported. Both levels are informative, and z² adds beyond z¹, at both seeds.
- Distinct hierarchical roles: not established. T3 fails at both seeds, and the coarse level carries too little of the plan.
- Adapting allocation to uncertainty: partial evidence. Q3 is yes; Q1 and Q2 are no.
- Revising earlier concepts: not implemented.
- Improving its own organizational strategy: not demonstrated.

*Prediction check:* before the results, the prediction was "narrowed, not closed: about −0.05 to −0.10 against G-HIER, roughly level with or a little below G-FLAT". The outcome is consistent with it.

### 12.11 Post-§12 CPU audit and erratum (2026-12-31; exploratory; no verdict changes)

This audit was requested after commit 5769a9f. It is CPU only and post hoc. Full results and the next proposal are in
`hrc/PROPOSAL_HRC_NEXT.md` §1–§3; the numbers are in `results/hrc/audit12/`.

- **Erratum (§12.10, schedule effect):** "CIs including or touching 0" is wrong for s41 PRIOR VREF at step 7,500:
  −0.070 [−0.137, −0.004], which excludes 0. s41 PRIOR LEGAL −0.066 touches 0 (upper bound 0.000). The s40 effects
  include 0. No verdict depends on the schedule effect.
- **Spearman:** recomputed with average ranks. Only the fully tied `rho_U_active_fine_slots` moves (s40 0.418 →
  0.458; s41 0.387 → 0.397). Q2 "no" and Q3 "yes" stand. The original analysis (`exp12_analysis.json`) is
  unmodified.
- **Q2 control:** the text of §12.9 says "shuffled control", but the code compares against hiding z². A z²-shuffle
  with z¹ fixed (shared masks) gives larger gains (24.5 / 20.8 nats against 7.7 / 6.9) and no correlation with U
  (ρ 0.02 / 0.01). The answer "no" is robust to the choice of control. The original Q2 answer stands as computed.
- **T1 at s40 final** (kl1 1.81 < 2) is reported as a failed gate. It is a partial slot collapse (3 of 8 slots put
  more than 90% of their mass on one code) with rising information per nat (2.69 → 4.18). §12.9 C ("s40
  strengthens") is unchanged.
- **REGEN:** the T3 verdict is unchanged. A likelihood factorial shows that a z² generated from z¹* is not better
  than a plausible uninformed z² (−0.7 nats, CIs include 0), and that about 60% of z¹*'s effect is direct. REGEN is
  therefore not evidence of a learned hierarchy.
- **Trajectory probes:** these are exploratory. The first run used 1,000 permutations; the remaining runs use 200
  (p resolution ≈ 0.005), with user approval (2026-12-31).
- confirm2, confirm3 and the Study 1 pool remain sealed. No preregistered threshold was changed.

## 13. B-opp and the REGEN matched control (user approval 2026-12-31; preregistered here before either is launched)

User approval (2026-12-31): "Approved: B-opp + the REGEN matched control, inference only, within the existing 16-hour
cap." Design rationale: `hrc/PROPOSAL_HRC_NEXT.md` §5.6 and §2.2. Code: `hrc/hrc_bopp.py`. Tests:
`tests/test_hrc.py::bopp_*` (CPU; all pass before launch). Marker: `runs/hrc/BOPP_APPROVED`. Everything here is
**EXPLORATORY**. Inference only, on the E2 final checkpoints (HRCe2_s40, HRCe2_s41), dev2 contexts only. No training,
no change to the model, and revision is not added to M. confirm2, confirm3 and the Study 1 pool stay sealed. No §4 /
§11 / §12 verdict changes.

### 13.1 Question

Can changing one coarse concept of the model's own plan, followed by regenerating the dependent fine concepts, produce
a better *generated* future than spending the same realization budget on fine-only regeneration or on realization
noise? Three questions are kept separate:
1. **Opportunity in actual outcomes**: selection by a consequence oracle, evaluated on fresh realizations.
2. **Findability without the scorer or the true future**: model-internal selectors.
3. **Oracle score alone**: §12.11 / PROPOSAL §1.7. Not redone, and never used as evidence of improvement.

### 13.2 Design (dev2 contexts 0..255 per seed)

- **Base plan:** zb = (z1b, z2b), the fwd2 PRIOR plan (keys 41_001).
- **Candidate categories**, 8 candidates each:

| category | candidate j |
|---|---|
| EDIT | z1b with slot j set to the most probable code of p_fac(z1_j \| c) other than z1b_j; then z2 ~ p(z2 \| c, z1) with keys 48_100 + j |
| FINE | z1b kept; z2 ~ p(z2 \| c, z1b) with keys 48_100 + j (the same keys as EDIT) |
| WHOLE | (z1, z2) ~ prior, keys 48_200 + j |
| REAL | zb |

- **Realizations:**
  - Every candidate is realized once with selection keys 48_300 + j.
  - Independently of any selection, every candidate is also realized 4 times with fresh keys 48_400 + k. REAL's fresh
    realizations are the base plan's (BASE).
  - A selected candidate's outcome is **only** read from its 4 fresh realizations, never from the draw used to
    select it.
- **Selectors**, applied to each category; ties go to the lowest index:
  - **ORACLE:** argmax of s = LEGAL + VREF − 10⁻³·min(VREF_dist, 100) on the selection draw. It uses the context's 64
    valid futures: privileged, a consequence oracle.
  - **PLAN:** argmax of log p_fac(z1 | c) + log p(z2 | c, z1).
  - **CONS:** argmax of the number of slots where argmax q(z1 | c, v_sel) equals the candidate's z1; ties go to PLAN.
  - **RAND:** keyed uniform choice (numpy seed 48_500 + category index).
- **Metrics per context**, as means over the 4 fresh videos:
  - LEGAL, VREF, IDN, DET_px, VREF_dist;
  - COV4: the share of the 64 valid futures within EPS_COV of any of the 4 videos, a fixed-count diversity and
    coverage measure.
- **Also reported:**
  - selection inflation: selection-draw score against fresh score;
  - candidate-pool diversity: variance of final positions across the 8 candidates;
  - revision success and harm rate: share of contexts where the selected candidate's fresh mean s is above or below
    BASE's;
  - generator and encoder passes per context for each arm as a deployed method (`passes_per_context`).
- **Statistics:** paired bootstrap over contexts, 2,000 resamples, 95% percentile CIs.

### 13.3 Decision rule (mechanical; `hrc_bopp.decide`)

**GO for B-learn** if and only if, at **both** seeds, both of these hold on the fresh realizations, each in LEGAL
**and** VREF, with paired CI lower bounds > 0:
- EDIT.ORACLE − FINE.ORACLE;
- EDIT.ORACLE − BASE.

Otherwise B stops, as PROPOSAL §5.6 says.

**Not gating, reported with any B-learn result:**
- EDIT.ORACLE − WHOLE.ORACLE.
- Readout 2: EDIT.{PLAN, CONS, RAND} against BASE and against each other.
- The captured share of the oracle gain, (EDIT.sel − EDIT.RAND) / (EDIT.ORACLE − EDIT.RAND), for LEGAL and VREF.
- Model-selected FINE and WHOLE controls.
- If PLAN or CONS captures most of the oracle gain, a learned mechanism must beat that selector.

No threshold above is changed after results.

### 13.4 REGEN matched control (dev2 contexts 0..511, realization keys 41_501 = cond's)

- **Z1_Z2PRIOR:** z1* from cond.pt plus z2 from the context's own fwd2 PRIOR plan, i.e. plausible but not informed by
  z1*.
- **REGEN_RERUN:** z1* plus cond's z2_regen, re-realized here. Its agreement with cond's REGEN is reported, and the
  contrasts use the rerun.
- z1* plus uniform-random z2 is cond's existing RANDZ2, with the same keys; it is reused.
- **Rule, per seed:**
  - REGEN_RERUN − Z1_Z2PRIOR LEGAL CI lower bound > 0: "coarse-to-fine organization contributes";
  - else REGEN_RERUN − COARSE LEGAL CI lower bound > 0: "filler effect";
  - else "inconclusive".
- The T3 verdict (§12.9) is unchanged whatever the outcome.

### 13.5 Compute

- **Estimate:** about 34 k generated videos per seed (8,192 selection, 24,576 fresh, 1,024 BASE) plus 1,024 for the
  REGEN control. That is about 0.15–0.2 union GPU-h per seed; the two seeds run sequentially, because the GPU is
  shared.
- **Cap:** the ledger cap stays 16.0 h (7.64 h used before §13).
- **CPU scoring:** about 20–30 videos/s per process.

### 13.6 Outcome (2026-12-31; written after the results; rules applied as preregistered)

`results/hrc/bopp/bopp.json`. GPU: 354 s and 361 s of generation. Ledger: 7.64 → 7.85 h (0.21 h). Every value below is
s40 / s41, a paired mean difference on the fresh realizations with its 95% CI, over 256 contexts.

**§13.3 decision: GO_B_learn = false. B stops here, as PROPOSAL §5.6 says.**

| contrast | LEGAL s40 | LEGAL s41 | VREF s40 | VREF s41 |
|---|---|---|---|---|
| EDIT.ORACLE − FINE.ORACLE | −0.016 [−0.049, 0.017] | +0.002 [−0.029, 0.034] | −0.006 [−0.037, 0.023] | +0.007 [−0.023, 0.036] |
| EDIT.ORACLE − BASE | +0.039 [−0.002, 0.079] | **+0.057** [0.018, 0.097] | **+0.057** [0.021, 0.092] | **+0.052** [0.022, 0.083] |
| EDIT.ORACLE − WHOLE.ORACLE (not gating) | −0.023 [−0.066, 0.019] | −0.012 [−0.050, 0.028] | −0.035 [−0.072, 0.000] | −0.016 [−0.053, 0.021] |
| FINE.ORACLE − BASE | **+0.055** | **+0.055** | **+0.062** | **+0.045** |
| WHOLE.ORACLE − BASE | **+0.062** | **+0.068** | **+0.092** | **+0.067** |

Bold means the CI excludes 0.

**Readout 1.**
- Picking the best of 8 candidates with the consequence scorer improves fresh outcomes by about 0.04–0.07 LEGAL.
- Coarse edits give no more than fine-only regeneration with the same keys and budget, and whole-plan resampling
  gives slightly more.
- **Selection inflation is large.** The selected draw has LEGAL 0.81–0.86, but its fresh realizations have
  0.42–0.50. Most of what the scorer "finds" in one draw is realization luck.
- **Mechanism:** with the same z² keys, an edited z¹ slot leaves 88% / 95% of the regenerated z² slots unchanged.
  Top-down coupling is too weak for a coarse edit to propagate, so a coarse edit acts mostly as a fine resample.
- A video generated from an edited plan encodes back to its own z¹ less often: 6.06 of 8 slots for EDIT against 6.82
  for BASE at s40, and 4.21 against 4.40 at s41. The edited slot is often not expressed in the video.

**Readout 2 (not gating).** Model-internal selection without the scorer:
- EDIT.PLAN − BASE: LEGAL **+0.047 / +0.052**, VREF +0.021 / +0.031 (n.s.).
- EDIT.CONS − BASE: LEGAL +0.016 / **+0.046**.
- EDIT.RAND − BASE: LEGAL +0.031 / +0.021 (n.s.).
- PLAN − RAND: +0.016 / +0.031 (n.s.).
- The captured shares are undefined or very wide, because the oracle edit's own margin over RAND is small.
- **The strongest achievable selector** was plan-likelihood reranking of 8 whole prior plans (WHOLE.PLAN − BASE):
  LEGAL **+0.065 / +0.102**, VREF **+0.050 / +0.039**. Its cost is identity: IDN −0.032 / **−0.077**. This is
  reranking, not revision, and at 44 generator passes per context against 8 it is not compute-matched.

**Validity, identity, trajectory, diversity:**
- Scorer-selected arms lower IDN slightly (−0.02 to −0.05; significant only for WHOLE.ORACLE at s40) and lower
  VREF_dist (trajectory error) by 0.18–0.33.
- COV4 is unchanged or slightly higher (+0.012 to +0.027), so selection did not reduce coverage.
- Coarse-edit pools are a little more diverse than fine-only pools (final-position variance 126 / 119 against
  115 / 110) and less diverse than whole-plan pools (140 / 149).

**Revision success / harm** (fresh mean s against BASE): EDIT.ORACLE improves 59% of contexts and harms 41%, at both
seeds. EDIT.PLAN improves 53% / 57%.

**REGEN matched control (§13.4):**

| | s40 | s41 |
|---|---|---|
| REGEN_RERUN − Z1_Z2PRIOR, LEGAL | −0.002 [−0.049, 0.045] | **+0.076** [0.029, 0.123] |
| Z1_Z2PRIOR − COARSE, LEGAL | +0.043 [−0.004, 0.088] | +0.016 [−0.031, 0.061] |
| Z1_Z2PRIOR − RANDZ2, LEGAL | **+0.088** | **+0.082** |
| rule outcome | "inconclusive" (REGEN does not beat COARSE) | "coarse-to-fine organization contributes" |

- REGEN_RERUN reproduces cond's REGEN exactly (100% of detections equal).
- **Caveat on the s41 label:** Z1_Z2PRIOR pairs z1* with a z² generated for a *different* z¹, the prior's own. The s41
  effect therefore shows that a fine plan consistent with the coarse plan generates more legal videos than an
  inconsistent one. That is a form of coarse-to-fine dependence, but not necessarily information about the true
  future: the likelihood factorial in §12.11 found no true-future advantage for the informed z².
- At s40, REGEN behaves like a plausible filler.
- **The §12.9 T3 verdict (fails at both seeds) is unchanged.**

No threshold was changed. Everything here is exploratory.


## 14. SD-HRC experiment S1: is the learned dependency structure the right one, and what does it cost? (preregistered 2026-12-31, before any S1 training or result)

**Status:** the user approved writing this preregistration and the evaluation script on the CPU only ("Proceed with
the S1 preregistration and evaluation script on CPU only."). **Nothing in this section has been launched.** S1 needs a
separate approval; only then is `runs/hrc/SD_S1_APPROVED` written. Everything here is **EXPLORATORY**. dev2 only.
confirm2, confirm3 and the Study 1 pool stay sealed. No §4, §11, §12 or §13 verdict changes.

- **Design rationale:** `hrc/PROPOSAL_HRC_SELECTIVE.md` §2–§7.
- **Code:**
  - `hrc/hrc_sd.py` (model, gates, schedule, revision, the S1 budget check);
  - `hrc/hrc_sd_train.py` (fine-tuning);
  - `hrc/hrc_sd_eval.py` (this section's measurements, `decide`, `labels`);
  - `hrc/hrc_sd_run_s1.py` (the runner: §14.2 order, §14.6 budget condition).
- **Tests:** `tests/test_hrc.py::sd_*`, all CPU; all must pass before launch.

### 14.1 Question

Fine-tune the E2 generator with a learned, context-dependent, sparse dependency structure over its 24 concept slots.
Two questions:
1. Does the structure cost likelihood?
2. Is it the right structure? That is, does it beat a random structure of the same density, agree with the dependence
   the dense model actually measures, and respect the simulator's known factorization (two digits that never
   interact)?

S1 is the feasibility gate for S2 (selective revision at equal compute).

### 14.2 Arms and training (both seeds 40 and 41; `hrc_sd_train.py`)

**Arms:**

| arm | gate mode | gates |
|---|---|---|
| **SDd_s<s>** | dense | every edge open; isolates the architecture change (single-hop, relay-free plan rows, L role) |
| **SDl_s<s>** | learned | hard-concrete gates g_ij(c), L0 price λ = 0.02 nats per edge per context |
| **SDr_s<s>** | fixed | random graph `hrc_sd.random_graph(d, 63_000 + s)`, where d = SDl_s<s>'s mean binary evaluation density over dev2 0..1023 (§14.3 `lik`). Trained after SDl_s<s>. **Not trained at a seed where SDl fails R3** (that seed's gate has already failed; the compute is not spent) |

**Identical for every arm of a seed:**
- initialization: `runs/hrc/gen_HRCe2_s<s>/gen.pt`;
- 3,000 steps;
- batch 32 + 4 leave-few-out rows;
- recipe v2 shares, free bits, corruption;
- data stream `simcoupled.Source(1000·s + 500)`;
- trunk LR 1.2e-4 (0.3 × E2's peak), warm-up 200, cosine to 0; gate LR 3e-3; b0 = 3;
- validation every 500 steps on dev2 0..255.

**No λ search** and no other hyperparameter search. The optional template arm Hh (proposal §7) is **not** part of S1.

**Run order:** (SDd_s40 ‖ SDl_s40), then (SDd_s41 ‖ SDl_s41), then `lik` for SDl, then (SDr_s40 ‖ SDr_s41), then the
remaining evaluation stages.

**Stop rule:** a run with a non-finite loss stops. It is reported and not re-run without approval.

### 14.3 Measurements (`hrc_sd_eval.py`; sizes and keys fixed here)

Notation:
- z* is an arm's own posterior-argmax code: q(z1 | c, v) argmax, then q(z2 | c, v, z1*) argmax.
- G is the arm's binary evaluation graph (learned: 1[test-time hard-concrete > ½]).

| stage | device | contexts | what |
|---|---|---|---|
| `lik` | GPU | dev2 0..1023 | **(a) random-mask plan conditional cross-entropy (RM-CE)** of z*: 8 masks per context, k ~ U{1..24} hidden slots, nats per context = 24 × mean CE over the hidden slots, averaged over the masks. The masks come from a CPU generator seeded 62_001·10⁵ + context id, so they are identical for every arm and device. **(b) gated bound:** rec_full (dense video path, `hrc_lik.lik_stats`, E2's `item_lik` keys 44_001, 4 masks) + Σ KL(q1 ‖ p_G(z1 \| c)) + Σ KL(q2 ‖ p_G(z2 \| c, z1)) on the same posterior draws. **(c)** leave-one-out CE (graph colouring). **(d)** G, P(open), and z* on 0..2047 |
| `struct` | GPU, fp32 | dev2 0..255 | **SDd only:** I[c, i, j] = KL( p_D(z_j \| c, z*_{−j}) ‖ p_D(z_j \| c, z*_{−{i,j}}) ), exact over the 256 codes. This is the information slot i's value adds about slot j in the dense model of the same seed and fine-tune, in the leave-one-out configuration revision uses. 300 plan passes per context |
| `sem` | CPU | probes on 0..2047, gates on 0..255 | **per-slot digit attribution** from the arm's own z*: ridge (α = 1, 2-fold by context parity). gain_d(s) = R²(lin + one-hot z*_s → digit d's positions at frames 5..14) − R²(lin → same), where lin is the standardized simulator state at frame 4 plus frame-4 positions. Slot s is attributed to digit d if gain_d ≥ 0.01 and gain_d ≥ 2·max(gain_other, 0); otherwise unattributed |
| `gen` | GPU | E2's fwd2 protocol: 0..2047 (keys 41_001 / 41_501); COV on 0..255 × 16 (41_002 / 41_502) | configurations: SDl with SD-generate (≤ 4 plan passes, measured); SDl, SDd and SDr with the fixed 2 + 2 schedule on the gated plan prior; SDr with SD-generate. COV only for SDl·SD-generate, SDl·2+2 and SDd·2+2. All then use E2's 4-pass realization |
| `score`, `analyze` | CPU | | LEGAL, VREF, IDN, DET_px (`hrc_eval.score_det`); COV / ceiling (`s2common.score_chunked`); `decide` |

**Why two likelihood measures.** This point was fixed before any result.
- The bound's prior terms use E2's factorization p(z1 | c)·p(z2 | c, z1): every slot of a level is predicted with that
  whole level hidden. So within-level edges and fine→coarse edges **cannot affect the bound**. A random graph and a
  learned graph could have the same bound.
- The RM-CE exercises every edge. It is therefore the structure test.
- The gated bound is the guard against a likelihood cost of selectivity (and against posterior codes adapting so that
  the plan becomes trivially predictable).
- The code agreement between arms (share of equal z*) is reported alongside.

**What RM-CE is, and what it is not** (terminology fixed 2026-12-31, before any result; used in this section, in
`s1.json` as `plan_rmce`, and in any write-up):

RM-CE(c) = (1/8) Σ_m 24 · mean_{j ∈ H_m} −log p_G(z*_j | c, z*_{V_m}),   |H_m| ~ U{1..24}, H_m uniform given its size.

- It predicts every hidden slot from the visible ones, in one pass per mask.
- With this weighting it has the form of the any-order (ARDM) Monte-Carlo estimator of the order-averaged
  autoregressive NLL. It is still **not reported as a plan likelihood**, for three reasons:
  - it is evaluated on posterior-argmax codes, not as part of a bound on the data;
  - the gated conditionals need not be consistent with a single joint distribution;
  - 8 masks give a noisy per-context value.
- R1a's and R2's thresholds (0.5 and 1.0 nats per context) are defined **for this estimator**.
- Likelihood claims about the cost of learning dependencies rest on the gated bound (R1b), which is a bound.

**Why SDd is the reference for I.** Under SDl's own gates, a closed edge has I = 0 by construction (test
`sd_closed_edge_no_leak_cpu`). SDd is the same architecture and fine-tune with every edge available.

### 14.4 Decision rule (mechanical; `hrc_sd_eval.decide`)

Per seed, with paired differences over contexts (bootstrap, 2,000 resamples, 95% percentile CI), all from `lik`:

| rule | statistic | pass if |
|---|---|---|
| **R1a** no plan cost | RM-CE(SDl) − RM-CE(SDd) | point estimate ≤ **+0.5** nats per context |
| **R1b** no bound cost | gated bound(SDl) − gated bound(SDd) | point estimate ≤ **+0.5** nats per context |
| **R2** beats random structure | RM-CE(SDr) − RM-CE(SDl) | point estimate ≥ **+1.0** nats per context **and** CI lower bound > 0 |
| **R3** selective | SDl mean binary density, dev2 0..1023 | in **[0.02, 0.90]** |

- **GO_S2** if R1a, R1b, R2 and R3 all pass at **both** seeds.
- If SDr was not trained at a seed (R3 failed there), R2 fails at that seed.
- **If GO_S2 is false:** S2 is not run. λ is not changed and nothing is re-run without approval. The results are
  reported as they are. Which of F1, F2, F4 or F5 occurred is stated from the readouts below.

**Outcome classes** (per seed; `hrc_sd_eval.outcome`, evaluated in this order; added 2026-12-31 at the user's request,
before any result; a restatement of the rule above, not a new threshold):

| class | condition | reading | S2 |
|---|---|---|---|
| **4** likelihood cost | R1a or R1b fails | learning the structure costs more than 0.5 nats per context | no |
| **3** almost fully connected | R1 passes; density > 0.90 | the model benefits from dependencies but has not learned useful selectivity | no |
| **5** collapse | R1 passes; density < 0.02 | gates all closed (F1) | no |
| **2** sparse but like random | R1 passes; density in [0.02, 0.90]; R2 fails | sparsity alone is not enough: the model has not learned *which* dependencies matter | no |
| **1** learned graph wins | R1 passes; density in [0.02, 0.90]; R2 passes | RM-CE close to dense, better than matched random, selective | yes, if at both seeds |

- GO_S2 ⇔ class 1 at both seeds. `decide` asserts this equivalence.
- Seeds in different classes are reported separately.
- For class 1, agreement with the measured dependencies (§14.4a, mechanistic) is hoped for but not required.

### 14.4a What each result licenses (added 2026-12-31 at the user's request, before any result)

GO_S2 is unchanged. It rests on *predictive* structure only. Three different findings are kept separate, in `s1.json`
under `claims` (`hrc_sd_eval.labels`) and in any write-up:

| claim | evidence | label true if |
|---|---|---|
| **predictive structure** | R2 | the learned graph predicts the plan better (RM-CE) than a random graph of equal density |
| **mechanistic structure** | §14.5.1 | SDl's pooled AUROC against the dense model's measured I ≥ 0.60 with CI above 0.5, and SDr's CI includes 0.5 |
| **semantic structure** | §14.5.2 | SDl's CI of (cross-digit − within-digit open rate) is entirely below 0, and SDr's is not |

- A passing R2 licenses **only** the predictive claim.
- A mechanistic or semantic label needs **both** SDl's and SDr's estimates and CIs. A missing comparator gives
  None (no claim), never a pass (user correction before launch, 2026-12-31).
- The mechanistic and semantic claims are made only when their own labels are true.
- In this exploratory experiment they remain secondary readouts and do not gate S2. No training arm is added for
  them.
- If S2 runs on a graph without mechanistic support, S2's results are reported as resting on predictive structure
  alone.

### 14.5 Secondary readouts (reported; not gating; labels fixed here)

1. **Structure validity** (`struct` with SDl's G, and SDr's G as the null):
   - AUROC of I against G over all (c, i ≠ j), which is P(I on an open edge > I on a closed edge);
   - the static AUROC (context-mean I against majority-open edges);
   - the mean per-context AUROC;
   - the share of I mass on open edges.
   - *Label "structure matches measured dependence":* SDl's pooled AUROC ≥ 0.60 with its CI above 0.5, **and**
     SDr's CI includes 0.5.
2. **Semantic validity** (`sem`):
   - the open rate of within-digit pairs (both ends attributed to the same digit) against cross-digit pairs (both
     attributed, different digits);
   - cross − within with a bootstrap CI over contexts.
   - *Label "cross-digit edges suppressed":* SDl's CI of cross − within is entirely below 0 **and** SDr's is not.
   - Not computable, and reported as such, if fewer than one within-digit or cross-digit pair exists.
   - **Identity is dropped** from the attribution (proposal §7 listed motion↔identity). The identity probes (§11
     post hoc, `identity_probe.json`) found no digit identity in z1 / z2 at all, so no slot could be attributed to
     identity.
3. **Context dependence (F4):**
   - the standard deviation of density over contexts;
   - the share of edges whose binary state varies across contexts;
   - the mean over edges of the standard deviation over contexts of P(open).
   - *Label "static graph":* fewer than 1% of edges vary.
4. **Redundancy (F3, descriptive):** the share of open edges whose reverse edge is also open, and the SDd I matrix's
   top-10% mass share.
5. **Generation** (LEGAL, VREF, IDN, COV / ceiling, plan passes), paired bootstrap:
   - SDl·SD-generate vs SDl·2+2;
   - SDl·2+2 vs SDd·2+2;
   - SDl vs SDr (both schedules);
   - SDd·2+2 vs E2's existing fwd2.
   - **F5 label "architecture change is a confound":** SDd·2+2 − E2 LEGAL < −0.03.
6. **Training curves:** density, RM-CE, leave-one-out CE and video terms at every validation step.
7. **Also reported:** active slots (gated KL per slot > 0.1) and code agreement with SDd.

**Prediction** (proposal §11, written before any result):
- SDl ends at 10–40% density, with RM-CE within 0.5 nats of SDd and clearly better than SDr.
- Cross-digit motion edges are mostly closed.

### 14.6 Compute and the approval requested

**Estimate** (scaled from E2's measured 2.14 union h for 14,118 steps with 2 concurrent seeds, +12.5% for the L rows,
plus a margin for the gated plan rows' explicit-softmax attention; both seeds' evaluation jobs run concurrently):

| runner phase | jobs (concurrent) | estimate, union GPU-h (`hrc_sd.S1_EST_H`) |
|---|---|---|
| `train_s40` | SDd_s40 ‖ SDl_s40 | 0.55 |
| `train_s41` | SDd_s41 ‖ SDl_s41 | 0.55 |
| `lik_DL` | `lik` s40 ‖ s41 | 0.07 |
| `train_R` | SDr_s40 ‖ SDr_s41 (seeds passing R3) | 0.55 |
| `lik_R` | `lik` for those seeds | 0.04 |
| `struct` | `struct` s40 ‖ s41 | 0.05 |
| `gen` | `gen` s40 ‖ s41 (last: no rule depends on it) | 0.15 |
| **total** | | **1.96** |

**Allowance requested: 2.2 union GPU-h.** The ledger was at 7.85 h when this section was written, so the **hard limit
is 10.05 h**.

**Enforcement** (strengthened 2026-12-31 at the user's request, before any launch):
- A GPU job or phase starts **only if current ledger + its estimate ≤ 10.05 h** (`hrc_sd.s1_budget_check`). A
  current ledger below the limit is not sufficient.
- The condition is checked at three points:
  - by the runner, before every GPU phase, against the ledger at that moment;
  - by every GPU stage of `hrc_sd_eval.py` (`gpu_guard`, with the phase estimate passed as `--est_h`);
  - by `hrc_sd_train.py` on the GPU (`--est_h`).
- If the condition fails, the runner stops cleanly **before launching anything**.
- A running job is not interrupted by the budget check.
- The phases are ordered so the gating measurements (training, then `lik`) come first.
- The approval-marker requirements are unchanged. The runner, the trainer and the evaluation's GPU stages all refuse
  without `runs/hrc/SD_S1_APPROVED` (and the Phase B GPU approval).
- **Failure:** if any job exits non-zero (e.g. the trainer's non-finite-loss stop), or a phase ends without its
  outputs, the runner lets the other job of that phase finish, writes `runs/hrc/sd_s1/runner_status.json` and stops.
  No later phase is launched.
- Re-running the runner skips completed phases (training resumes from its checkpoint). It is re-run only with
  approval.
- CPU test: `sd_s1_runner_cpu`. It covers missing approval; a constructed ledger of 9.6 h where the next phase's
  0.55 h would exceed the limit (nothing launched); a ledger that grows between phases (stop at `train_R`); a failing
  job (no later phase); and skipping SDr where SDl fails R3.

The 16-hour cap is unchanged. After S1, at most 5.95 h would remain.

**Changes before launch** (all 2026-12-31, before any S1 result):
1. "Plan NLL" renamed **RM-CE**; its definition and limits are stated in §14.3. Thresholds unchanged.
2. §14.4a added: predictive, mechanistic and semantic claims kept separate. GO_S2 unchanged.
3. The outcome classes were added to §14.4 (a restatement of the rule).
4. The budget condition was strengthened to ledger + estimate ≤ limit, at every GPU job, and the runner was written.
5. The mechanistic and semantic labels require both arms' estimates and CIs; a missing comparator gives None
   (`labels`; test `sd_s1_metrics_cpu`).

No threshold, size, key or rule in this section may change after any S1 result. Any change before launch is listed
here with its date.

## 15. D0: masked-dense pre-check of sparse structure (preregistered 2026-12-31, before any D0 result; CPU only)

**Status:** EXPLORATORY and post hoc with respect to S1. It was proposed after S1's learned gates closed every edge
within 200 steps at both seeds (training logs; §14's formal evaluation was still running when this was written). User
approval (2026-12-31): "Proceed with: writing the preregistered addendum; discovery/evaluation context separation;
matched-density random controls; the four sparsity levels; CPU correctness tests. No training, no GPU, no changes to
existing S1 results."

- **Nothing in §14 changes:** no threshold, no result, no output file. D0 reads the S1 dense arm and its dependence
  map, and writes only its own files.
- **Code:** `hrc/hrc_sd_precheck.py`. It imports `hrc_sd_eval.py` read-only; that file is not modified while the S1
  runner uses it.
- **Tests:** `sd_d0_graphs_and_rules_cpu`, `sd_d0_pipeline_cpu`.

### 15.1 Question

Without an edge, S1's learned arm lost about 10 nats per context of plan prediction (RM-CE; validation: 15.5 dense
against 25.4). At λ = 0.02, the 552 edges together cost about 11 nats, so closing everything was optimal **if** the
value is spread evenly.

D0 asks whether the value is instead **concentrated**: does a sparse graph made of the *measured* strongest dependencies
keep much more of it than a random graph of exactly the same size? This decides what comes next:
- **If yes:** a graph built from measured dependencies (approach D), then learned gates seeded or regularized from it.
- **If no:** the domain, not the optimizer, is the limit, and the interacting-digits domain (S4) is next rather than more
  gate tuning.

### 15.2 Design (per seed 40, 41)

- **Model:** the S1 dense arm `SDd_s<seed>`, unmodified, with a fixed binary graph G in its gated plan forward. **No
  fine-tuning.**
- **Discovery** (graph construction only): the S1 `struct` map I[c, i, j] of SDd_s<seed> on dev2 contexts **0..255**.
  - **measured_ρ:** the k = round(ρ·552) off-diagonal edges with the largest context-mean I (ties go to the lower flat
    index). The graph is static.
  - **random_ρ_r**, r = 0, 1, 2: `hrc_sd.random_graph(ρ, 64_000 + 1000·seed_index + 100·level + r)`. It has exactly the
    same k.
  - **ρ ∈ {0.05, 0.10, 0.20, 0.40}**, i.e. k = 28, 55, 110, 221.
  - The references are **dense** (every edge) and **empty** (no edge).
- **Evaluation:** dev2 contexts **256..1279** (1,024 contexts).
  - These are disjoint from discovery. The code refuses any overlap and any other evaluation set.
  - The measure is RM-CE of SDd's posterior-argmax codes, computed exactly as in §14.3: 8 masks per context, the same
    context-keyed masks, one value per context, for every graph.
  - The random graphs are drawn without reference to any data.
- **Caveat, reported with the results:** SDd was trained with every edge available, so masking edges is
  off-distribution for it. This affects measured and random graphs equally. Retention is therefore a **lower bound**
  on what a model fine-tuned with that graph could keep.

### 15.3 Readouts and reading rule (mechanical; `hrc_sd_precheck.decide`)

**Per seed and ρ:**
- **retention** = (RM-CE_empty − RM-CE_G) / (RM-CE_empty − RM-CE_dense), for the measured graph and for the mean of
  the three random graphs;
- **Δ** = mean_r RM-CE_random_r − RM-CE_measured, paired over contexts, with a bootstrap 95% CI (2,000 resamples);
- **beats_random** if Δ ≥ **1.0** nat per context (the S1 R2 margin) **and** its CI lower bound > 0.

**Reading:**

| reading | condition | next step (each needs its own approval) |
|---|---|---|
| **measured structure beats random** | beats_random at ≥ 2 of the 4 densities, at both seeds | approach D: fine-tune with fixed measured vs matched random graphs (new preregistration) |
| **no usable sparse structure** | beats_random at none of the 4 densities, at either seed | no more gate tuning in this domain; S4 |
| **mixed** | otherwise | reported as is; no automatic next step |

**Descriptive:** "value concentrated" if measured_0.10 keeps ≥ 50% of the dense-over-empty span (reported per seed);
the random graphs' spread; each seed's dense-over-empty span.

**Cost:** CPU only. Per seed, 1,024 contexts × 18 graphs × 8 masks of plan passes. The two seeds run in parallel.
Runs start once S1's `struct` output exists. No GPU, no training.

No threshold, size, seed or rule in this section may change after any D0 result.

### 14.7 S1 outcome (written 2026-12-31 after every S1 result; rules applied as preregistered; nothing above changed)

**Source:** `results/hrc/sd_s1/s1.json`. The runner completed every phase (`runs/hrc/sd_s1/runner_status.json`).
- **Ledger:** 7.85 → **9.37** union GPU-h, within the 10.05 h limit.
- SDr was not trained at either seed, because SDl failed R3 (§14.2).
- The approval marker was retired afterwards (`SD_S1_APPROVED.completed`).

**What happened:**
- SDl's learned gates closed **every** edge at both seeds **within the first 200 steps**. Sampled density went from
  0.99 to 0.62 / 0.47 at step 100, and 0.004 / 0.003 at step 200. It stayed at 0 for the rest of the 3,000 steps.

**Rules** (dev2 0..1023; paired bootstrap):

| | s40 | s41 |
|---|---|---|
| RM-CE, SDl − SDd | **+9.40** [9.02, 9.77] | **+11.54** [11.14, 11.96] |
| gated bound, SDl − SDd | +0.55 [−0.13, 1.21] | +0.02 [−0.74, 0.75] |
| SDl density | 0.000 | 0.000 |
| R1a / R1b / R2 / R3 | fail / fail / fail / fail | fail / pass / fail / fail |
| outcome class (§14.4) | **4** (likelihood cost; the cause is gate collapse, F1) | **4** |

**GO_S2 = false. S2 is not run.** λ was not changed and nothing was re-run.

**Claims (§14.4a):**
- predictive: false;
- mechanistic: **None** (AUROC is undefined with no open edge);
- semantic: **None**. No slot of either arm could be attributed to a digit: every per-slot gain was < 0.01 R²
  (0 of 24 slots at both seeds).
- static-graph label: true (trivially).

**Secondary readouts:**
- **The bound did not see the collapse.** Removing every edge changed the gated bound by +0.55 / +0.02 nats, against
  +9.4 / +11.5 in RM-CE. This confirms §14.3: E2's factorized bound cannot see within-level or fine→coarse edges.
- **Dense model's dependence map** (SDd, dev2 0..255): the top 10% of edges carry **37% / 31%** of the context-mean I
  mass (uniform: 10%), so the value is moderately concentrated. D0 (§15) tests whether that concentration is usable.
- **Generation** (fwd2 protocol, 2,048 contexts; LEGAL / VREF):

| configuration | s40 | s41 | plan passes |
|---|---|---|---|
| SDl, SD-generate (empty graph) | 0.455 / 0.706 | 0.465 / 0.700 | 1 |
| SDl, 2+2 | 0.474 / 0.707 | 0.456 / 0.707 | 4 |
| SDd, 2+2 | 0.470 / 0.697 | 0.464 / 0.681 | 4 |
| E2, fwd2 (reference) | 0.482 / 0.708 | 0.467 / 0.696 | 4 |

  - Every LEGAL contrast among SDl·SD, SDl·2+2, SDd·2+2 and E2 has a CI including 0. So does every VREF contrast,
    except SDl·2+2 − SDd·2+2 at s41: +0.026 [0.006, 0.045].
  - **F5 is not flagged:** SDd·2+2 − E2 LEGAL is −0.012 / −0.002.
  - **Reading:** the ~10 nats of plan-level dependence do **not** translate into LEGAL or VREF. An empty graph
    generates videos as legal as the dense one, with a single plan pass.
  - **COV / ceiling** is lower without edges: SDl 0.63–0.65 against SDd 0.71 / 0.70. This is descriptive; no CI was
    preregistered for it. Dependencies may matter more for *diversity / coverage* than for legality. This is a
    hypothesis, not a finding.
- **Label:** EXPLORATORY. Prediction (§14.5) versus outcome: the predicted 10–40% density did not occur.

### 15.4 D0 outcome (written 2026-12-31 after every D0 result; rules applied as preregistered; nothing above changed)

**Reading: "measured structure beats random".** beats_random holds at **4 of 4** densities at **both** seeds. "Value
concentrated" holds at both seeds. Output: `results/hrc/sd_s1/precheck_D0.json`. Logs: `results/hrc/logs/d0_s40.log`,
`d0_s41.log`. Evaluation: 1,024 contexts (dev2 256..1279) per seed, disjoint from discovery (0..255).

RM-CE references (nats per context):
- s40: dense 15.74, empty 27.17, span 11.42 nats per context.
- s41: dense 19.36, empty 31.83, span 12.46 nats per context.

| seed | ρ | edges | RM-CE measured | RM-CE random (mean of 3) | retention measured | retention random | Δ = random − measured [95% CI] | beats random |
|---|---|---|---|---|---|---|---|---|
| s40 | 0.05 | 28 | 23.65 | 24.85 | 0.31 | 0.20 | +1.20 [1.06, 1.35] | yes |
| s40 | 0.10 | 55 | 21.44 | 23.34 | 0.50 | 0.34 | +1.90 [1.73, 2.07] | yes |
| s40 | 0.20 | 110 | 18.17 | 21.07 | 0.79 | 0.53 | +2.90 [2.72, 3.07] | yes |
| s40 | 0.40 | 221 | 16.09 | 18.50 | 0.97 | 0.76 | +2.41 [2.32, 2.51] | yes |
| s41 | 0.05 | 28 | 26.35 | 29.64 | 0.44 | 0.18 | +3.29 [3.14, 3.44] | yes |
| s41 | 0.10 | 55 | 23.83 | 27.73 | 0.64 | 0.33 | +3.90 [3.73, 4.09] | yes |
| s41 | 0.20 | 110 | 20.20 | 25.38 | 0.93 | 0.52 | +5.18 [5.00, 5.37] | yes |
| s41 | 0.40 | 221 | 18.32 | 22.33 | 1.08 | 0.76 | +4.01 [3.88, 4.14] | yes |

**Observations (descriptive; not part of the rule):**
1. **The measured graphs beat the random graphs at every density.**
   - At 10% of the edges, the measured graph keeps 50% (s40) and 64% (s41) of the dense-over-empty span; random
     graphs of the same size keep 34% and 33%.
   - The gap does not shrink at higher densities. It is largest at ρ = 0.20: +2.9 and +5.2 nats.
   - The three random graphs at each density agree closely (spread ≤ 1 nat).
2. **At s41, the 40% measured graph predicts slightly better than the dense graph** (RM-CE 18.32 against 19.36,
   retention 1.08). Some edges *hurt* masked plan prediction in the dense model. The cause is not determined
   (off-distribution masking, or edges that carry noise); it is noted as a question for approach D.
3. **Caveat (§15.2):** SDd was trained with every edge, so masking is off-distribution for both graph types.
   Retention is a lower bound for a model fine-tuned with the graph.
4. **Scope.** D0 shows that the dense model's plan-prediction value is concentrated in a measurable sparse set of
   edges. It shows nothing about generation quality. S1's empty-graph arm generated videos as legal as the dense arm
   (§14.7), so whether the structure matters for generation remains open.
5. **Why S1 collapsed.** The collapse is consistent with a per-edge price on redundant value. D0 shows the value is
   concentrated, not absent; S1's gates did not find it under λ = 0.02.

**Next step per §15.3:** approach D. It needs a new preregistration and a separate approval. Design points raised
before this result (conversation, 2026-12-31), to be fixed in that preregistration:
- RM-CE as the plan-row training objective;
- measured graph frozen first, then adaptive gates under a density constraint (not a per-edge price);
- concept encoder and codebook frozen during the fine-tune, so the graph must fit fixed concepts;
- a matched random graph given the identical training budget.

## 16. Approach D for SD-HRC: preregistration (2026-12-31; written after D0, before any D training or result; approved 2027-01-01; D1 complete)

**Status (updated 2027-01-01):** approved 2027-01-01 (option A; cap raised to 2.20 union GPU-h after run 1). **D1
complete: reading R2** (§16.5). D3 not run. The original heading said "proposed preregistration … NOT approved", and the
original status line read "**Status:** PROPOSED." Full texts:
- `hrc/APPROACH_D_PREREGISTRATION.md`: binding on approval;
- `hrc/APPROACH_D_DESIGN.md`;
- `hrc/APPROACH_D_IMPLEMENTATION_PLAN.md`.

No marker is created and nothing is launched. On approval, every number in the preregistration is frozen. Nothing in
§14 or §15 changes.

### 16.1 Question

D0 showed that measured sparse graphs keep much more of the dense plan prior's predictive value than random graphs,
untrained. Approach D asks three separate questions, with separate rules:
- **(A) structural:** does the measured advantage survive identical fine-tuning against a *block-matched* random
  control?
- **(B) adaptive:** do density-constrained learned gates, started from the measured graph, improve on it?
- **(C) generative:** are sampled videos preserved (C1) or improved (C2) by the selective graph?

### 16.2 Design summary

- **Arms:** MEAS, RANDB, DENSE, EMPTY (D1/D2), and ADAPT (D3, only if A passes). Seeds 40 and 41.
- **Initialization:** SDd_s<seed>, with the concept encoder and codebook (`post.*`) frozen.
- **Training:** 1,000 steps, identical data, masks, schedule and budget. Plan rows are trained on RM-CE itself (hard
  z* targets, |H| ~ U{1..24}). Video rows are unchanged.
- **Primary density:** ρ = 0.20 (110 edges). ρ = 0.10 and 0.40 are exploratory only (CPU masking of DENSE).
- **Primary control:** RANDB, random within level blocks with the measured graph's exact block counts.
  - Reason: the measured graphs are mostly within-level (s40: 84 of 110 edges; s41: 108 of 110), and D0's uniform
    control cannot separate pair structure from block structure.
  - RANDU (uniform) is secondary, under budget option B only.
- **Contexts:**
  - discovery and validation 0..255;
  - D0b pilot 256..511;
  - secondary evaluation 256..1279;
  - **primary evaluation 1280..2047** (768; never used for graph selection, D0 or D0b).
- **Generation:**
  - f22 schedule for every arm (matched passes and FLOPs);
  - 3 independent (plan, realization) keys per context;
  - realization consistency;
  - COV on 128 × 16;
  - **cross-decoding** by the untouched SDd decoder, to separate plan effects from trunk drift (the plan prior and
    the decoder share the trunk).

### 16.3 Decision rules (summary; the preregistration's §6 is binding)

- **A-PASS:** RM-CE(RANDB) − RM-CE(MEAS) ≥ 1.0 nat per context with CI lower bound > 0, at both seeds.
- **A-SUFFICIENT** (label): trained retention ≥ 0.75.
- **B-PASS:**
  - the constraint holds (expected density in [0.10, 0.30] throughout; final binary density in [0.15, 0.25]);
  - RM-CE(MEAS) − RM-CE(ADAPT) ≥ 0.5 with CI lower bound > 0;
  - LEGAL and VREF non-inferior to MEAS (CI lower bound ≥ −0.03);
  - at both seeds.
  B-NEUTRAL, B-WORSE and B-FAIL are as defined there.
- **C1-PASS:** LEGAL and VREF of MEAS − DENSE have CI lower bound ≥ −0.03, at both seeds.
- **C2-PASS:**
  - for LEGAL or VREF, MEAS − RANDB ≥ 0.02 and MEAS − EMPTY ≥ 0.02, each with CI lower bound > 0, under
    self-decoding;
  - both contrasts have CI lower bound > 0 under cross-decoding;
  - at both seeds.
  Self-decoding only gives C2-DECODER-ONLY, which is not a pass.
- **Readings:**
  - R1 (A + C1 + C2);
  - **R2, predictive structure without generative benefit** (A + C1, not C2): S4 is then required for any generative
    claim;
  - R3, sparsity costs quality (A, not C1);
  - R4, structure not required (not A).
- **Stop rules:**
  - budget cap;
  - approval marker;
  - integrity aborts (encoder hash, graph hash, context < 256, non-finite loss);
  - per-arm decoder-damage stop (discovery-context video reconstruction more than 10 nats worse than at step 0, at
    step 250 or 500). **Superseded by amendment 1** (PREREGISTRATION §0, user-approved after run 1): decided once, at the
    final step;
  - ADAPT constraint stop;
  - D3 only after A-PASS;
  - no performance-based early stopping.

### 16.4 Compute

- Option A cap: **1.90 union GPU-h** (1.57 h if D3 is not run). Option B (+RANDU): 2.28 h.
- The ledger is 9.37 h, so option A leaves at least 4.73 h below the 16-h cap.
- This is higher than the earlier unverified 1.3–1.5 h estimate, because:
  - DENSE and EMPTY are trained at the same budget;
  - 3 keys per context are needed for power (CI about ±0.022 on LEGAL and VREF differences);
  - cross-decoding is added.
- **Update (2027-01-01):** the cap was raised to 2.20 h after run 1 (D_LIMIT_H 11.5672 h). Approach D used 1.1886 h in
  total (ledger 9.3672 → 10.5558 h).

### 16.5 Outcome (written 2027-01-01, after all D1 results; nothing above changed except the status annotations)

- **Source:** `results/hrc/sd_d/d1.json`, reproduced exactly by `hrc/audit_sd_d.py` (`results/hrc/sd_d/audit/audit_d1.json`).
- **Full account:** `hrc/APPROACH_D_POSTMORTEM.md` and PREREGISTRATION §10.

| rule | s40 | s41 | decision |
|---|---|---|---|
| A: RM-CE(RANDB) − RM-CE(MEAS) | +1.71 [1.51, 1.90] | +2.10 [1.86, 2.36] | PASS |
| A-SUFFICIENT: retention(MEAS) | 0.72 | 0.81 | not met (< 0.75 at s40) |
| B (ADAPT) | — | — | not run (D3 not authorized) |
| C1: LEGAL / VREF (MEAS − DENSE) lower bounds ≥ −0.03 | −0.001 / +0.004 | −0.025 / +0.007 | PASS |
| C2: MEAS better than RANDB and EMPTY by ≥ 0.02 | no | no | FAIL |

- **Reading: R2, predictive structure without generative benefit.** The measured sparse structure is real and survives
  identical training against a block-matched control. Sparse plan priors lose no video quality. In this domain the
  graph does not change generated videos.
- **C labels:**
  - C1 and C2 carry the DESIGN §7 label "confounded by code mismatch": sample-versus-argmax agreement 0.71 / 0.60,
    below 0.9;
  - post hoc, every C2 self-decoding upper bound is below 0.02.
- **Not established:**
  - any generative improvement;
  - H-B (D3 not run);
  - "hierarchical" structure.
- **Main limitation:** the random-graph control is a single preregistered draw per seed, and uncertainty is estimated
  over contexts, not over random-graph draws.
- **Next direction:** proposed in `hrc/CONTEXT_DEPENDENT_DEPENDENCIES_DESIGN.md`. Not approved.

- **D3 closed as NOT RUN** (2027-01-01, user decision): the adaptive-gate controller was neither repaired nor launched
  (PREREGISTRATION §10.5). The next stages are CD0 and CD1 of `hrc/CONTEXT_DEPENDENT_EXPERIMENT_MATRIX.md`
  (approved, CPU except CD0's plan passes, see its §5).
- **CD0 / CD1 outcome (2027-01-01):** CD0 STOP (no exploitable context-dependent structure in D1 DENSE); CD1 NO-GO
  (the top-k straight-through gate recovers no graph in the toy). See `hrc/CD0_CD1_DECISION_REPORT.md`. No GPU work is
  pending or approved.

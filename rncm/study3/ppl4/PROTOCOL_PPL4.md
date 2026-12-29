# PPL-4 protocol: code selection × prior target on the blocked-path VQ plan (preregistered)

**Status:** preregistered. This file, `p4_analyze.py` and the test record were committed and pushed before any
PPL-4 training. The commit is recorded in `results/s3/ppl4/PREREGISTERED`. No PPL-4 outcome existed when it was
written; the dry run of the analysis reports every new-cell item as "not run".

**Approval:** user message 2026-12-28 (late): "I approve option A, the quality-focused 2×2 experiment, as PPL-4".
- Budget: a new hard cap of **8 union GPU-hours**, with a target of about 6. Profiling, tests, training and
  evaluation all count against it. The ledger is new: `results/s3/ppl4/gpu_ledger.json`.
- Unchanged:
  - The closed ledgers are never written: Study 3 11.526 h, F2 0.597 h, PPL-2 12.773 h, PPL-3 7.960 h.
    `test_p4` T0 checks their bytes before and after.
  - confirm3, confirm2 and the Study 1 pool stay sealed.
  - No earlier preregistered verdict changes.
  - No thresholds are changed after outcomes, and there is no unplanned hyperparameter search.
  - Other users' processes are never touched.

## 1. Question

PPL-3 found the following, at both seeds:
- Blocking the prior-fitting gradient into the posterior encoder raised the VQ plan's sampled-plan (PRIOR) precision
  by 0.09 to 0.10. That result is LAT40SG vs LAT40.
- Blocking did nothing for the categorical posterior (C0 vs C0ST).
- A gap remained between the blocked VQ arm and the categorical arm: **R = C0 − LAT40SG = 0.132 (s40) and
  0.100 (s41)** in PRIOR precision.

With the gradient path blocked in both, the two posteriors still differ in four ways:
1. how the code is **selected**: the nearest code vs a categorical draw;
2. what the prior is trained **against**: a hard code id vs the detached posterior distribution sg(q);
3. the straight-through estimator: identity vs categorical;
4. the codebook update timing and feed.

PPL-4 tests (1) and (2) as a 2 × 2 factorial on the blocked-path VQ arm and holds (3) and (4) at the VQ settings.
The objective is generated video quality, so the outcome that counts is **sampled-plan generation**.
- If neither factor explains R, R is reported as unresolved.
- It is not attributed to (3) or (4), which this experiment does not vary.

## 2. Design

### 2.1 Cells (seeds 40 and 41; one training run per cell and seed)

| cell | code selection | prior target | run |
|---|---|---|---|
| AH | argmin (nearest code) | hard id | **PPL-3 LAT40SG_s40 / s41, reused** (§2.3) |
| AS | argmin | soft sg(q) | new: `SGAS_s40`, `SGAS_s41` |
| SH | sample k ~ q | hard id (the selected code) | new: `SGSH_s40`, `SGSH_s41` |
| SS | sample k ~ q | soft sg(q) | new: `SGSS_s40`, `SGSS_s41` |

**Definitions** (`selvq.py`):
- q = (1 − 0.01) · softmax(κ · cos(f, cb)) + 0.01 / V over the 1,024 codes. The 0.01 uniform mixture is catgen's.
- cos is computed from the same pre-update distances that give the argmin, so argmax q = the argmin code exactly.
- The **sample** cells draw k ~ q per plan slot with keyed Gumbel noise:
  - seed 61,000 + model seed, tag 851;
  - row id = n_fwd · B + row, where n_fwd is a checkpointed counter of quantized training forwards;
  - this never draws from the global torch RNG.
- The **soft** target is −Σ_k sg(q(k)) log p(k | c, visible plan). It replaces the hard CE on the hidden plan slots of
  prior rows only, the same slots on which the hard CE is computed.

### 2.2 Held fixed in every cell (identical to LAT40SG line for line)

- **Model and initialization:** identical. `SelVQ` is installed on the constructed `AOGenS("lat")` by changing the
  class of `post.vq` in place. That adds no parameter, consumes no RNG draw and adds one integer buffer.
- **Encoder and warm-up:** the same encoder, the 1,500-step continuous warm-up, and codebook initialization from
  features at the end of the warm-up.
- **Codebook:** cosine EMA (decay 0.99) with dead-code restart.
  - It is updated inside the forward pass with the **argmin** assignment in every cell, so the codebook rule and its
    timing are the VQ's.
  - The selected code's vector is read after that update, as LatVQ reads cb[idx].
- **Commitment:** 0.25 · ||f − sg cb[argmin]||².
- **Straight-through estimator:** the identity STE z + sg(cb[k] − z) in every cell. The only change is which k.
- **Gradient path:** the prior path is blocked. The visible plan inputs of prior rows are from_c(sg(·)).
- **Training batch:** 40% prior rows, with the same realization masks and hidden-slot schedule.
- **Recipe:**
  - 240k videos, batch 32, i.e. 7,500 steps;
  - AdamW 4e-4, betas (0.9, 0.95), weight decay 0.01;
  - 2% warm-up then cosine schedule; gradient clip 1;
  - fp16 autocast with GradScaler;
  - data stream Source(1000 · seed), torch seed = seed.
- **Evaluation:** the same evaluation code, contexts, keys and sizes as PPL-3.
- **κ = 18.6, fixed, with no gradient.** The identity STE gives κ no gradient, so κ cannot be learned without changing
  the estimator, which is held fixed.
  - The value is chosen **by rule, before any PPL-4 outcome**: the mean of C0's learned κ at the end of training
    (19.30 at s40, 17.87 at s41; PPL-2 logs).
  - κ enters only the sample and soft cells. It is part of the definition of their factor levels.
  - One value is tested; there is no search.
  - At initialization the posterior is diffuse: q(argmin) ≈ 0.04 (`test_p4` T2d). That is C0's regime, where max q
    was 0.03–0.07 at the end of training.

### 2.3 LAT40SG as the AH cell: audit and documented differences

**Verification** (`results/s3/ppl4/tests_p4.json`):
- **T1:** SelVQ (argmin, hard) with `step_loss_p4` gives a total loss, every loss term and the statistics bitwise
  equal to `latent_gen.step_loss(prior_share 0.40, prior_grad False)`. That is the function that trained LAT40SG.
  The post-step codebook buffers and the global RNG state are also bitwise equal.
  - Gradients agree within the GPU replay floor. torch's deterministic mode does not make every kernel bitwise
    reproducible here, so the criterion is the cross difference ≤ 3 × the largest of three replay differences.
- **T8, the production pipeline from an identical step-3,750 state:**
  - The p4train AH cell, run with 2 CPU threads, matches LAT40SG's own training path (`train_p2 --arm lat40
    --prior_path blocked` with default threads, which is 8):
    - the data is bitwise identical at every step;
    - the RNG is identical at every step;
    - losses and parameters stay within 3 × the BASE / BASE2 replay difference.
  - This also verifies that the 2-thread limit does not change the data.
- **T6:** LAT40SG's gen.pt, loaded through the PPL-4 loader, gives bitwise the same posterior plans and logits.
- **T7:** every reused module is identical to the PPL-3 final commit 07c5b05.
- **The evaluation items AH uses are PPL-3's LAT40SG items:**
  - same code, same keys;
  - every item the analysis needs is present at both seeds: std, ORACLE / SHUF, cond, ctxdep, ctxuse, pgain,
    plans, latency;
  - s40 lacks only the κ_T (p3) part, which PPL-4 does not use.
- **The only new AH evaluation is `postq`**, written to PPL-4's directory.

**Unavoidable or documented differences:**
- **D1. Run-to-run variance.** AH was trained before the new cells, so GPU non-determinism (replay floor in T8: loss
  ≤ 0.07, parameters 1.8% relative over 50 steps) and different machine load apply. Every cell is a separate
  training run, as in every earlier tier. The two-seed replication requirement is the guard. Bootstrap CIs are over
  evaluation contexts and do not include training-run variance (§4.4).
- **D2. AH's history included checkpoint resumes.** LAT40SG_s40 crashed on a ledger PermissionError and resumed from
  its checkpoint. Resume equivalence was tested in PPL-3 (R1–R5) and again here (T8d). New cells may also pause and
  resume under the controller (§5).
- **D3. CPU threads.** AH used the default 8 threads; new cells use 2. The data stream is bitwise identical (T8a) and
  the GPU arithmetic does not depend on CPU threads.
- **D4. Extra logged statistics.** The sample and soft cells log q entropy, max q and P(selected = argmin), computed
  from detached tensors. AH computes no q in training (T1: AH bitwise identical).
- **D5. Codebook-state divergence.** After the first step the cells' encoder weights differ, so EMA counts,
  dead-code restarts (which draw from the global RNG) and therefore later mask draws can diverge between cells.
  This is inherent to any two arms with different gradients. One step from identical states consumes the RNG
  identically (T2a, T8b).
- **D6. Posterior plan at evaluation.** ORACLE and VALID plans are the posterior's own plans:
  - argmin cells use the argmin, as for LAT40SG;
  - sample cells use a keyed draw at κ with catgen's evaluation keys (POST_SEED 52,001, tag 850, row-stable ids),
    as C0 does.
  This difference is part of the factor. ORACLE in a sample cell therefore includes the posterior's sampling
  noise, as C0's ORACLE does.
- **D7. Context-only rate.** In `ctxuse.json`, eval_p2's context-only rate sets H(q) = 0 for non-categorical arms.
  For PPL-4 cells, H(q) at κ is added as separate `*_p4` keys: H = 0 for argmin cells and H(q) for sample cells.
  eval_p2's own keys are kept as written.
- **D8. Validation logging in sample cells.** The training-time `posterior_gain` uses a training-key draw. This
  number is diagnostic only and is not used by any level.
- **D9. Pre-existing: validation forward in training mode.** This was found while writing T8 and applies to every
  lat40 arm, including G-LAT-40 and LAT40SG.
  - `train_p2.val_stats` calls `train_gen3.val_ce`, which ends with `gen.train()`.
  - The posterior forward that follows therefore runs in **training mode** every 500 steps and at the end, 15 times
    per run.
  - That forward updates the EMA codebook with the features of 256 validation videos (dev2 frames 0–511, which
    overlap the evaluation contexts). It runs inside `rngstate.isolated()`, so the training RNG is unaffected.
  - The generator and prior never train on these videos. Only the codebook's running averages see them, at decay
    0.99.
  - It is kept unchanged in every PPL-4 cell, so all four cells, AH included, match. It is reported with the results
    as a pre-existing issue of the earlier arms.

**Test record (correctness tests only; no PPL-4 outcome involved).** Three test expectations were corrected while
writing the tests. Every correction was verified against the code path before the final run, and all tests ran
again on the final code:
1. **T1 gradient check.** It first compared against one replay of the GPU-atomics floor. That floor varied 2× between
   runs (6.7e-4 vs 3.5e-4), so the check failed once on noise. It now uses deterministic algorithms and three replays,
   and requires cross ≤ 3 × the maximum replay difference.
2. **T8 n_fwd.** The expected 50 became 51 after D9 was found: the training-mode validation forward at the stop step
   counts once.
3. **T8 resume lines.** The test counted one "resumed at" line for SSb. Every T8 run first resumes from the synthetic
   step-3,750 checkpoint, so the correct sequence is 3,750, then 3,775.

**Differences between SS and C0** (untested here, so not attributed):
- C0's κ is learned; SS's is fixed.
- C0 uses the categorical STE, y + q − sg q; SS uses the identity STE.
- C0 takes a codebook snapshot before the step, updates the EMA after the loss and feeds it the sampled codes. SS
  updates in the forward and feeds the EMA the argmin.
- C0's posterior encoder is CatCodebook's.

## 3. Measures

All measures use PPL-2 / PPL-3 code on dev2 (val 2,048 contexts, COV 256 contexts × 16), with keys identical across
arms, so every comparison is **paired**. The bootstrap is 10,000 resamples over contexts, with PPL-3's indices:
- val: boot_idx(2048, 1000 + seed);
- COV: boot_idx(256, 2000 + seed);
- ctxdep: boot_idx(256, 2100 + seed);
- VALID / plans: boot_idx(256, 21 + seed);
- postq: boot_idx(1024, 3000 + seed).

**Primary measures**, from sampled-plan generation (the `std` item, with the plan drawn from the prior, as every
earlier tier):
- **precision**: 1 − ill-formed rate on val;
- **COV / ceiling**: coverage of the simulator's futures relative to the context ceiling;
- **IDN failure**: identity failure on val.

**Secondary measures** (reported with estimates and CIs; not in the primary family):
- spread ratio (diversity of the 16 COV samples relative to the simulator);
- ORACLE precision (the posterior plan of the true future) and the within-model gap ORACLE − PRIOR;
- VALID precision, i.e. decoded alternative valid plans (cond);
- direct context dependence: ctxdep KL(p(·|c) ‖ p(·|c′)) at m = 0, 1, 8 visible plan slots;
- prior vs posterior mismatch (`postq`, 1,024 contexts, every plan slot hidden):
  - CE of the posterior's own plan under the prior;
  - KL(q ‖ p);
  - CE of the argmin plan;
  - H(q), max q, P(selected = argmin);
  - plus ctxuse's context-only rate (D7);
- plan utilization and collapse:
  - pooled entropy and live codes of PRIOR and VALID plans;
  - EMA live codes;
  - distinct posterior codes;
  - within-context diversity;
  - posterior gain (pgain);
  - PPL-2 §4.1 collapse flags;
  - F2 plan statistics;
- training curves: log rows every 100 steps and eval rows every 500 steps;
- inference cost: latency and generator calls. The architecture and sampler are identical to LAT40SG's: 8 generator
  calls and 146.8 GFLOPs per sample (PPL-3 E1).

**Absolute table:** CAB, C0, AH (= LAT40SG), AS, SH, SS, G-FLAT and G-HIER, at both seeds, with precision, COV,
IDN, spread and ORACLE.

## 4. Analysis and decision rules (fixed here; `p4_analyze.py`)

### 4.1 Factorial contrasts (per seed, on bootstrap replicates of the cell means)

- **Selection main effect:** S = ((SH + SS) − (AH + AS)) / 2.
- **Target main effect:** T = ((AS + SS) − (AH + SH)) / 2.
- **Interaction:** I = (SS − SH) − (AS − AH).
- **Simple effects vs AH:** AS − AH, SH − AH, SS − AH.

**Families and status:**
- **Primary family** (Holm within seed): {precision, COV, IDN failure} × {S, T, I} = 9 tests.
- **Simple family** (Holm within seed): {precision, COV, IDN failure} × {AS, SH, SS} − AH = 9 tests.
- **Status**, with margins 0.05 for precision, COV and IDN (PPL-3's):
  - **S+ / S−:** Holm-rejected at both seeds with the estimate ≥ +margin or ≤ −margin at both seeds;
  - **L:** the 95% CI lies inside ±margin at both seeds;
  - **U:** otherwise.
- **Secondary measures:** estimates and 95% CIs only, with margins listed in the script (0.05 for the precisions and
  spread; 0.20 nats for the KL and CE measures).

### 4.2 Success levels

**Level A, mechanistic.** A factor explains part of the gap if its **main effect on PRIOR precision is S+**.
- If no main effect is S+, Level A is still met when the **interaction is S+ and at least one simple effect is S+**.
  This is reported as "the combination".
- Reported with it: each effect's share of R = C0 − AH (paired bootstrap ratio) and any S− (harmful) main effects.
- If Level A is not met, the gap R is **left unresolved**. It is not attributed to the STE or the codebook timing.

**Level B, representation**, per new cell X ∈ {AS, SH, SS}. All of the following must hold, at both seeds:
- PRIOR precision simple effect X − AH is **S+**;
- ORACLE precision is **non-inferior** to AH: the 95% CI lower bound of ORACLE_X − ORACLE_AH > −0.03. There is no
  credit for closing the gap by degrading ORACLE;
- the within-model gap (ORACLE − PRIOR) is **reduced**: Δ ≤ −0.05 with the 95% CI upper bound < 0;
- no coverage or identity degradation: the COV simple effect is not S− and the IDN-failure simple effect is not S+.

**Level C, architectural**, per cell (all four; Bonferroni over 4 cells, hence 97.5% two-sided CIs, i.e. one-sided
0.0125). Against **both** G-FLAT and G-HIER at **both** seeds:
- precision: CI lower bound > −0.02;
- COV / ceiling: lower bound > −0.03;
- IDN failure: CI upper bound < +0.03;
- spread ratio: lower bound > −0.05.

How Level C is reported:
- **"Exceeds"** means the precision lower bound > 0 against both.
- The PPL-2 0.05 standard (95% CIs; precision and COV lower bound > −0.05, IDN upper bound < +0.05) is reported as a
  secondary.
- **Matching C0 together with ORACLE ≥ 0.60 is insufficient on its own.** It is reported as
  `c0_level_with_oracle_0_60` and never counted as Level C.

### 4.3 Claims

- No superiority over G-FLAT or G-HIER is claimed unless Level C "exceeds" holds.
- Results are labelled established (statuses S± / L at both seeds), exploratory (U, or secondary measures) or
  hypothesis (not tested here).

### 4.4 Limitations fixed in advance

- One training run per cell and seed. CIs are over evaluation contexts; replication across seeds is the only guard
  against training variance.
- κ is a single fixed value.
- Factors (3) and (4) of §1 are not varied.

## 5. Shared-machine resources (measured before launch)

**State before PPL-4 GPU work** (`results/s3/ppl4/resmon_pre.jsonl`):
- 16 logical CPUs, machine CPU 13% (other users);
- RAM 86.8 of 127.7 GB available;
- GPU: 945 MiB used of 24,576, 0–1% utilization;
- disk: 164.7 GB free.
Per-process GPU memory is not reported on this Windows driver (WDDM).

**Thread limits:** every PPL-4 process uses **2 CPU threads** (torch intra- and inter-op, OMP / MKL / OpenBLAS;
`p4common.THREADS`).

**Profile** (`p4_profile.py` → `results/s3/ppl4/profile.json`):
- SS-cell workers with N = 1, 3 and 4 concurrent;
- measured per N: s/step, data-time fraction (time inside the CPU simulator / wall time), machine CPU, GPU
  utilization and memory peak, RAM.

**Profile result** (2026-12-28 23:3x; other users 0.8 GiB on the device, so these are operational values, not outcomes):

| N | s/step per worker | aggregate steps/s | data-time fraction | machine CPU | GPU util | device memory peak |
|---|---|---|---|---|---|---|
| 1 | 0.311 | 3.21 | 0.064 | 0.21 | 56% | 4.9 GiB |
| 3 | 0.648 | 4.63 | 0.027 | 0.31 | 85% | 13.3 GiB |
| 4 | 0.864 | 4.63 | 0.021 | 0.37 | 86% | 17.5 GiB |

- The work is **GPU-bound**. The data-time fraction falls as concurrency rises, and the CPU stays at or below 0.37,
  so CPU contention does not starve the GPU at these settings.
- The rule gives **MAX_GPU = 4**: aggregate 4.632 vs 4.631 steps/s, so not a tie at the rule's 3-decimal
  rounding. It is applied as written.
- base(n) for the pause rule = 0.311 + (n − 1) · 0.184 s/step.

**Concurrency rule** (fixed in `p4_profile.py` before it ran): MAX_GPU is the N with the highest aggregate throughput
among those that meet all of:
- at least 4 GiB of the device left free at peak;
- machine CPU mean ≤ 0.75;
- data-time fraction ≤ 2 × its N = 1 value, i.e. no CPU starvation of the GPU.
MAX_GPU counts our evaluations as well. MAX_CPU is 2 (scoring).

**Pause / resume** (`pausectl4.py`): PPL-3's approved controller, extended. The windows, the 2.5× rule and the
cooldowns are unchanged.
- **Pause:** throughput only. Two consecutive 10-min windows with the median s/step / base(n) > 2.5, where base(n)
  comes from the profile.
- **Attribution:** each window records:
  - machine CPU mean;
  - our trainings' data-time fraction (`dtime.jsonl`, written by p4train, timing only; T8a shows the data is
    unchanged).
  A degraded window with CPU ≥ 0.85 and a data-time fraction ≥ 2 × the profile value is labelled "cpu".
- **Resume:** after the cooldown, with other users' GPU mean ≤ 30% **and machine CPU mean ≤ 0.75** over 10 min
  (T9). CPU utilization alone never triggers a pause.

## 6. Execution and budget

**Order (p4_jobs.py):**
1. the six trainings (wall 3.4 h each, resumable);
2. each new cell's evaluation, in the order std, swap, cond, ctxdep, ctxuse, postq, prefixce, latency; std is the
   item every level reads;
3. scoring (CPU);
4. LAT40SG's postq.

**Launch:**
- Concurrency follows the profile.
- Launch, pre-cap and hard-stop rules are PPL-3's, with cap 8.0, STOP_LAUNCH 7.7 and PRECAP 0.04.

**Estimate** (before launch, at the profiled throughput):
- trainings: 6 × 7,500 steps at 4.63 aggregate steps/s ≈ 2.7 union h, plus about 0.2 h of start-up and validation;
- evaluations: about 1–1.5 union h, partly overlapping the trainings;
- tests and profile: 0.15 h (ledger, measured);
- total: about 4–4.5 h without contention, below the 6 h target and the 8 h cap.
- Under contention, paused time does not count; slowed time does.
If the budget runs short:
- checkpoints are preserved;
- the remaining work is reported with the compute it needs;
- nothing is silently dropped.

**Gating:**
- Every GPU job requires `TESTS_PASSED` (tests run on the final code).
- Every GPU job also requires `PREREGISTERED` (this protocol and `p4_analyze.py` committed and pushed).
- Results are committed and pushed. A `runs/` folder name is never used inside `results/`, because `.gitignore`
  ignores `runs/` anywhere. Tracking is verified on the remote.

### 6.4 Budget amendment (2026-12-29, after the trainings, before any evaluation)

- **What changed:** the user raised the PPL-4 cap from 8.0 to 10.5 union GPU-h, in writing.
  STOP_LAUNCH moves from 7.7 to 10.2 (cap minus 0.3, as before); PRECAP and MARGIN are unchanged.
- **Why:** contention cost about 3.7 h — a driver reset, two simultaneous-validation hangs (root cause in
  `incidents/`) and CPU-starvation pauses. The trainings ended at 7.942 h with no evaluation run.
- **Scope:** the six preregistered primary evaluations, then CPU scoring and the analysis.
  No new training, arms or seeds.
- **Unchanged:** every threshold, margin, evaluation setting, sample size, bootstrap index and analysis rule
  in §§3–4.
- **Before the amendment:** no outcome measure of any new cell had been computed. Only training-time
  validation summaries existed (`final_eval.json`); no level or analysis reads them.

# PPL-3 report: gradient-pathway isolation (Phase 2), PPL-2 corrections (Phase 1), compact planning (Phase 4: not run)

**Status:** final for this tier (2026-12-28). The 8.0 union GPU-hour budget is spent (7.960 h, `results/s3/ppl3/gpu_ledger.json`). The scheduler stopped itself 0.04 h before the cap.

**Analysis:** `results/s3/ppl3/p3_analysis.json`, computed mechanically by `study3/ppl3/p3_analyze.py`. The script was committed (1f17dd9) before any PPL-3 output existed.

**Protocol:** `PROTOCOL_PPL3.md`, preregistered before outcomes. Every rule, margin, sample size, seed and evaluation protocol was applied unchanged.

**Pools:** dev2 and dev3t only. confirm3, confirm2 and the Study 1 pool stay sealed. No earlier verdict was changed.

## 0. Summary

1. **Phase 2 (both seeds, all 18 preregistered tests per seed): branch 3, family-dependent.**
   - **In the VQ family**, blocking the prior-fitting gradient through visible plan tokens helps substantially at both seeds:
     - precision +0.090 [0.066, 0.113] / +0.102 [0.078, 0.125];
     - COV / ceiling +0.16 / +0.20;
     - identity failure −0.15 / −0.18.
   - **In the categorical family**, opening the same path has *little effect* on precision (C0 − C0ST +0.003 [−0.022, 0.029] / −0.016 [−0.042, 0.010]) and COV, but raises identity failure (+0.11 / +0.10).
   - **The interaction is substantial:** precision −0.086 / −0.117; COV −0.17 / −0.22.
   - **Per the protocol:** the interaction is reported, and no universal gradient-path claim is made.
2. **The open path produces the same shortcut signature in both families, but it only costs precision in VQ.**
   - In both families at both seeds, the open arm:
     - relies more on earlier plan tokens (CE drop m 0 → 1 larger by 2.45 / 2.71 nats in VQ, 0.61 / 0.53 in categorical);
     - depends less on the context (KL at m = 8 lower by 0.52 / 0.60 and 0.52 / 0.39).
   - In both families, the open path lowers the posterior gain:
     - VQ 4.11–4.26 → 1.87–2.02 nats;
     - categorical 3.32–3.34 → 1.68–2.08.
   - The categorical prior's sampled-plan precision is unchanged anyway.
3. **How much of PPL-2's 0.20–0.22 posterior-type gain the pathway explains depends on the family it is measured in:**
   - starting from VQ, blocking recovers 41% / 50% of it;
   - starting from categorical, opening removes none of it (2% / −8%).
   - With the path blocked in both families, the categorical arm still leads by 0.13 / 0.10. That remainder comes from the rest of the bundle: code sampling, the straight-through form, codebook timing, κ, and the soft target.
4. **A new observation:** the blocked-path VQ arm learns the most informative plan of any arm. ORACLE precision is 0.672 / 0.686, against C0 0.64 and G-FLAT 0.52 / 0.50. Its prior lags further behind, however: the within-model gap is 0.36 / 0.37.
5. **Phase 1:** corrections were made to `REPORT_PPL2.md` (§9 errata) and to the claims, methods and route documents. The originals stay struck through.
   - G-FLAT and the plan arms both use 8 generator calls; the plan costs +3.8% FLOPs.
   - The "first slot carries most" statement is qualified.
   - "In distribution for both" is corrected.
   - r_ctx is broken into its numerator and denominator.
6. **Not run (budget):**
   - all of Phase 4 (compact planning, G-FLAT call budgets, short-plan coordination);
   - the context-alone component of Phase 1.2;
   - LAT40SG_s40's coordination part (κ_T).

   §6 gives the compute each needs.

## 1. Phase 1: corrections and audits

The full tables are in `REPORT_PPL2.md` §9. In brief:

- **1.1 Generator calls**, counted with forward hooks (`cost.json`):

  | condition | calls | tokens | GFLOPs / sample | latency, s / 256 samples |
  |---|---|---|---|---|
  | G-FLAT std | 8 (4 `draw_S` + 4 `draw_R`) | 660 | 141.4 | 2.16 |
  | every plan arm | 8 (4 plan + 4 realization) | 680 | 146.8 | 2.17 |
  | PRIOR m = 0 | 4 | 680 | 73.4 | — |
  | PRIOR m = 1 | 5 | 680 | 91.8 | — |
  | PRIOR m = 2 | 6 | 680 | 110.1 | — |
  | PRIOR m = 4 | 6 | 680 | 110.1 | — |
  | PRIOR m = 8 | 7 | 680 | 128.5 | — |
  | PRIOR m = 20 | 8 | 680 | 146.8 | — |
  | G-FLAT, n = 4 … 8 calls | n | 660 | 70.7 … 141.4 | — |

  The statement "the plan doubles the generator calls" was wrong.
- **1.2 Ordering:** one slot of a nested-dropout plan carries a large share of a smaller plan.
  - The first slot gives 49–67% of the full-plan realization-CE gain; a random slot 26–53%. In C0 either slot gives 24–26%.
  - The ordered part (first − random, CE) at m = 1 is 0.12–0.23 nats.
  - Under ORACLE, the first slot's precision advantage is significant in 3 of 4 arm × seed cases. Under PRIOR it is not significant at m = 1 at either seed.
  - Redundancy index (1 − gain(20) / (20 · gain(random 1))): 0.80–0.91 in every arm, C0 included.
  - The B − non-B prefix contrast is not in distribution for the non-B arms.
  - The context-alone component (m = 0, NONE) is Phase 4 and was **not run**.
- **1.3 r_ctx normalization:**
  - against G-LAT-40, the numerator accounts for 0.24–0.41 of the log r_ctx contrast; most comes from the categorical arms' small VALID reference gap (0.32–0.50 vs 3.5–4.1 slots);
  - the absolute PRIOR conditioning gap is still 2.2–4.5 × larger for categorical priors;
  - direct context-swap measures (the `ctxdep` part, same definition in every arm, KL at m = 0, random order):
    - VQ priors: G-LAT-40 0.48 / 0.47; G-LAT 0.55 / 0.58; DP 0.74 / 0.76;
    - categorical priors: C0 1.59 / 1.63; CB 1.55 / 1.43; CAB 1.48 / 1.38.

  So the categorical priors depend on the context about 3 × more per hidden token, measured directly rather than through r_ctx.

## 2. Phase 2: arms, tests, training

- **Arms (both seeds):**
  - **LAT40SG**: G-LAT-40's recipe with prior rows' visible inputs `from_c(sg(zq))`;
  - **C0ST**: C0's recipe with prior rows' visible inputs `from_c(cb[k] + (a − sg a))`.
- **Matched existing arms:** G-LAT-40 and C0 (PPL-2).
- **Everything else is identical within each pair:** 40% prior rows, data stream, masks, initialization (T7: 201 / 201 shared tensors), optimizer, 240k videos, no nested dropout, β = 0, detached targets.
- **Pre-training tests T1–T7 all passed** (`results/s3/ppl3/tests_p3.json`):
  - bitwise-identical forward values;
  - encoder gradient from the prior term only when the path is open (56 / 56 VQ tensors, 57 / 57 categorical with κ);
  - realization and commitment gradients equal within the replay floor;
  - parameter updates differ under production autocast and AdamW;
  - inference modules unchanged;
  - no target path when every slot is hidden.
- **Training:** all four runs completed 7,500 steps with their final evaluation. No collapse or information-discard flag fired (`flags`).
- **Final posterior gain (nats):**

  | | s40 | s41 |
  |---|---|---|
  | LAT40SG | 4.23 | 4.35 |
  | LAT40 | 2.09 | 1.96 |
  | C0 | 3.39 | 3.37 |
  | C0ST | 2.15 | 1.72 |

- **Run-to-run noise:** the warm-up losses of a new arm and its matched PPL-2 arm are close but not bitwise equal (GPU nondeterminism). For example, s40 step 400: LAT40 5.886 vs LAT40SG 5.907. Contrasts therefore include ordinary seed-internal run noise; the resume test (§5) puts it at about 1–2% relative parameter difference after 40 steps.

## 3. Phase 2 results

### 3.1 Primary outcomes

dev2 PRIOR samples at T 1.0, random order. Paired bootstrap with 10,000 resamples; Holm over 18 tests per seed. Sign convention: blocked − open.

| measure | Δ_VQ s40 | Δ_VQ s41 | Δ_CAT s40 | Δ_CAT s41 | I s40 | I s41 | status (Δ_VQ / Δ_CAT / I) |
|---|---|---|---|---|---|---|---|
| precision | +0.090 [0.066, 0.113] | +0.102 [0.078, 0.125] | +0.003 [−0.022, 0.029] | −0.016 [−0.042, 0.010] | −0.086 | −0.117 | **S+ / L / S−** |
| COV / ceiling | +0.163 | +0.196 | −0.006 | −0.023 | −0.169 | −0.219 | **S+ / L / S−** |
| identity failure | −0.153 | −0.183 | −0.115 | −0.096 | +0.038 | +0.087 | **S− / S− / U** |
| KL m = 0 (nats) | +1.32 | +1.40 | +0.31 | +0.58 | −1.00 | −0.82 | **S+ / S+ / S−** |
| KL m = 1 | +1.40 | +1.44 | +0.68 | +0.75 | −0.72 | −0.69 | **S+ / S+ / S−** |
| KL m = 8 | +0.52 | +0.60 | +0.52 | +0.39 | −0.01 | −0.21 | **S+ / S+ / U** |

**Arm levels (s40 / s41):**

| arm | PRIOR precision | COV / ceiling | identity failure | ORACLE precision |
|---|---|---|---|---|
| LAT40 (VQ open) | 0.220 / 0.213 | 0.471 / 0.420 | 0.787 / 0.804 | 0.461 / 0.459 |
| LAT40SG (VQ blocked) | 0.310 / 0.314 | 0.635 / 0.616 | 0.633 / 0.621 | 0.672 / 0.686 |
| C0 (categorical blocked) | 0.441 / 0.415 | 0.705 / 0.690 | 0.539 / 0.558 | 0.642 / 0.639 |
| C0ST (categorical open) | 0.438 / 0.430 | 0.711 / 0.713 | 0.653 / 0.654 | 0.545 / 0.522 |
| G-FLAT, reference | 0.519 / 0.504 | 0.739 / 0.726 | 0.399 / 0.471 | — |

**Decision (§4.3): branch 3.** I = S− on precision. One family is S (VQ) and the other L (categorical). The branch-3 condition holds in both readings.

### 3.2 Decompositions of PPL-2's gap G = C0 − G-LAT-40 (+0.222 / +0.202)

| reading | term | s40 | s41 |
|---|---|---|---|
| G = Δ_VQ + R_blocked | Δ_VQ | +0.090 (41% [31, 50]) | +0.102 (50% [40, 62]) |
| | R_blocked = C0 − LAT40SG | +0.132 (59%) | +0.100 (50%) |
| G = Δ_CAT + R_open | Δ_CAT | +0.003 (2% [−11, 13]) | −0.016 (−8% [−23, 5]) |
| | R_open = C0ST − LAT40 | +0.218 (98%) | +0.217 (108%) |

The two readings disagree, which is what the interaction means. The gradient path matters a lot when the plan is a deterministic VQ code and not at all, for sampled-plan precision, when it is a sampled categorical code. Half or more of the family difference remains with the path blocked in both.

### 3.3 Secondary outcomes

**Shortcut signature** (`shortcut_diagnostic`; branch 1's prespecified check, reported here descriptively). In both families at both seeds, the open arm shows the inter-token shortcut:
- a larger CE drop from m = 0 to m = 1 visible tokens: VQ +2.45 [2.39, 2.51] / +2.71; categorical +0.61 / +0.53 nats;
- a smaller m = 8 context KL: VQ −0.52 / −0.60; categorical −0.52 / −0.39.
- With the path open, the categorical prior's context dependence at m = 8 nearly vanishes: KL 0.053 / 0.033, vs 0.57 / 0.42 blocked.
- So the open path teaches both priors to predict plan tokens from other plan tokens instead of from the context. Only in VQ does this cost sampled-plan quality.

**Representation (posterior) effects:** in both families the open path makes the posterior plan less informative.

| arm | posterior gain (nats) | ORACLE precision | SHUF precision |
|---|---|---|---|
| LAT40 (VQ open) | 2.02 / 1.87 | 0.461 / 0.459 | 0.198 / 0.194 |
| LAT40SG (VQ blocked) | 4.11 / 4.26 | 0.672 / 0.686 | 0.087 / 0.073 |
| C0 (categorical blocked) | 3.32 / 3.34 | 0.64 / 0.64 | — |
| C0ST (categorical open) | 2.08 / 1.68 | 0.545 / 0.522 | — |

- Blocked-path plans control the future more: a mismatched plan hurts more (lower SHUF precision).
- Within-model gap (ORACLE − PRIOR): LAT40 0.24 / 0.25; LAT40SG 0.36 / 0.37; C0 0.20 / 0.22; C0ST 0.11 / 0.09.
- In the categorical family, opening the path shrinks the gap mainly by lowering ORACLE: the prior's samples stay as good while the posterior plans get worse.

**Conditional statistics on the cond sets** (s40 / s41):

| arm | r_ctx (numerator / denominator) | hit-rate ratio | VALID precision | OTHER precision | RECOMB precision |
|---|---|---|---|---|---|
| LAT40 | 0.015 / 0.023 (0.05–0.09 / 3.6–4.1) | 0.06 | 0.44 | 0.17–0.18 | 0.39 |
| LAT40SG | 0.24 / 0.23 (1.26 / 1.19 over 5.20 / 5.17) | 0.46 / 0.44 | 0.66 / 0.65 | 0.06 | 0.52 / 0.49 |
| C0 | 0.57 / 0.50 | 0.63 / 0.52 | 0.62 / 0.64 | — | — |
| C0ST | 0.33 / 0.41 (0.18 / 0.13 over 0.53 / 0.32) | 0.39 / 0.52 | 0.53 / 0.50 | 0.21 / 0.24 | — |

- LAT40SG's absolute PRIOR conditioning gap is 1.2–1.3 slots, the largest of any arm.
- **Dependency gain D of VALID posterior plans** (F2's measure):
  - VQ plans keep strong inter-slot dependencies whatever the path: 1.01 / 1.09 open, 1.36 / 1.18 blocked;
  - categorical plans have none: 0.00–0.02.
  - The blocked VQ prior captures some of that dependency (D 0.16 / 0.09); LAT40's prior captures none (−0.003).
- **Plan entropy and diversity:**
  - pooled prior and VALID entropy is 6.77–6.92 nats in every arm (the maximum is ln 1024 = 6.93);
  - within-context diversity (distinct codes among 20 slots) is 19.9–20.0 in every arm except LAT40SG, at 19.2 (repeated codes within a plan, consistent with its D).
- **Coordination κ_T** (s41: all four arms; s40: LAT40SG's p3 part not run):
  - s41: LAT40 0.284, LAT40SG 0.425 (Δ_VQ +0.141 [0.119, 0.163]); C0 0.431, C0ST 0.344 (Δ_CAT +0.087 [0.066, 0.109]); G-HIER 0.332;
  - s40: C0 0.389 vs C0ST 0.379 (Δ_CAT +0.010 [−0.009, 0.030]); LAT40 0.323.
- **Training curves** (`training_curves`): smooth in all four runs.
  - Forward-pattern CE at step 7,500 is similar across the arms (4.5–5.4).
  - LAT40SG ends with the lowest own-plan CE (3.09–3.12) and the highest posterior gain.
  - C0ST's posterior gain tracks C0's through the 1,500-step warm-up, in which prior rows contribute nothing. It falls behind from step 2,000 on (s40: 1.27 vs 1.60; s41: C0 1.51 at 2,000, C0ST 0.98 at 2,500) and ends at 2.15 / 1.72 vs 3.39 / 3.37.
  - Two C0ST evaluation rows are missing (s40 step 6,000, s41 step 2,000); both runs made a clean wall-limit exit at exactly those checkpoint steps. `train_p2.py` exits there before that step's evaluation and resumes at the next step. The checkpoint and the training trajectory are unaffected. The pause path checks after the evaluation, so it does not have this gap.

## 4. Phase 3: interpretation (branch 3)

**What is established at both seeds (prospective rules):**
1. In the VQ family, the straight-through prior-CE path into the encoder is harmful. Blocking it gives:
   - +0.09–0.10 precision;
   - +0.16–0.20 COV / ceiling;
   - −0.15–0.18 identity failure;
   - a prior that uses the context directly (KL at m = 0 ×3.7–4.0);
   - a plan twice as informative.
2. In the categorical family, the same path changes the representation and the prior's behavior (shortcut; context KL at m = 8 down by 0.4–0.5 nats; identity failure +0.10–0.11). It does not change sampled-plan precision or coverage (both L).
3. The effect differs by family (I = S− on precision and COV).

**What this does and does not say about PPL-2's improvement:**
- The gradient path is part of why G-LAT's prior failed. It accounts for 41–50% of G-LAT-40 → C0, measured from the VQ side.
- It is **not** why the categorical posterior works: the categorical prior is robust to the path. With the path blocked in both families, 0.10–0.13 precision (50–59% of G) remains between the families.
- The audit (`PROTOCOL_PPL3.md` §2.2) lists what differs inside that residual: code selection, the straight-through form, codebook update timing, κ, a hard vs soft prior target, and the evaluation posterior.
- A candidate the data point to, but do not test:
  - VQ posterior plans carry strong inter-slot dependencies (D ≈ 1.0–1.4) and categorical plans none (D ≈ 0);
  - a prior that factorizes over hidden slots given the visible ones cannot represent such plans from the context alone, however the encoder is trained;
  - this matches the two families' within-model gaps: 0.36–0.37 for blocked VQ, 0.20–0.22 for C0.
  - **Exploratory; not isolated.**
- No universal claim. The statement "the categorical gain comes from blocking the gradient" is **not supported**; neither is "it comes from stochasticity alone".

**Why the two families respond differently (hypothesis, exploratory):**
- In VQ, the prior-CE gradient through the identity straight-through path pushes the encoder's continuous features straight toward codes the prior can predict from other visible codes. The plan becomes less informative about the future (posterior gain halved) and the prior less tied to the context.
- In the categorical arm the same gradient reaches the encoder only through the softmax of a sampled one-hot. It costs ORACLE quality, but the sampled codes the prior must match stay as context-predictable as before.

## 5. Operations, safeguards and deviations (all operational; no experimental setting changed)

**Scheduling and memory:** the trainings needed more wall time than profiled because of other users' load on the shared GPU (2026-12-28 13:30–17:30: 4.7–5.6 s/step vs 0.91 measured at 4 concurrent). The approved operational changes:
- training wall limit 3.2 h (5076052);
- measured memory (5.0 GB per training).

**Crash and fix:** LAT40SG_s40 crashed at step ~4,500 (17:14). The cause was a Windows file-sharing violation: a reader held the ledger file while a worker atomically replaced it.
- The ledger now retries its reads and its replace (`RETRY_VERSION 2`, 71714e7 and 49b0b1f), and every training worker asserts the fixed version.
- The run resumed from its step-4,000 checkpoint. The crash log is kept (`runs/s3/ppl3/train_LAT40SG_s40.crash1.log`; copied to `results/s3/ppl3/data_snapshot/`).

**Pause / resume (user-approved 21:3x; cap unchanged):**
- **Trigger:** `pausectl.py` compares training throughput with a baseline of the same workers at the same concurrency (0.42 s/step alone, 0.91 at 4). A pause needs two consecutive 10-minute windows above 2.5 × baseline.
- **Pause:** each training saves a full checkpoint at its current step and exits; evaluations are stopped and keep their completed parts. No GPU launches while paused.
- **Resume:** after a cooldown of 20, 40, 80, then 120 min, and once other users' mean utilization has been at or below 30% for 10 minutes. This is measured only while none of our processes holds the GPU.
- **Stall stop:** after 6 h without progress.
- **Cap:** a graceful pre-cap checkpoint and stop at 7.96 h.
- **Tests** (`results/s3/ppl3/tests_pause_p3.json`, all pass):
  - **L1:** 6 concurrent ledger writers (40 forced ticks each) with 3 readers making ~37k reads each: no error, correct union;
  - **L2:** recovery after a killed writer, a stale lock and a torn .tmp;
  - **L3:** a mid-replace read waits;
  - **R1:** a pause checkpoint at step 4,020 of a copy of the real LAT40SG_s40 checkpoint: step, LR scheduler, AdamW state (196 tensors, step 4,020), GradScaler and every RNG stream;
  - **R2:** data, RNG fingerprint and LR of every step 4,001–4,040 bitwise equal with and without the pause;
  - **R3:** final parameters after the pause differ by 1.3% (max relative) vs 1.8% between two uninterrupted runs (GPU nondeterminism);
  - **R4:** each process is ledgered, and the 60 s gap with no process is not counted;
  - **R5:** resumed workers run ledger RETRY_VERSION 2;
  - **C:** controller decisions on a simulated clock.
- The light contention after 21:44 never triggered a pause.

**Scheduler deviations, all mine and logged:**
1. I paused LAT40SG_s40 twice at 21:47 at full checkpoints, steps 4,306 and 4,307, to restart the scheduler with a fixed budget projection. The fix projects running checkpointable jobs 0.25 h ahead instead of their full 3.2 h wall limit, which had blocked the concurrent evaluation.
2. At 22:18 I held all Phase 4 jobs, and stopped the two compact jobs that had just started. This kept the remaining budget on the Phase 2 primaries, per the approved priority. Their `FAILED` log lines are these deliberate stops.
3. At 22:27 I restarted LAT40SG_s40's evaluation with its parts reordered: std, cond, ctxdep, prefixce, swap, ctxuse, latency, p3. The primary outcomes ran first and the long secondary coordination part last. The parts themselves are identical, and completed parts were reused.
4. At the 7.96 h pre-cap stop, the LAT40SG_s40 evaluation was stopped during its last part (p3). Its completed parts were scored on the CPU under `_partial` markers, so a later full scoring is not blocked.

**Ledger:** 7.960 of 8.0 union GPU-hours, everything included: tests, profiling, four trainings with resumes, evaluations, the restart and resume tests.

## 6. Not run, and the compute each needs

Estimates are from this tier's measured part times. Calendar time is under today's evening contention (light; ~0.56 s/step with one concurrent evaluation).

| item | status | estimated union GPU-hours | calendar |
|---|---|---|---|
| LAT40SG_s40 coordination (p3 part: κ_T at s40, Δ_VQ κ_T at s40) | not run (budget) | 0.4–0.6 | ~1 h |
| Phase 4 compact: NONE, SHUF first / random m, PRIOR COV slot m; C0, CB, CAB × 2 seeds | not run | 1.2–1.8 | 2–3 h |
| Phase 4 G-FLAT at 4–8 calls (both seeds) | not run | 0.3–0.5 | <1 h |
| Phase 4 1-slot coordination (p3short; CB, CAB, C0 × 2 seeds) | not run | 1.0–1.5 | 2–3 h |
| **total to complete the approved plan** | | **≈ 3–4.5** | **≈ 5–7 h** if contention stays light |

Under the afternoon's heavy contention (5×), the pause controller would hold the jobs. Calendar time would then be bounded only by how long others' load lasts, with the 6-hour stall stop.

**Phase 4 questions left open:**
- Does a small plan control motion, or does the realizer rely on the context?
- How do short plans compare with G-FLAT at matched calls?

The retained-fraction, plan-pull and efficiency rules are preregistered and implemented (`p3_analyze.py`; all "not run"). The Phase 1.2 context-alone component is also open. Nothing about compact planning or efficiency is claimed.

## 7. Recommendation (not implemented)

See `paper/RESULTS_DRAFT.md` §R8 and `paper/ROUTE.md`. The recommended single next architecture experiment is a **quality** experiment on the blocked-path VQ plan: a 2 × 2 isolating code selection (argmin vs sampled) and the prior target (hard vs soft) at both seeds. Its aim is to close the largest remaining headroom, the 0.36–0.37 ORACLE − PRIOR gap of the most informative plan.

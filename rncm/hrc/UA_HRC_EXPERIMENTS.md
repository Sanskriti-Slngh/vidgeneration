# UA-HRC experiments: preregisterable design

Status: draft for review, 2026-12-31. Nothing here is approved or launched.
- Stage U0 is done: CPU, exploratory, on saved results.
- Stage U0c and Stage U1 each need separate approval: U0c for GPU generation; U1 for training plus GPU.
- The thresholds below are proposed now, before any UA result. Once approved, they are frozen.
- Contexts: dev2 only. confirm2, confirm3 and the Study 1 pool stay sealed.

## 1. Stage U0 (done; CPU; EXPLORATORY): headroom on existing E2 results

Outputs: `results/hrc/ua/u0_headroom.json`, `u0b_predictability.json`. Script: `hrc/ua_u0_headroom.py`. Summary in
UA_HRC_RESEARCH §1.3–1.4:
- The fine level's true-future likelihood gain rises with U.
- Its generation benefit (oracle and generated) does not rise with U, and is not predictable from the context.
- Limitation: one realization per context and condition.

## 2. Stage U0c (GPU about 0.15 union h; needs approval): the noise-free headroom test

This is the smallest experiment that can falsify the quality hypothesis for this domain.

**Question.** Once realization noise is averaged out, does the generation benefit of the fine level rise with future
uncertainty, and is it predictable from the context?

**Design.**
- Model: E2 final checkpoints, s40 and s41, unchanged.
- Contexts: dev2 0..511.
- Conditions, as `hrc_eval.item_cond` with the same posterior codes:
  - COARSE: z¹*, z² hidden;
  - REGEN: z¹* plus z² from the prior with seed SEED_REGEN;
  - FULL: z¹*, z²*.
- Realizations: R = 4 fresh realization keys r ∈ {75_001, 75_002, 75_003, 75_004}, never used before. Each is
  `HS.realize(..., r_seed=r)`, then `decode_detect`, then `stage_score` metrics.
- Samples: 3 × 4 × 512 = 6,144 per seed. S1 measured about 150 s per 2,048 samples at 4 realization passes, so about
  0.12 h per seed; both seeds run concurrently: **about 0.15 union h** with margin.

**Readouts (per seed).**
Per context, the gains are averaged over the 4 realizations:
- g_oracle = FULL − COARSE;
- g_gen = REGEN − COARSE;
for LEGAL, VREF and true-trajectory error on undetermined frames.

| readout | definition |
|---|---|
| slope | mean gain in the top U tertile minus the bottom, 2,000 bootstrap CIs over contexts |
| ρ | Spearman (average ranks) of the per-context gain with U |
| predictability | 5-fold CV ridge R² of the per-context gain from the 14 context features of U0b, 200-permutation p |
| noise ceiling | split-half reliability of the per-context gain (realizations {1, 2} vs {3, 4}), Spearman-Brown corrected |

**Reading rule (mechanical; fixed now).**
- **"Uncertainty-allocation headroom exists"** if, at both seeds and for at least one of LEGAL, VREF or trajectory
  error:
  - the oracle slope is > 0 with CI lower bound > 0, **and**
  - the CV R² of g_oracle has permutation p < 0.05.
- **"No allocation headroom (hypothesis falsified in this domain)"** if, at both seeds and for all three metrics:
  - the oracle slope CI includes 0 or is negative, **and**
  - CV R² p ≥ 0.05,
  - while the split-half reliability of g_oracle is ≥ 0.3. This last condition means the measurement could have
    detected structure.
- **"Inconclusive"** otherwise, including when reliability is < 0.3.

**Consequence.**
- U1 is proposed only if the reading is "headroom exists".
- "No headroom" closes UA-HRC as a quality hypothesis on this domain. It would remain a compute idea (the K = 0
  pass skip) and a candidate component for per-object allocation in S4.

## 3. Stage U1 (GPU about 2.0 union h; needs approval): the decisive allocation experiment

Run only if U0c reads "headroom exists".

### 3.1 Arms

| arm | weights | fine allocation at inference | role |
|---|---|---|---|
| E2 | existing E2 final | K = 16 always | original HRC (8 + 16) |
| CTRL-FT | E2 + 3,000 fine-tune steps, original objective, non-causal posterior | K = 16 | training-exposure control for NEST |
| NEST-16 | E2 + 3,000 steps, nested dropout + causal posterior (UA_HRC_IMPLEMENTATION §2.2) | K = 16 | fixed high capacity |
| NEST-4 | same weights as NEST | K = 4 | fixed low capacity (truncated) |
| NEST-FIX-K̄ | same weights | K = K̄ = 8 for every context | fixed, budget-matched |
| UA | same weights + allocator (§2.3 of the implementation plan) | K per context from predicted gains, mean K̄ = 8 | the method |
| RAND | same weights | a random permutation of UA's K assignments across contexts (same histogram, same mean) | random allocation, matched budget and FLOPs |
| ORACLE | same weights | K per context chosen from the **evaluation future's** likelihood labels, mean K̄ = 8 | upper-bound diagnostic only; never a claim |
| FIX-LOW-DEDICATED (optional, +0.6 h) | E2 + 3,000 steps with K = 4 fixed in training | K = 4 | a dedicated low-capacity model |

Notes on the arm set:
- **One set of weights serves five arms.** NEST-4, NEST-FIX-K̄, NEST-16, UA, RAND and ORACLE are the same model, so
  their differences are *allocation only*.
- **UA, RAND and ORACLE need no generation of their own.** With per-context outcomes from the fixed-K generations
  under identical keys, their outcomes are read off the fixed-K table. The pairing is exact, and their FLOPs equal
  those of their K histograms.
- **ORACLE avoids selecting on the realization it is scored on.** It chooses K from likelihood labels and is scored on
  generation realizations with different keys.
- **K = 24 is not tested** (UA_HRC_IMPLEMENTATION §2.5). "High capacity" means 16.

### 3.2 Data, contexts and keys

- **Training:** the same training set, batch 32 and schedule as E2's final phase (lr as the SD S1 fine-tune). Seeds 40
  and 41.
- **Allocator labels:** 4,096 *training* contexts per seed, drawn from the training split, disjoint from dev2 (test
  `ua_no_eval_leak_cpu`). True-future ARDM likelihood at K ∈ {0, 4, 8, 12, 16}, 4 keyed masks (keys 76_001…).
- **Evaluation:** dev2 0..1023. Plan keys SEED_VAL; 2 fresh realization keys {77_001, 77_002} for every arm and K.
- **Oracle labels:** dev2 likelihood at each K, keys 78_001…

### 3.3 Metrics

1. **LEGAL, VREF:** `hrc_eval.stage_score`, unchanged definitions.
2. **Trajectory error:** against the true future on undetermined frames (px), plus the distance to the nearest valid
   future (`vref_dist`).
3. **Concepts used per video:** the K histogram and mean.
4. **Inference cost:** FLOPs per sample (`hrc_cost.flops`) and wall-clock latency per 256-sample batch. Latency is
   measured once per arm on the same GPU, with other users' load recorded; it is descriptive only.
5. **Quality by U tertile:** all of the above, for each arm.
6. **Whether extra concepts improve the uncertain portions of a future:**
   - per-frame, per-digit trajectory error for K = 16 versus K = 4;
   - against the per-frame simulator spread (the U decomposed over frames and digits).
   Because slots are global, this is a readout, not a mechanism test (UA_HRC_RESEARCH §3 Q7).
7. **Allocation validity, using held-out improvement and not the model's own score:**
   - per context, the *measured* gain of K = 16 over K = 4 on the fresh realizations is compared with the
     allocator's *predicted* gain;
   - Spearman ρ with a bootstrap CI;
   - AUROC of "allocator gives more than K̄" against "measured gain above the median".

### 3.4 Decision rules (mechanical; both seeds required; paired bootstrap over contexts, 2,000 draws)

Gates, in order:

1. **P1 (nesting does not break the model).**
   - NEST-16 − CTRL-FT: LEGAL ≥ −0.03 (CI lower bound), and true-future likelihood at most 2 nats worse (CI upper
     bound).
   - Fail → stop. Report "nested training costs quality". Do not evaluate the allocator.
2. **P2 (ordered prefixes).**
   - True-future likelihood decreases monotonically in K (each +4 step has CI below 0, or is within 0.5 nats after
     K = 8).
   - K = 8 recovers ≥ 50% of the K = 0 → 16 likelihood gain.
   - Fail → report "no useful ordering"; the UA result is reported but labelled unsupported.
3. **Headroom gate.**
   - ORACLE − RAND in LEGAL ≥ 0.02, or in trajectory error ≥ 0.3 px better, with CI lower bound > 0.
   - Fail → stop. Report "no allocation headroom at K̄ = 8". UA versus RAND is reported descriptively but not tested.
4. **H1 (primary).** UA beats RAND at the same K histogram on LEGAL (≥ 0.02) or trajectory error (≥ 0.3 px), with CI
   lower bound > 0, **and** UA is not worse than NEST-16 on LEGAL by more than 0.01 (CI lower bound ≥ −0.01).
5. **H2 (allocation validity).** Spearman ρ(predicted gain, held-out measured gain) > 0 with CI lower bound > 0.
6. **H3 (uncertainty, secondary).**
   - The allocated K correlates with U (ρ > 0, CI > 0), **and**
   - the measured K = 16 − K = 4 gain has a positive high-minus-low U slope (CI > 0).
   - This is reported as "allocation follows uncertainty". H1 can pass without H3, in which case allocation follows
     something else, which is reported as such.

**Claims licensed.**
- "UA-HRC allocates capacity usefully" needs P1, P2, the headroom gate, H1 and H2 at both seeds.
- "…by future uncertainty" additionally needs H3.
- ORACLE never enters a claim except as the headroom gate.

### 3.5 Compute (union GPU hours; both seeds concurrent; estimates from measured S1 and E2 timings)

| phase | basis | union h |
|---|---|---|
| fine-tune NEST and CTRL-FT, 3,000 steps each, 2 seeds (2 windows of 2 concurrent runs) | SD S1 fine-tune 0.63 h per window of 2 | 1.25 |
| allocator labels: 4,096 train contexts × 5 K × 4 masks per seed | S1 likelihood ≈ 0.07 h per 1,024 contexts × about 40 forwards | 0.15 |
| oracle labels on dev2 1,024 × 5 K × 4 masks | same basis | 0.05 |
| generation: 5 K × 2 keys × 1,024 (NEST) + 2 × 2 × 1,024 (E2, CTRL-FT) per seed | S1: about 150 s per 2,048 samples | 0.30 |
| margin (about 15%) | — | 0.25 |
| **total** | | **≈ 2.0** |
| optional FIX-LOW-DEDICATED (+1 window) | | +0.63 |

- The ledger stands at 9.37 of 16 h, so 6.63 h remain.
- U0c (0.15) plus U1 (2.0) would leave about 4.5 h: just enough for SD-HRC S4 (about 4 h), with almost no margin.
- The CPU work (allocator fit, scoring, statistics) is not counted in the ledger.

### 3.6 Stop conditions (enforced by the runner, S1 pattern)

- Before each GPU phase: ledger + estimate ≤ 9.37 + 2.0 + 0.15 (the UA limit). Otherwise the runner refuses with
  `budget_stop`. It requires the approval marker `runs/hrc/UA_APPROVED`.
- On any job failure: finish the sibling job, stop, record the status.
- After training: P1 is evaluated on 256 contexts **before** generation on 1,024. If P1 fails, the runner stops,
  saving about 0.35 h.
- After the labels: if the allocator's CV R² on the training labels is ≤ 0 at both seeds, report "allocator cannot
  predict gains" and skip UA generation analysis. The fixed-K generations still run, since they answer P2 and the
  headroom gate.

## 4. What this design deliberately does not do

- It does not combine UA with SD-HRC gates or revision (UA_HRC_RESEARCH §6).
- No per-segment or per-object slots: a different posterior, belonging to S4.
- No K = 24, no ELBO over K, no learned halting. The reasons are in UA_HRC_RESEARCH §2.1 and §2.4: the wrong target,
  and more passes than it saves.
- It does not use the model's uncertainty score as evidence. H2 uses held-out measured improvement on fresh
  realizations.

## 5. Summary of requested approvals (none given yet)

| stage | resource | prerequisite |
|---|---|---|
| U0c | about 0.15 union GPU-h, existing checkpoints, inference only | none |
| U1 implementation and CPU tests | CPU only, new files on `ua-hrc-design` | U0c reads "headroom exists" (or the user overrides) |
| U1 run | about 2.0 union GPU-h (+0.63 optional) | CPU tests pass; explicit approval; budget check |

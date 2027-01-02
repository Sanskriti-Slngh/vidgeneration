# Experiment 4, version 2: generated decisions, discovered structure and selective revision (design only)

Revision of `hrc/E4_GENERATED_DECISION_DESIGN.md` (v1, commit f6b3ec7, which is preserved unchanged).
- **Status:** design, derivations and CPU correctness tests only.
- **Not launched:** no E4 run, no GPU, no sealed pool.
- **Tests:** `hrc/e4_world.py` and `hrc/e4_tests.py` → `results/hrc/e4/e4_design_tests.json`. All 9 tests pass.
  T7 passes only after replacing the planned criterion, which failed (§7).
- **Frozen verdicts are unchanged:** E1 PASS, E2 FAIL, H-GD FAIL, and E3 (3a NO-GO, 3a SUP-SEP GO, 3b GO, 3c NO-GO).

**What carries over from E3.** The mechanism is a **separate gate network trained by regression on utility measured
from a frozen predictor F** (3b). E4 keeps it and applies it to three measured utilities:

| gate | regresses | used for |
|---|---|---|
| G-SRC-UTIL | removal utility of a visible source for a hidden target (3b exactly) | which visible slots a hidden slot reads |
| G-HH-UTIL | the parallel-commit penalty of two hidden slots, I_F(x_i; x_j \| s) (§4) | which hidden slots may be generated together |
| G-STRUCT-UTIL | the reduction in generation passes from committing a variable first, ΔC (§7) | which decision to make early |

Straight-through training is not re-tested (3c answered that).

---

## 0. What changed from v1, by review point

| # | v1 problem | v2 resolution | test |
|---|---|---|---|
| 1 | plug-in KL on a 4 × 8¹² state space with 4,096 samples | exact log p; exact log q for schedule samplers; paired Monte Carlo (MC) KL; a provable lower bound for revisers | T3 |
| 2 | DEP-MH's reverse proposal is 0 after a successful correction; F's conditionals may not form a joint | stochastic selection with ρ ∈ [ε, 1 − ε]; a coherent target q_σ; exact-enumeration checks | T5 |
| 3 | no switch-first baseline | SWITCH-FIRST and SWITCH-FIRST-RECOMP, all methods compared on a cost-versus-KL curve in F passes | T6 |
| 4 | E2's U map scores visible → hidden edges only | hidden ↔ hidden I_F by commit-and-repredict, and set-level total correlation (TC) for synergy | T4 |
| 5 | the v1 null keeps regime-specific π, so the switch still moves content | FULL-NULL (shared partition, π, offsets and transforms) for the rules; the v1 null kept as STRUCTURE-NULL, reported only | T2, T7 |
| 6 | "coherence" rewards over-agreement; the simulator is noisy | every metric is measured against the exact noisy p, with a same-size true-sample noise floor | T9 |
| 7 | the switch is designated | a pass-count criterion C(S) discovers the structural decision (a hidden index, or a distributed pair); ΔTC was tried and fails | T7 |
| — | only repeated values | copy, shift (CD1's δ), random per-slot bijection, and a synergistic sum world | T8 |

---

## 1. Worlds

**Base.** The CD1 toy (`cd1_toy.World`):
- 12 content slots with V = 8 values;
- R = 4 regimes, each partitioning the slots into 4 groups of 3;
- tie probability τ = 0.85;
- the **generated switch** z_0 ∈ {0..3}, with r = z_0 and p(z_0 | c) = softmax(κ · c[:4]). κ = 0 is primary.

**Likelihood.** Each group g of regime r draws a latent ℓ ~ π_r, or ℓ = (g, h) in the sum world. Each slot shows
f_s(ℓ) with probability τ and is uniform otherwise:

  p(x | c) = p(z_0 | c) · Π_{g ∈ G(r)} Σ_ℓ π_r(ℓ) Π_{s ∈ g} [τ · 1(z_s = f_s(ℓ)) + (1 − τ)/V]        (1)

This is exact at full size: 4 groups × at most 64 latents × 3 slots per sample (T1: normalization 1 ± 1e-15;
sampler χ²/df = 1.02–1.05).

**Transforms** (the E4 requirement to go beyond repeated values):

| world | f_s | what a copy detector sees |
|---|---|---|
| POS-COPY | f_s(g) = g | in-group slots are equal |
| POS-SHIFT | (g + δ_s) mod V (CD1's toy; E3b already passed here) | equality is uninformative except by accident |
| **POS-BIJ (primary)** | perm_s[g], a random bijection per slot | equality is uninformative except by accident |
| POS-SUM (synergy) | f_a = perm_a[g], f_b = perm_b[h], f_c = perm_c[(g + h) mod V], g and h **uniform** | no single slot informs another |

**Invariance (why POS-BIJ is the right primary).** For bijections f and h, I(f(X); h(Y)) = I(X; Y), so every
information-based quantity is identical in POS-COPY, POS-SHIFT and POS-BIJ. The exact MIs agree to 1e-16 (T8). A
mechanism that measures utility must therefore behave the same in all three worlds. A mechanism that detects equal
values must degrade.
- T8, across 12 world seeds: an exact-MI source choice finds the target's group 12/12 times.
- The equality heuristic finds it 7/12 (shift) and 8/12 (bijection), by accidents of π.
- **Control gate G-EQ:** a gate that sees only the equality indicators 1(z_i = z_j). It must fail on POS-BIJ.

**Synergy (POS-SUM).**
- With uniform latents, z_c is pairwise independent of z_a and of z_b: I = 7e-17 (T8).
- The pair determines it: I(z_c; z_a, z_b) = 0.35 nats in the small world.
- So the add-one utility from EMPTY (E2's U) is 0 for every single source.
- The **removal** utility from DENSE (3b's estimator) is not:

  U_rem(a → c) = I(z_c; z_a, z_b, rest) − I(z_c; z_b, rest) = I(z_c; z_a | z_b, rest) > 0

  So 3b's removal-utility gate is predicted to select {a, b} at d = 2, while an add-one gate cannot. This is a
  derivation-backed prediction, tested as a secondary.

**Nulls (review point 5).**
- **Verified in the code:** `cd1_toy.World` draws π with one row per regime *also in the null toy*. Only the partition
  is shared.
- **STRUCTURE-NULL** (the v1 null):
  - I(z_0; content) = 0.132 nats in the small world (T2), so the switch still moves the content marginals;
  - committing the switch first still shortens generation (4 vs 6 or more passes; T7);
  - it is a valid null only for the *graph* (the true graph is independent of z_0), not for generation.
- **FULL-NULL:** the partition, π, δ and the bijections are all shared across regimes.
  - I(z_0; content) = 1e-16 (T2), and every variable has the same C (4.0; T7).
  - This is the primary null for every rule.

**Discovery worlds (review point 7).**
- **DISCOVER-IDX:** the switch sits at a random, undisclosed index. F has no role embedding, only positions.
- **DISCOVER-DIST:** two half-switches a, b ∈ {0..3}, uniform, with r = (a + b) mod 4. Neither alone carries any
  information about r.

**Small world (for exact enumeration).** 6 content slots, V = 3, R = 2, one switch: 2 · 3⁶ = 1,458 states, or
4,374 with a distributed switch. The joint table is exact.

## 2. Models

- **F:** the CD1 toy plan model, generalized to n ∈ {13, 14} variables.
  - `cd1_toy.py` hard-codes S, V and NG, so E4 uses a parametric copy. The original is untouched.
  - Training as 3b: RM-CE, random visibility masks (z_0 visible in about half), random graphs q ~ U(0.1, 1),
    2,000 steps, batch 256, AdamW lr 2e-3, seeds 40 / 41.
  - Frozen afterwards (grads cleared at freeze, the E3 fix).
- **Gates:** separate networks reading (c, V, z_V) with values embedded and masked. F receives no gradient.
  - The three UTIL gates of the table above.
  - SUP positive controls: true graph, true hidden-hidden independence, true structural set.
  - G-CTX (reads c only).
  - G-STATE-SHUF (another context's visible values, same V).
  - G-EQ (equality indicators only).

## 3. Estimating distributional fit (review point 1)

**Why plug-in fails.**
- The full world has 4 · 8¹² ≈ 2.7 · 10¹¹ states.
- T3: 4,096 exact samples from p contain 3,968 distinct states.
- The plug-in KL(p̂ ‖ p) of those *exact* samples is **7.41 nats** (truth: 0). Any plug-in joint KL at this size
  measures sample size, not fit.

**Exact log q for schedule samplers.**
- A schedule commits set A_t at pass t, each slot drawn independently from F given the committed slots.
- If A_t = a_t(c, x_{A_<t}) is a **deterministic** function of the context and the committed values, the pass sets
  of a complete x are determined by x itself (by induction: A_1 = a_1(c); A_t depends only on x_{A_<t}). Hence

  q(x | c) = Π_t Π_{j ∈ A_t} F(x_j | c, x_{A_<t})        (2)

  is exact, with one F pass per generation pass.
- This covers FIXED, RECOMP (the maps are deterministic functions of the state), SWITCH-FIRST and SEQUENTIAL.
- RANDOM is made deterministic by drawing its schedule once per context from a keyed seed. The alternative, a mixture
  over schedules, is intractable. By convexity, E_σ KL(p ‖ q_σ) ≥ KL(p ‖ E_σ q_σ); reported as such if used.

**Primary metric: forward KL per context.**
- Estimator: KL(p ‖ q) ≈ (1/N) Σ_n [log p(x_n | c_n) − log q(x_n | c_n)], with x_n ~ p.
  - log p from (1).
  - log q from (2), evaluated by **teacher-forcing** the schedule on x_n: the maps and pass sets are computed at the
    teacher-forced states.
  - Unbiased, with SE from the per-sample variance.
- **Paired:** all schedules are scored on the same (c_n, x_n), so differences have small SEs (common random
  numbers).
- T3 (small world): the MC estimate is 0.257 ± 0.011 against the exact 0.264.
- The reverse KL E_q[log q − log p] is also exact per sample and is reported.
- Units: nats per context (13–14 variables).

**Revisers (MH) have no tractable density.** They are scored by a **provable lower bound**. Since p(x | r) factorizes
over the groups of r,

  KL(q ‖ p) = KL(q_r ‖ p_r) + E_{r~q} KL(q(x | r) ‖ Π_g p_g(x_g | r))
            = KL(q_r ‖ p_r) + E_{r~q} [ TC_q(groups | r) + Σ_g KL(q_g(· | r) ‖ p_g(· | r)) ]
            ≥ D_LB(q) := KL(q_r ‖ p_r) + E_{r~q} Σ_g KL(q_g(· | r) ‖ p_g(· | r))        (3)

- Each term is a 4-cell or 512-cell table against the **exact** p_g (`World.group_tuple_dist`).
- Estimated with plug-in plus Miller–Madow, on 32,768 samples per condition (about 8,192 per regime).
- **Noise floor:** the same estimator on 32,768 exact p samples is subtracted. Its bootstrap sets the resolution.
- **Calibration:** for schedule samplers, where the exact reverse KL is known, D_LB is reported beside it. This shows
  how much of the true divergence the bound captures in this world.
- D_LB ignores cross-group dependence that q invents, the TC term. The pairwise cross-group MI of q against p's
  exact 0 is reported beside it.

**Low-dimensional diagnostics (reported, not rules).** Per-slot marginals given r, same-group pair tables (64 cells),
and the agreement profile (§6), each against exact p with the same noise floor.

## 4. Hidden ↔ hidden dependence for parallel commits (review point 4)

**U cannot score hidden pairs.**
- E2's U(i → j | s) adds a *visible* source i, so it needs x_i's value.
- The question for parallel generation is different: may hidden i and j be committed in the same pass?

**The parallel-commit penalty.**
- Committing A in one pass draws x_A ~ Π_{j ∈ A} F(x_j | s).
- If F's conditionals equal p's marginals p(x_j | s), the excess forward KL of the pass is

  KL(p(x_A | s) ‖ Π_{j ∈ A} p(x_j | s)) = TC(x_A | s)        (4)

  This is I(x_i; x_j | s) for a pair.
- T4 (exact, small world): the parallel-pair KL equals I to 1e-16 for every pair tested. The parallel-triple KL
  equals TC (0.2375).

**Estimator from F (commit-and-repredict, the GD M3 construction):**

  I_F(i; j | s) = Σ_{x_i} F(x_i | s) · KL(F(x_j | s, x_i) ‖ F(x_j | s))        (5)

- Cost: one pass per value of x_i gives every j at once, so 1 + V · |H| passes per state.
- T4: (5) equals the exact I to 4e-16 for a coherent F.
- For an incoherent F, (5) is not symmetric. The schedule uses max(I_F(i; j), I_F(j; i)).

**Synergy.**
- In POS-SUM every pairwise I is 0 while TC(a, b, c | s) = 0.175 (small world). A pairwise scheduler would commit a
  synergistic triple together.
- **SET-CHECK variant (secondary):** before committing a greedy set A, estimate TC_F(x_A | s) by MC chains (|A|
  passes per chain; 32 chains), and drop the last-added member while TC_F > η.

**Scheduler.** Greedy: add hidden slots in a keyed random order while every pairwise I_F with the chosen ones is
below η.
- η is fixed in advance at **0.02 nats**.
- The curve over η ∈ {0.005, 0.01, 0.02, 0.05} is reported, not used for the rules.

**G-HH-UTIL** regresses (5) at sampled states, which is the 3b mechanism applied to hidden pairs.

## 5. DEP-MH: validity, coherence and the switch-first baseline (review points 2, 3)

**5.1 v1's DEP-MH never accepts the moves it exists for.**
- v1 reopens A(x) = {i : strong edge into i ∧ F(x_i | x_−i) < 0.2}, a deterministic set, and treats selection as part
  of the proposal:
  - forward: Q(x → x′) = 1[A(x) = A] · q_A(x′_A | x_−A);
  - reverse: Q(x′ → x) = 1[A(x′) = A] · q_A(x_A | x_−A).
- A **successful** correction makes F(x′_i | x′_−i) ≥ 0.2, so i ∉ A(x′), so A(x′) ≠ A. The reverse probability is 0
  and the acceptance is 0.
- The MH form is valid but accepts only moves that leave the inconsistency in place.
- T5 (exact, 1,458 states): 43% of the proposal mass from triggered states goes to such moves, and the chain moves on
  2.2% of steps.
- **DEP-RAW** (no correction) is not p-invariant (‖pK − p‖∞ = 0.13). It is also reducible: trigger-free states are
  absorbing, so it converges to whichever of them it reaches, not to p.

**5.2 The fix: stochastic selection.**
- Selection rule:

  ρ_i(x) = ε + (1 − 2ε) · σ(β(θ − F(x_i | x_−i))),   Pr(A | x) = Π_{i ∈ A} ρ_i(x) Π_{i ∉ A} (1 − ρ_i(x))

  with ε = 0.05, θ = 0.2 (v1's threshold) and β = 8. A map-gated variant multiplies σ(·) by the normalized strongest
  edge into i from the newly committed slots, with the same floor ε.
- Proposal: x′_A ~ q_A(· | x_−A) = Π_{i ∈ A} F(x′_i | x_−A).
- Acceptance:

  α = min{1, [π(x′) · Pr(A | x′) · q_A(x_A | x_−A)] / [π(x) · Pr(A | x) · q_A(x′_A | x_−A)]}        (6)

- **Validity.** This is MH on the joint proposal (A, x′_A). Its reversal at x′ is (A, x_A), because x′_−A = x_−A.
  Pr(A | x′) ≥ ε^|A| (1 − ε)^(n − |A|) > 0, so every move is reversible, and (6) gives detailed balance with respect
  to π.
- Both q_A terms condition on the same x_−A, so one F pass serves both.
- T5: detailed balance holds to 1.3e-18 (target p) and stationarity to 7e-17. The chain moves on 9.2% of steps,
  against v1's 2.2%.

**5.3 The target must be a coherent joint.**
- F's masked conditionals need not be the conditionals of any joint. T5 builds an incoherent family (ε = 0.6
  perturbation) and measures:
  - **Brook path inconsistency:** log p(x)/p(y) along single-site paths in two orders differs by up to 4.1 nats,
    against 3e-15 for the coherent family;
  - the joints F implies through two generation orders differ: KL(q_switch-first ‖ q_switch-last) = 0.32;
  - random-scan pseudo-Gibbs (v1's ALL reviser) converges to a **third** distribution (KL 0.27 and 0.16 from the two
    order joints).
- Hence "F's joint" is undefined, and v1's Gibbs revisers had no stated target.
- **v2 target:** π = q_σ, F's sequential factorization in a fixed reference order σ (switch first). It is a valid
  joint, and evaluating it costs n passes.
- T5: with the incoherent F and target q_σ, detailed balance holds to 2.6e-18.
- A revision targeting q_σ can approach p only to within KL(p ‖ q_σ), which is exact by (2) and reported as the
  ceiling.
- The toy also runs a **DEP-MH-P** reference with target p, to separate kernel behaviour from F's error.
- **Coherence diagnostics on the trained F (reported):** Brook inconsistency on 512 random pairs, and
  KL(q_σ1 ‖ q_σ2) between two orders by MC with (2).
- **Code-path check before any rule:** the trained neural F architecture, trained on the small world, must pass
  detailed balance (< 1e-10) by enumeration.

**5.4 Switch-first, and the honest prediction (review point 3).** Cost unit: one F pass over the batch.

| method | generation passes | measurement passes | exact KL (T6, small world, coherent F) |
|---|---|---|---|
| SWITCH-FIRST-RECOMP (z_0 alone, then greedy recompute) | 4 | maps per pass | **0** (forward and reverse) |
| SWITCH-LATE-FIXED (v1's 4D setting) | 4 | 0 | 0.264 forward / 0.312 reverse |
| SWITCH-LATE-RECOMP | 7 | maps per pass | 0 |
| SEQUENTIAL | 7 | 0 | 0 |
| SWITCH-LATE-FIXED + k DEP-MH steps (target p) | 4 + about (2n + 1)k | — | reverse 0.312 → 0.255 → 0.215 → 0.185 → 0.161 → 0.143 (k = 0..5) |

- When the structural decision is known and can be committed first, **committing it first dominates revision at any
  matched cost.** v2 preregisters that expectation for POS-BIJ.
- Revision earns a role only where the decision is unknown (DISCOVER worlds, §7) or was committed late.
- Every 4C and 4D method is reported on a **KL-versus-total-F-passes curve**. Measurement, MH target and selection
  passes all count.
- The 4D rule compares revision to SWITCH-FIRST and DISCOVERED-FIRST at matched total passes.

## 6. Noise: measure against p, not against agreement (review point 6)

- Under the true simulator, a 3-slot group's maximal agreement with any latent is 1, 2 or 3 with probabilities
  **0.040 / 0.304 / 0.656** (T9, exact, full world).
- A sampler that always produces full agreement scores v1's "coherence" 1.0, yet is wrong by a total variation (TV)
  of 0.34.
- v2 reports:
  - the forward and reverse KL (§3);
  - D_LB (3);
  - the **TV between the sampler's agreement profile and p's exact profile**, minus the same-size true-sample floor.
- In transform worlds, "agreement" means z_s = f_s(ℓ) for the best latent ℓ, as T9 computes it.
- v1's "incoherence created by parallel commits" (same-group pairs committed together) remains a *diagnostic*. Its
  cost is measured by (4).

## 7. Discovering which decision is structural (review point 7)

**Planned criterion, failed and kept on record.** The planned criterion was

  ΔTC_i = TC(x_−i) − TC(x_−i | x_i) = Σ_k I(x_i; x_k) − I(x_i; x_−i)

- T7: in the positive world the switch scores **−0.027**, lowest of all 7 variables, with content slots at 0.07–0.19.
- Committing the switch *increases* the remaining TC. The mixture over partitions dilutes the marginal dependence, and
  fixing r sharpens it.
- ΔTC ranks "hubs", not decisions that organize the rest. It is **not used**.

**Adopted criterion: generation cost after committing S first.**

  C(S) = 1 + E_{x_S}[ passes of the greedy parallel recompute scheduler (§4, η) on the remaining variables | x_S ]

  The structural set is S* = argmin_{|S| ≤ 2} C(S), with singles first and pairs searched only if no single
  improves on C(∅).

T7 (exact, small world, η → 0):

| world | C(i) for each variable | winner |
|---|---|---|
| positive, switch hidden at index 3 | switch **4.0**; content 6.0–6.5 | the switch |
| FULL-NULL | all 4.0 | none (the switch gains nothing, as required) |
| STRUCTURE-NULL | switch 4.0; content 6.0–7.0 | the switch (it is structurally relevant there, which is why this is not the null) |
| DISCOVER-DIST | singles 6.0–7.0; the half-switch pair **4.0**; the best content pair 5.0 | the pair |

**Estimating it in E4.**
- C is estimated from F's maps (5) after committing candidate values, with MC over x_S (8 draws per candidate).
- Cost: about V · (1 + V|H|) passes per candidate per state, computed on 512 contexts.
- **G-STRUCT-UTIL** regresses the measured ΔC = C(∅) − C(i). It is the 3b mechanism again.
- **DISCOVERED-FIRST schedule:** commit Ŝ* first, then recompute.
  - Compared to SWITCH-FIRST (oracle knowledge of the index), RANDOM-FIRST and RECOMP with no ordering.
  - Compared to revision after a late decision, at matched passes.

**Limits.**
- C uses pairwise CMIs, so synergy (POS-SUM) is invisible to it without SET-CHECK.
- The pair search is O(n²) candidates × V² values, which is affordable at n = 14 only as a fallback.
- A continuous analogue for video (which latent organizes the rest) is discussed in §10, not designed.

## 8. Experiments and proposed rules

v1's thresholds are carried over unchanged where they apply. Rules marked **NEW** need approval.
- **Defaults:** κ = 0, seeds 40 / 41, d ∈ {1, 2}. Every rule must hold at both seeds (and at the same d where d
  applies).
- **Evaluation:** 4,096 held-out contexts, key 88_900, one state per context. CIs from a bootstrap over contexts.

**4A, measurement (POS-BIJ; z_0 visible; v1 rule).**
- Δ(MEAS-CTX − MEAS-STATE) ≥ 0.5 nats with CI lower bound > 0.
- Δ(MEAS-SHUF − MEAS-STATE) ≥ 0.25 with CI lower bound > 0.
- FULL-NULL: both |Δ| ≤ 10% of the POS-BIJ values.
- MEAS uses removal utility (3b), reported beside add-one U.

**4B, learning (v1 rule, with G-SRC-UTIL).**
- SUP control: AUROC ≥ 0.9.
- G-SRC-UTIL: AUROC ≥ 0.9; Δ(G-CTX-UTIL − G-SRC-UTIL) > 0 with CI lower bound > 0; G-STATE-SHUF ≥ 0.25 nats worse.
- FULL-NULL as in 4A.
- **NEW, beyond copies:**
  - G-SRC-UTIL's AUROC on POS-BIJ is within 0.05 of POS-COPY's;
  - G-EQ's AUROC on POS-BIJ is < 0.7.
  - (Invariance prediction, §1.)
- **Secondary (POS-SUM, d = 2):** removal-utility G-SRC recovers the {a, b} pair for c (AUROC ≥ 0.9 over pair
  candidates); add-one U does not.

**4C, generation (POS-BIJ; exact forward KL per context, paired, §3).**
- **NEW, replacing v1's agreement-based ratio:**

  ρ_4C = [KL(RECOMP) − KL(SEQ)] / [KL(FIXED) − KL(SEQ)] ≤ 0.5, with the bootstrap CI upper bound < 1.

  RECOMP, FIXED and SEQ are equalized on generation passes except SEQ, which is the reference ceiling.
- RECOMP's forward KL is no worse than RANDOM's + 0.01 nats (v1).
- FULL-NULL: |KL(FIXED) − KL(RECOMP)| ≤ 10% of POS-BIJ's.
- Reported:
  - SWITCH-FIRST-RECOMP (predicted best);
  - RECOMP-LEARNED with G-HH-UTIL, and its ρ_4C;
  - the KL-versus-passes curve;
  - the reverse KL, D_LB and the agreement-profile TV.

**4D, revision (z_0 committed in the last pass).**
- **v1 rule, rewritten against p:**
  - DEP-MH's D_LB is no worse than ALL-MH's + 0.01 nats;
  - preservation ≥ 0.8;
  - revision precision ≥ 2 × DEP-RANDOM's (CI lower bound > 0);
  - FULL-NULL: DEP reopens ≤ 10% of the slots ALL does.
  - ALL-MH is a random-scan MH with the same target q_σ. ALL-PSEUDO (v1's Gibbs) is reported, not ruled.
- **NEW:** at matched total F passes, the D_LB of DEP-MH is compared to SWITCH-FIRST-RECOMP's.
  - **Prediction, POS-BIJ:** DEP-MH loses (§5.4).
  - **DISCOVER-IDX and DISCOVER-DIST, the test that matters for the broader hypothesis:** DEP-MH is compared to
    DISCOVERED-FIRST and to RANDOM-FIRST + DEP-MH at matched passes.
- Reported: DEP-MH-P (target p); the map-gated variant; precision, recall and preservation; passes.

**4E, discovery (DISCOVER-IDX, DISCOVER-DIST; NEW).**
- DISCOVER-IDX: Ŝ* equals the switch in ≥ 90% of contexts (measured C), and G-STRUCT-UTIL's top-1 is the switch in
  ≥ 80%.
- DISCOVER-DIST: the pair search returns {a, b} in ≥ 80%.
- DISCOVERED-FIRST's forward KL is within 0.05 nats of SWITCH-FIRST-RECOMP's.
- FULL-NULL: DISCOVERED-FIRST's KL gain over RANDOM-FIRST is ≤ 10% of the positive world's.

**Falsifiers (additions to v1's §6).**

| finding | falsifies |
|---|---|
| 4B passes on POS-COPY but G-SRC-UTIL degrades on POS-BIJ | that the 3b gate learns dependence rather than value equality |
| G-EQ passes on POS-BIJ | the world or the control (a construction error) |
| 4C ρ_4C > 0.5 | that hidden-hidden dependence recomputed during generation buys parallel generation |
| 4D: DEP-MH beats DEP-RANDOM but loses to SWITCH-FIRST or DISCOVERED-FIRST at matched passes | revision as the better use of compute, where the order can be chosen |
| 4E fails on DISCOVER-IDX | that the model can find a structural decision it was not told about |

## 9. CPU correctness tests (done; `results/hrc/e4/e4_design_tests.json`, all_ok; about 105 s on 1 thread)

| test | checks | result |
|---|---|---|
| T1 | exact likelihood and sampler, all 4 transforms | normalization 1 ± 4e-16; χ²/df 1.02–1.05; full-size group tables sum to 1 |
| T2 | nulls | I(z_0; content): positive 0.34, STRUCTURE-NULL 0.13, FULL-NULL 1e-16; full-size parameters shared or not as specified |
| T3 | estimators | exact chain q sums to 1; sequential F equals p; MC forward KL 0.257 ± 0.011 against exact 0.264; plug-in of exact samples at full size 7.41 nats (truth 0) |
| T4 | hidden ↔ hidden | (5) equals exact I to 4e-16; parallel pair KL = I; parallel triple KL = TC; synergy: pairwise 0, TC 0.175 |
| T5 | DEP-MH | deterministic trigger: 43% zero-reverse mass; raw chain not invariant (0.13); stochastic MH detailed balance 1e-18 (target p) and 3e-18 (incoherent F, target q_σ); Brook 4.1 against 3e-15; pseudo-Gibbs ≠ either order joint |
| T6 | switch-first and revision | table of §5.4; KL under MH revision monotone non-increasing |
| T7 | discovery | ΔTC fails (the switch is lowest); C(S) finds the hidden switch and the distributed pair, and gains nothing in FULL-NULL |
| T8 | transforms | exact-MI choice 12/12 seeds, equality heuristic 7–8/12; synergy pairwise I = 0 with pair I = 0.35 |
| T9 | noise | exact agreement profile 0.040 / 0.304 / 0.656 |

**Recorded corrections made during testing.**
1. The sum world first used a Dirichlet π. With non-uniform latents, z_c is *not* pairwise independent of z_a. It now
   uses uniform latents, which the synergy test requires.
2. The first T8 averaged in-group statistics over both regimes. It now conditions on regime 0.
3. T7's ΔTC criterion failed as described in §7 and was replaced by C(S). The failure is kept in the JSON
   (`dTC_candidate_identifies_switch: false`).

## 10. What E4 v2 does not settle

- **The video bridge (v1 §7 stands).** The GD audit (GD_RESULTS_REPORT §3c) adds a constraint. The D1 decoder ignores
  the fine *arrangement* but depends on which codes appear. Any structure a video-scale selector exploits must change
  the code multiset to matter for video.
- **The continuous analogue of C(S).** For video latents, "the decision that organizes the rest" would be the latent
  whose commitment most reduces the measured parallel-commit penalty (5) of the remainder. That requires (5) at video
  scale (1 + V|H| passes per state; GD's M3 cost) and is not designed here.
- **A model trained with sparse or state-dependent graphs.** It is the remaining route to organization that is not
  confined to the plan model's internal statistics.

## 11. Cost

**Implementation (CPU; no GPU; no new data).**

| component | status | size |
|---|---|---|
| `e4_world.py`: worlds, exact likelihoods, table machinery, kernels | done | about 400 lines |
| `e4_tests.py`: T1–T9 | done | about 315 lines; 105 s |
| parametric F and the gates (G-SRC, G-HH, G-STRUCT, SUP, G-CTX, SHUF, G-EQ); reuses `cd1_repair`'s gate and utility code | to do | about 350 lines |
| measurement: removal and add-one U, (5), C(S), exact log q (2) with teacher forcing | to do | about 300 lines |
| generation and revision: schedules, SET-CHECK, DEP-MH, ALL-MH, D_LB (3), agreement profile, noise floors | to do | about 350 lines |
| run and decide scripts (rules of §8, INCOMPLETE on missing pieces, the A6 convention) | to do | about 300 lines |
| pipeline tests: neural F on the small world against enumeration (exact q, MH detailed balance), smoke runs | to do | about 150 lines; about 15 min CPU |

**Compute (projected from E3: 1.47 h per run on 2 threads with 4 gates; F 0.1 s per step; utility gate 0.35 s per
step).**

| per (world, seed), 4 threads | time |
|---|---|
| F training (2,000 steps) | about 4 min |
| G-SRC-UTIL, 2,000 steps | about 12 min |
| G-HH-UTIL, 1,000 steps at batch 128; (5) costs up to 1 + 8 · 13 passes per state | about 30–40 min |
| SUP, CTX and EQ controls | about 10 min |
| 4A / 4B evaluation | about 20 min |
| 4C: 7 schedules × 4,096 contexts, generation plus teacher-forced scoring, recompute maps | about 45 min |
| 4D: 5 revisers × up to 8 MH steps × 32,768 samples, with noise floors | about 30 min |
| G-STRUCT and C(S) measurement (DISCOVER worlds only, 512 contexts) | about 30 min |
| **total** | **about 2.5 h (3 h in DISCOVER worlds)** |

| stage | runs | CPU run-hours | wall time (2 runs at a time, 4 threads each) |
|---|---|---|---|
| **Stage 1, primary:** POS-BIJ, FULL-NULL (BIJ) | 2 × 2 seeds = 4 | about 10 | about 5 h |
| **Stage 2, secondary:** POS-COPY, POS-SHIFT, POS-SUM, STRUCTURE-NULL, DISCOVER-IDX, DISCOVER-DIST, κ = ∞ sanity, κ = 1.5 | 8 × 2 = 16 | about 42 | about 21 h (or about 14 h at 3 concurrent) |

- **GPU:** 0 GPU-hours. The HRC ledger stays at 10.8815 h.
- At most 8 threads of the shared machine's 16 at a time, leaving room for other users' jobs, which are not touched.

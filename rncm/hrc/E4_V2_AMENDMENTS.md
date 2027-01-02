# E4 v2: amendments, CPU implementation, and the finalized Stage 1 protocol

- **Status:** implemented and CPU-tested. **No Stage 1 run has been executed.** Full runs need approval; `e4_run.py`
  refuses a non-smoke run unless `runs/hrc/E4_RUN_APPROVED` exists.
- **Preserved unchanged:** `E4_GENERATED_DECISION_DESIGN.md` (v1) and `E4_DESIGN_V2.md` (v2), `e4_world.py`,
  `e4_tests.py` and `results/hrc/e4/e4_design_tests.json`. This document amends v2; where they differ, this one
  applies, and every difference is listed in §A.
- **Frozen verdicts are unchanged:** E1 PASS, E2 FAIL, H-GD FAIL, E3 (3a NO-GO, 3a SUP-SEP GO, 3b GO, 3c NO-GO).
- **Compute:** CPU only. 0 GPU-hours; the HRC ledger stays at 10.8815 h. No sealed pool (confirm2, confirm3, Study 1)
  was opened. No download, paid API or external compute.

| file | role |
|---|---|
| `hrc/e4_eq.py` | equalized worlds (§B1) |
| `hrc/e4_exact.py` | exact table machinery: criterion, discovery, policies, revisers (§B2–B5) |
| `hrc/e4_amend_tests.py` → `results/hrc/e4/e4_amend_tests.json` | T7b, T10–T13, exact (all_ok) |
| `hrc/e4_models.py` | role-free F (`FullNet`) and gates (§B7) |
| `hrc/e4_core.py` | neural measurement, gate training, policies, teacher-forced likelihoods |
| `hrc/e4_run.py` | one Stage 1 run per (world, seed) |
| `hrc/e4_f_probe.py` → `results/hrc/e4/e4_f_probe_{small,full}.json` | P0, F adequacy only (§B8) |
| `hrc/e4_pipeline_tests.py` → `results/hrc/e4/e4_pipeline_tests.json` | P1–P6 (§B9) |
| `hrc/e4_decide.py` → `results/hrc/e4/e4_stage1_decision.json` | the Stage 1 decision (§C4) |

## A. Differences from v2, by correction

| # | correction | v2 | now | where |
|---|---|---|---|---|
| 1 | discovery without shortcuts | the switch z_0 had its own cardinality, a non-uniform marginal and a fixed position | every variable has V values with an exactly uniform marginal; the switch is pairwise independent of every variable; its location is a hidden latent per context; held-out locations; position-only baseline | B1 |
| 2 | exhaustive discovery validation | T7 checked the designated switch at η → 0 | all singles and all pairs (switch/switch, switch/content, content/content) at η = 0.02 and at η = 1e-10; the pair search is run, not given | B2 |
| 3 | dynamic vs static | RECOMP vs FIXED at equal generation passes | five policies at matched total compute, with gate and measurement calls counted | B3 |
| 4 | revision attribution | DEP-MH vs ALL-MH, precision vs DEP-RANDOM | dependency-guided vs confidence-only is central, with random matched-count, none, full and improved-forward comparators | B4 |
| 5 | distributional validity | group-wise D_LB | exact KL on enumerable worlds, a pair-level cross-group safeguard, π kept distinct from p | B5 |
| 6 | decision consistency | POS-COPY was in Stage 2; ratio unguarded; outcomes two-way | POS-COPY in Stage 1; guarded ratio; PASS / FAIL / INCONCLUSIVE / INCOMPLETE | B6, C4 |
| 7 | research objective | the switch was a designated role | no role parameters anywhere; the structural decision is found from dependence alone | B7 |
| — | F architecture | single-hop gated F | any-order masked transformer; a "graph" is a visible subset | B7 |
| — | criterion margin | 0.5 passes | 0.25 passes (set from the design tests, before any neural result; note in B2) | B2 |

## B. The amendments

### B1. Equalized worlds and what makes discovery identifiable (correction 1)

**World (`e4_eq.EqWorld`).**
- n variables, each with V values and an exactly uniform marginal.
- Per context c, a hidden **configuration** chooses the switch location: p(config | c) = softmax(κ_L · W c / √8).
- The **regime** is r = (Σ switch values) mod R. It selects the partition of the other variables into groups of 3.
- Within each group, a uniform latent generates the members by per-position transforms: copy, shift, bijection or sum,
  with tie probability p_tie = 0.85.
- `mode="static"` is the null: one configuration and one partition, so no value decides the structure.
- Full: n = 13, V = 8, R = 4, κ_L = 2.0. Small: n = 7, V = 3, R = 3, κ_L = 1.5 (2,187 states).
  Distributed small: n = 8 (6,561 states), with the switch split over a pair.
- κ_L was set before any learning so that E[max_L p(L | c)] ≈ 0.5: full 0.47, small 0.54.
  The context alone never reveals the location reliably.

**Removed shortcuts (T13, exact).**

| shortcut | status |
|---|---|
| cardinality | equal for every variable |
| marginal entropy | every marginal is uniform (max deviation 0.0) |
| pairwise dependence with the switch | I(switch; x_j) = 0 for every j and every location (4e-16); a distributed half has 0 MI with every variable and every content pair |
| position | the location moves per context (prior range 0.039–0.120 per position at full size); 3 of 13 full (2 of 7 small) locations never occur in training contexts of the learned components |
| vocabulary mask | one shared vocabulary and head for every position; no per-variable mask |
| role parameters | none: position embeddings are the only per-variable parameters (P4) |

**What makes discovery identifiable when the location changes.** Only the higher-order conditional-independence
structure distinguishes the switch:
- given the switch's value, the rest factorizes into groups of 3;
- no other variable's value has this effect;
- no pairwise or marginal statistic shows it.

A model can locate the switch only by detecting, from the committed values, which hidden variable's value would make
the remaining dependence structure simplest. Three facts make this identifiable.
1. The full state determines the location: MAP accuracy is 0.982 at full size, because only the true switch leaves
   the others in a consistent partition.
2. As variables are committed, the posterior over locations sharpens. 4E's BAYES_CEILING measures this exactly at
   k = 0, 2 and 4 committed variables.
3. The location's effect is position-invariant: the same test applies at any position.

That is why held-out locations can be tested. F is trained on all configurations, because it models p. The learned
gates are trained on training configurations only and evaluated on both.

### B2. Exhaustive discovery validation (correction 2)

**Criterion (v2 §7).** ΔC(S | s) = C(H∖S | s) − E_{x_S ~ p(· | s)} C(H∖S | s, x_S).
- C is the number of passes that set-level greedy needs: add k to the pass if I(x_k; x_A | s) ≤ η.
- The argmax over singles, then pairs, is chosen. Discovery abstains when max ΔC ≤ MARGIN.

**The pairwise pass count (v2 T7) fails once marginals are equalized.** The switch's dependence is third-order, so
pairwise greedy cannot see it. The set-level greedy above replaces it. The failure is on record in
`e4_design_tests.json`.

**T7b (`e4_amend_tests.json`, exact, all ok).**

| case | η = 1e-10 | η = 0.02 (proposed) |
|---|---|---|
| fixed location, every L = 0…6: chosen | the switch, 7 of 7 | the switch, 7 of 7 |
| ΔC of the switch | 1.44 | 0.51 |
| best mixed switch/content pair | 1.0 | 0.28 |
| best content pair | 0 | 0 |
| one-step score dC1, top | the switch at every L | the switch at every L |
| static null (no commits, 3 commits) | abstains (max 0) | abstains (max 0) |
| distributed pair (3 placements) | chosen ∈ true pair; after committing it, the partner is rediscovered for every value; pair search argmax = the true pair | same |
| hidden location, empty state | chosen = prior argmax 60%, abstains 17% | — |
| hidden location, after 2 commits | the true switch 25% | — |

- **MARGIN = 0.25.** v2 used 0.5. At η = 0.02, the switch's ΔC is 0.51, at the old margin's edge.
  0.25 was set from this exact table. Neural measurement and gates were not yet in use.
  The best non-switch candidate (the mixed pair, 0.28) is also above 0.25, but the argmax is unaffected.
- **Distributed switch.** The criterion credits one half, because committing it leaves the rest containing its
  partner. It does not credit the pair at once. The original T7b expectation (pair chosen directly) was wrong and is
  kept in the test note. Validation is therefore sequential: choose a half, commit it, rediscover the partner, and run
  the pair-search argmax. This sequential procedure is the search fallback, and it is what is validated; the true pair
  is never supplied.
- **Hidden-location rows are characterizations, not rules.** When the location is uncertain, the exact criterion
  chooses where the posterior points. This is why 4E scores against the Bayes ceiling (§C4), not against 100%.

### B3. Dynamic vs static organization at matched compute (correction 3)

**Policies (`e4_core`).**

| policy | organization | calls per pass |
|---|---|---|
| FIXED_BEST | one fixed order, local search on held-in validation NLL | F |
| CTX_BEST / CTX_LEARNED | one order per context: the gate is called once, on the empty state | F (+1 gate call in total) |
| RANDOM | random fixed order per context | F |
| ORACLE_ROLE (switch-first) | knows the realized location and commits it first; uses F's conditionals | F |
| DYN_LEARNED | order recomputed from the generated state at every pass | F + gate |
| MEAS_REF | order from measured dC1 and set-level greedy (MC chains) | not cost-matched; reference only |
| SEQ | one variable per pass | the ceiling: n passes |

- **Matched compute.** γ = gate FLOPs / F FLOPs per row, measured from the models (0.378 in the smoke runs). A dynamic
  policy with P passes is compared to static policies with P_s = ⌈P (1 + γ)⌉ passes, which counts every gate call.
  **Superseded (§B10.2):** the dynamic scheduler makes P − 1 gate calls, and the context-only gate makes one.
  Budgets now come from the counted calls, and matched passes and matched FLOPs are both reported.
- **static\*** is the best static policy on held-in validation (chosen from FIXED_BEST, CTX_LEARNED and RANDOM before
  evaluation).
- **Balanced passes.** Adaptive policies commit exactly ⌈|H| / passes left⌉ per pass (`take_balanced`), so none can
  gain or lose by using fewer passes than its budget.

**T10 (exact, small hidden world, exact measurement, cost not counted; mean KL(p ‖ q) over 6 contexts).**

| passes | FIXED_BEST | CTX_BEST | RANDOM | ORACLE_ROLE | DYN (η = 0.02) | DYN without the structural score |
|---|---|---|---|---|---|---|
| 2 | 0.501 | 0.414 | 0.589 | 0.068 (uses 4) | 0.413 | 0.443 |
| 3 | 0.233 | 0.187 | 0.298 | — | 0.162 | 0.183 |
| 4 | 0.144 | 0.104 | 0.221 | — | 0.074 | 0.100 |

- At equal passes, dynamic beats the best static by 0.03 nats at 4 passes and 0.025 at 3.
- The structural score accounts for this gain: without it, dynamic is no better than CTX_BEST.
- At γ = 1 (a measurement as costly as an F pass), dynamic at 2 passes (0.413) loses to static at 4 (0.103).
  **Whether dynamic organization pays therefore depends on the gate being cheap.** The learned gate's γ ≈ 0.38 is
  what Stage 1 tests.

### B4. Revision attribution (correction 4)

**Revisers.**
- Single-site MH with state-dependent site selection. Each kernel is in detailed balance with π = q_SEQ, F's own
  joint (§B5).
- Selection weights:

  | reviser | site weight |
  |---|---|
  | UNIFORM | constant (the random matched-count reviser) |
  | CONF | 1 − max F(· \| x_−i) (uncertainty only). **Superseded (§B10.3):** the code implemented 1 − F(x_i \| x_−i), the committed value's improbability; T11's "CONF" column is that rule, now named IMPROB |
  | DEP | d_i(x) = KL(F(· \| x_−i) ‖ F(· \| x_before(i))): how much the rest of the state changed site i's conditional (dependency only; independent of x_i, which keeps the kernel reversible) |
  | DEPCONF | DEP × CONF |

- Comparators: none (0 steps), full (UNIFORM at 16 ≥ 2n steps), improved forward ordering (SEQ, and DYN at 3 passes),
  and a matched-cost UNIFORM.
- `revision_cost` = 1 + n + {0, n, 2n, 2n} F-pass equivalents per step for UNIFORM, CONF, DEP and DEPCONF.

**T11 (exact; KL(q_t ‖ p) after t steps from a 2-pass start at 0.535).**

| reviser | t = 1 | 2 | 4 | 8 | cost per step |
|---|---|---|---|---|---|
| UNIFORM | 0.247 | 0.143 | 0.062 | 0.018 | 8 |
| CONF | 0.297 | 0.189 | 0.093 | 0.032 | 15 |
| DEP | 0.240 | 0.137 | 0.059 | 0.018 | 22 |
| DEPCONF | 0.280 | 0.171 | 0.079 | 0.025 | 22 |

- At matched steps: DEP > UNIFORM > DEPCONF > CONF. Confidence-only selection is worse than random; dependency
  selection is slightly better than random (0.003 nats at 4 steps, range 0.001–0.005).
- **This separates the two benefits:** finding *uncertain* sites does not help, while finding sites whose conditional
  *depends on what changed* does.
- At matched cost, UNIFORM (more steps) and SEQ forward generation (KL to π = 0) dominate DEP.
- With an incoherent F, KL to p floors at KL(p ‖ π) ≈ 0.196 for every reviser. DEP is best at matched steps.
- Stage 1 makes **DEP vs CONF** the central comparison and reports the cost comparisons beside it (§C4).

### B5. Distributional validity (correction 5)

- **Exact KL on enumerable worlds.** In the small worlds, every policy's q is computed over all 2,187 states by
  teacher forcing. It must sum to 1 (P1: ± 2e-7). 4C's small-world rule and 4D use exact KL.
- **MC estimator validated against exact.** T12: forward KL by MC on p-samples is within about 1.5 SE of exact.
  `e4_run` repeats this check in every small-world run (`mc_vs_exact`).
- **The group-wise D_LB alone is not evidence.** It is only a lower bound. In T12's adversarial world, the groups are
  individually exact but coupled across groups: exact KL 0.298, group-wise D_LB = 0. **The pair-level cross-group
  bound detects the coupling (0.174).** Both bounds are reported as safeguards. No rule rests on them; full-size rules
  use the unbiased MC forward KL.
- **π is not p.** The revisers target π = q_SEQ, the learned model's coherent joint. p is the simulator. 4D reports
  both KL(q_t ‖ p) and KL(q_t ‖ π). The gap KL(π ‖ p) is F's own error, and no reviser can remove it (T11,
  incoherent F).

### B6. Decision semantics (correction 6)

- **POS-COPY moved into Stage 1.** 4B's "beyond copies" rule compares POS-BIJ with POS-COPY. Its G-EQ control is
  valid only if G-EQ succeeds on POS-COPY. Stage 1 therefore runs POS-COPY-H, and Stage 1 no longer depends on
  Stage 2.
- **Guarded ratio.** ρ_4C = [KL(DYN) − KL(SEQ)] / [KL(static\*) − KL(SEQ)], with a paired bootstrap over contexts.
  The ratio is ruled only when the denominator's bootstrap CI lower bound is ≥ 0.05 nats. Otherwise the criterion is
  INCONCLUSIVE, with the reason recorded:
  - denominator ≤ 0: static\* already matches the sequential ceiling;
  - denominator unresolved: its CI reaches below 0.05.
- **Outcomes.** Each criterion has a threshold τ; some also require CI separation.
  - **PASS:** the estimate is on the passing side of τ, and, where required, the CI clears the bound.
  - **FAIL:** the CI lies entirely on the failing side (resolved).
  - **INCONCLUSIVE:** anything else.
  - **INCOMPLETE:**
    - a required file is missing or unreadable;
    - the run is a smoke run or did not complete;
    - any non-finite value;
    - the pipeline tests are not all_ok;
    - F is inadequate in a world the rule uses: KL(p ‖ q_SEQ) > 0.25 · TC_p, with TC_p = E_p log p + n log V.
- **Combining.** Within a rule, across criteria and seeds, the worst outcome wins: INCOMPLETE > FAIL > INCONCLUSIVE >
  PASS. A rule passes only if every criterion passes at both seeds.
- **Controls.**
  - A positive control that does not PASS makes its rule INCONCLUSIVE, not FAIL: the 4B SUP gate, and 4B's G-EQ on
    POS-COPY.
  - A negative (null) control that shows a resolved effect makes its rule FAIL: STATIC-BIJ shows a construction leak.
- All outcomes are tested on synthetic inputs (P6).

### B7. Research objective and the role-free implementation (correction 7)

**Central hypothesis.** A model can:
- learn which decisions organize generation;
- discover dependencies as those decisions develop;
- generate independent concepts in parallel;
- selectively revise the decisions affected.

**No designated roles.**
- F (`FullNet`) is an any-order masked transformer: shared value embedding (V + mask), shared output head, and a
  learned position embedding as the only per-variable parameter.
- The gates have the same form, plus a position-pair bias.
- P4 checks this:
  - the only per-variable parameters are `tok.pos`, `gate.tok.pos` and `gate.pb`;
  - permuting the variables together with their position parameters permutes F's outputs exactly (error 4e-7).
- **Gate targets** come from measured quantities: removal utility for 4A/4B, dC1 and pair information for
  generation. No target uses the configuration label.
- **The label is used only for scoring** and by the Bayes ceiling and ORACLE_ROLE references. None of these is a
  learned component.

**F architecture change.** v2's single-hop gated F is replaced. A "source graph" is now a visible subset: conditioning
F on the variables a gate selects. This measures dependence through F's own conditionals, with no gated attention
path, so no shortcut depends on the gating mechanism.

### B8. F adequacy probe (P0; `e4_f_probe.py`)

- The probe trains only F: 16,000 steps, batch 512, cosine schedule to 0.05 of the learning rate, checkpoints every
  2,000 steps. It computes no gate, schedule, revision or discovery quantity, so no Stage 1 rule was observed.
- Adequacy ratio = KL(p ‖ q_SEQ) / TC_p:
  - small world: exact over 16 contexts;
  - full world: MC over 2,048 p-samples.

| steps | small world ratio | full world ratio (KL ± SE, nats) |
|---|---|---|
| 2,000 | 0.413 | 0.793 (6.24 ± 0.08) |
| 4,000 | 0.247 | 0.706 (5.56 ± 0.08) |
| 6,000 | 0.175 | 0.687 (5.41 ± 0.08) |
| 8,000 | 0.143 | 0.663 (5.23 ± 0.07) |
| 10,000 | 0.109 | — |
| 12,000 | 0.091 | 0.627 (4.94 ± 0.07) |
| 14,000 | 0.075 | 0.620 (4.88 ± 0.07) |
| 16,000 | **0.069** | **0.613 (4.83 ± 0.07)** |

- **Small world:** F is adequate after 4,000 steps, and at 0.069 after 16,000.
- **Full world:** 0.613 after 16,000 steps, against the 0.25 prerequisite. The gain over the last 8,000 steps was only
  0.05. **With this F, every full-size Stage 1 rule would be INCOMPLETE.** The threshold has not been changed.
  Options are in §E.
- About 39% of the full world's total correlation is captured (1 − 0.613). The unmodelled part is plausibly the
  mixture over hidden locations, the higher-order structure the study is about. A 64-wide, 3-layer F appears too
  small to represent it at n = 13, V = 8.

### B9. Pipeline tests (`e4_pipeline_tests.py`, CPU)

| test | checks | result |
|---|---|---|
| P1 | teacher-forced exact q sums to 1 for Seq, Fixed, Random, Scored (static and dynamic), Oracle mixture and Measured, with a neural F; the measured score is invariant to batch order and to hidden values; the keyed sampler is unbiased | all sums 1 ± 2e-7; invariance error 0; sampler frequencies within 0.001 |
| P2 | sampler frequencies equal the teacher-forced q over the grid (χ²) | χ² 2,076 on 2,185 df (z = −1.65) |
| P3 | single-site MH kernels from the neural F: detailed balance and stationarity w.r.t. q_SEQ, all four kinds | ≤ 5e-20 and ≤ 2e-18 |
| P4 | role-freeness and permutation equivariance | ok (§B7) |
| P5 | smoke runs of all five Stage 1 worlds; the approval guard refuses a full run | all complete, 0 non-finite values, 127–214 s each; refusal ok |
| P6 | decision rules on synthetic inputs: PASS, FAIL, INCONCLUSIVE, INCOMPLETE, ratio guard, controls, precedence | 12 of 12 cases as specified |

**Two bugs found by P1 and fixed before any run.**
1. **The measured reference's q did not normalize (sum 0.988).** Its MC chains drew from one shared generator, so a
   row's schedule depended on its position in the batch, not only on its committed values. Eq. (2) needs the
   schedule to be a deterministic function of the committed state.
   - Fix: every MC draw uses noise keyed by a hash of (context, committed values, chain, candidate)
     (`e4_core.state_key`).
   - P1 now checks batch-permutation and hidden-value invariance directly.
2. **The first keyed sampler was biased.** torch's `>>` on int64 is an arithmetic shift, so the hash's last step
   cleared the sign bit and every uniform fell in [0, 0.5). P1's frequency check caught this (0.4 / 0.6 / 0.0 against
   0.2 / 0.5 / 0.3). It was fixed with a logical shift.

Two earlier fixes, from before the smoke runs:
- adaptive policies under-used the pass budget (`take_balanced`);
- JSON int64 serialization failed (`count_nonfinite`, `loss.item()`).

### B10. Corrections after the independent code review (before any Stage 1 run)

These were approved in principle with the scientific objectives of 4C, 4D and 4E. All were implemented before any
Stage 1 run; no Stage 1 quantity had been observed.

**1. 4A/4B switch condition.**
- The code evaluated only switch-visible states; §C2 said the switch was hidden. Both conditions are now evaluated
  with the same gates, which are trained on a 50/50 mix (`run_4ab` → `switch_visible`, `switch_hidden`).
- **Primary (ruled): switch visible.** This is v2 §8's specification ("z_0 visible"). The question: once the
  organizing decision has been generated, is the dependence of the remaining variables on the generated ones
  state-dependent and measurable (4A), and can a gate learn it (4B)? Only here is the dependence graph a function of
  the visible state, so "source selection" has a correct answer in the state.
- **Secondary (reported): switch hidden.** Is that dependence detectable before the organizing decision is
  committed? The graph is then a posterior mixture over partitions. This is the question 4E asks directly, so here
  it is reported, not ruled.
- This designation was made before any outcome was observed.

**2. 4C compute matching.**
- Counted calls: DYN_LEARNED makes P F calls and P − 1 gate calls, because the last pass commits the remainder
  without a gate call. CTX_LEARNED makes 1 gate call; FIXED and RANDOM make none.
- **Matched FLOPs (primary, ruled).** Each static policy gets the smallest P_s with P_s + g_s γ ≥ P + (P − 1) γ, where
  g_s is its own gate-call count. Static is never given less compute than dynamic.
- **Matched passes (reported).** P_s = P.
- `realized_cost` records each policy's counted F and gate calls. `static_compute_ge_dyn` checks the FLOP matching
  on the realized counts.
- γ is measured from the models actually used. With the D = 128, L = 4 F it would be about 0.07, against 0.38 with
  D = 64, L = 3.

**3. 4D.**
- Every step 0–16 is recorded. Matched compute uses the **exact** affordable counts at DEP's 4-step budget of 88 F
  passes: UNIFORM 11 steps, not the 8 of the old recorded grid; CONF, SURPRISE and IMPROB 5; DEPCONF 4.
- **Matched steps and matched compute are separate conclusions.** The rule uses matched steps. Matched compute is
  reported and limits the claim: if DEP loses there, the claim is "dependency-guided selection targets revision
  better" and not "revision is the better use of compute".
- **Selection rules now separated.**

  | rule | weight | depends on |
  |---|---|---|
  | CONF | 1 − max_v F(v \| x_−i) | uncertainty only (value-independent) |
  | SURPRISE (new control) | −log F(x_i \| x_−i) | the committed value |
  | IMPROB | 1 − F(x_i \| x_−i) | the committed value (the old "CONF", kept for continuity) |

- **Compatibility.** The kernel's acceptance ratio includes the reverse selection probability Pr(i | x′), so any
  strictly positive weight gives a reversible kernel, value-dependent ones included. P3 confirms detailed balance
  (≤ 5e-20) for all six kinds with the neural F.
- **T11b (exact, coherent F, 6 contexts; KL(q_t ‖ p)).**

  | reviser | 1 step | 4 steps | 5 steps | 11 steps | cost/step |
  |---|---|---|---|---|---|
  | UNIFORM | 0.247 | 0.062 | 0.044 | **0.009** | 8 |
  | CONF | 0.290 | 0.103 | 0.080 | — | 15 |
  | SURPRISE | 0.335 | 0.128 | 0.099 | — | 15 |
  | IMPROB | 0.298 | 0.093 | 0.069 | — | 15 |
  | DEP | 0.240 | **0.059** | 0.042 | — | 22 |
  | DEPCONF | 0.280 | 0.079 | 0.057 | — | 22 |

  - At matched steps, DEP is best. It beats CONF by 0.044, SURPRISE by 0.069 and UNIFORM by 0.003.
  - At matched compute, UNIFORM at 11 steps beats DEP at 4 by 0.050 (0.085 with an incoherent F). The other
    revisers at their affordable counts lose to DEP.
  - IMPROB at 4 steps reproduces T11's "CONF" exactly (0.0928).
- **Rule (NEW, for approval).** The central matched-step rule now also requires DEP to beat SURPRISE.

**4. 4E candidate elimination.**
- Every scorer's argmax is over the same hidden candidates. Two controls are added:
  - **VIS_BAYES:** the exact value-blind optimum, the context prior over those candidates. No procedure that ignores
    the visible values can beat it.
  - **G_GEN_SHUF:** the state gate on the same visibility pattern, with another state's visible values.
- **Rule (NEW, for approval).**
  - At k = 4, STATE beats CTX, POS, VIS_BAYES and SHUF (paired, CI > 0); on held-out locations it beats POS and
    VIS_BAYES.
  - The development criterion is now the **gain over VIS_BAYES from k = 0 to k = 4** (two-sample bootstrap), so
    candidate elimination cannot produce it. Raw accuracy growth is reported only.
- **Bayes ceiling by split.** BAYES_CEILING is the exact posterior over locations with every configuration in the
  prior. It is the right ceiling on both splits, because no scorer is told the split.
  - P7 checks it against brute-force enumeration that conditions on how the visible set was drawn (among non-switch
    positions): maximum deviation 8e-15, argmax agreement 72 of 72.
  - BAYES_SPLIT_KNOWN, with the prior restricted to the row's split, is reported as a reference.

**5. What "held out" means.** Held-out switch locations are held out from **gate training only**. F is trained on
p, so it has seen every location, held-out ones included. A held-out result therefore shows that the *gate*
generalizes to locations it was not trained on. It does not show that the system generalizes to structure the plan
model never saw.

**6. Hard adequacy stop.** `e4_run` computes F adequacy right after training F. If the ratio exceeds 0.25, the run
stops before any downstream stage, writes `complete: false` with the reason, and `e4_decide` returns INCOMPLETE.
Smoke runs record that the stop would have fired and continue.

**7. Abstention margin.** 0.25 is accepted as a **development-calibrated** threshold (§B2). The original 0.5 is
reported beside every abstain rate (`abstain_rate_margin_0.5`) as a sensitivity analysis. It is not ruled.

All earlier verdicts (E1–E3) and all committed test results (T1–T13, P0–P6) are preserved unchanged.

## C. Finalized Stage 1 protocol

### C1. Worlds and seeds

| world | kind | transform | location | role in Stage 1 |
|---|---|---|---|---|
| POS-BIJ-H | full (13 × 8) | bijection | hidden, 3 held-out locations | primary positive: 4A, 4B, 4C, 4E |
| POS-COPY-H | full | copy | hidden | 4B "beyond copies": invariance, and the G-EQ control's validity |
| STATIC-BIJ | full | bijection | one configuration, one partition | null for 4A, 4B, 4C and 4E |
| SMALL-BIJ-H | small (7 × 3) | bijection | hidden, 2 held-out locations | exact 4C (secondary) and 4D (primary) |
| SMALL-STATIC | small | bijection | static | exact null, reported |

- Seeds 40 and 41, so 10 runs.
- Every rule must hold at both seeds; where a rule has a d, at the same d.

**Deferred to Stage 2:**
- full-size 4D;
- POS-SHIFT and POS-SUM;
- the distributed-switch world with neural discovery;
- κ-sweeps.

### C2. Procedure per (world, seed) (`e4_run.py`)

1. **Train F:** 16,000 steps, batch 512, cosine schedule. Then the F-adequacy prerequisite.
2. **4A/4B.** Removal utility at states with a random visible set. **Corrected (§B10.1):** the code evaluated only
   switch-visible states; both conditions are now evaluated, and switch-visible is primary.
   - Measured: MEAS_STATE, MEAS_CTX (mean over 7 other states of the same context), MEAS_SHUF.
   - Gates: G_SRC_STATE, CTX, EQ, POS and SUP.
   - Source loss at d = 1 and 2, with DENSE, EMPTY and ORACLE references; AUROC against the true dependence; both
     split by train and held-out locations.
3. **Generation gates.** Targets are measured dC1 and pair information on training configurations (1,024 states).
   G_GEN_STATE, CTX and POS are trained on them.
4. **4C.**
   - Budgets P_dyn = 3 and 4 at full size (2 and 3 small), with P_s = ⌈P_dyn (1 + γ)⌉.
   - static\* is chosen on validation.
   - Forward KL over 4,096 contexts by MC; exact in small worlds over 64 contexts.
   - MEAS_REF is measured on 256.
5. **4D (small worlds; exact).**
   - Start from the best 2-pass fixed order, then run UNIFORM, CONF, DEP and DEPCONF for 0–16 steps.
   - Measure KL to p and to π, the forward comparators, and matched cost.
6. **4E.**
   - At k = 0, 2 and 4 committed non-switch variables (2,048 states), each gate's top-1 is scored against the true
     switch, against the exact Bayes ceiling, and by split.
   - Also recorded: abstain rate, paired differences, and MEAS_REF on 256 states.
7. **Record** timings and the non-finite count. The result goes to `results/hrc/e4/e4_<world>_s<seed>.json`.

### C3. Fixed settings

- η = 0.02, MARGIN = 0.25, MC chains m = 8, mi = 2.
- Bootstrap over contexts: 2,000 resamples, 95% percentile CIs.
- Keys are fixed in the code. No setting changes after any result.

### C4. Decision rules (`e4_decide.py`; semantics in §B6)

Rules marked **v1/v2** carry earlier thresholds unchanged. Rules marked **NEW** are amendments that need approval
with this protocol.

**4A, measurement (v1/v2).**
- POS-BIJ-H, at some d ∈ {1, 2} and at both seeds:
  - Δ(MEAS_CTX − MEAS_STATE) ≥ 0.5 nats, with CI lower bound > 0;
  - Δ(MEAS_SHUF − MEAS_STATE) ≥ 0.25, with CI lower bound > 0.
- STATIC-BIJ: both |Δ| ≤ 10% of POS-BIJ's.

**4B, learning (v1/v2; "beyond copies" from v2, now in Stage 1).** All at d = 1.
- The SUP positive control has AUROC ≥ 0.9; otherwise 4B is INCONCLUSIVE.
- G_SRC_STATE:
  - AUROC ≥ 0.9;
  - Δ(G_SRC_CTX − G_SRC_STATE) > 0, with CI lower bound > 0;
  - Δ(G_SRC_SHUF − G_SRC_STATE) ≥ 0.25, with CI lower bound > 0.
- STATIC-BIJ: both gate Δs within 10% of POS-BIJ's.
- Beyond copies:
  - |AUROC_BIJ − AUROC_COPY| ≤ 0.05 for G_SRC_STATE;
  - G-EQ's AUROC on POS-BIJ < 0.7, judged only if G-EQ's AUROC on POS-COPY ≥ 0.9 (validity); otherwise
    INCONCLUSIVE.

**4C, dynamic vs static at matched compute.** POS-BIJ-H, P_dyn = 4, P_s = ⌈4 (1 + γ)⌉.
- NEW: KL(static\*) − KL(DYN) > 0, with CI lower bound > 0. static\* is the best static policy on validation.
- NEW: KL(CTX_LEARNED) − KL(DYN) > 0, with CI lower bound > 0. This is the learned context-only ordering.
- v2: ρ_4C ≤ 0.5 with CI upper bound < 1. The denominator is now static\*, not FIXED, and the ratio is guarded
  (§B6).
- v1: KL(DYN) ≤ KL(RANDOM) + 0.01.
- v2 null: STATIC-BIJ |KL(static\*) − KL(DYN)| ≤ 10% of POS-BIJ's.
- Reported, not ruled:
  - P_dyn = 3;
  - ORACLE_ROLE (switch-first) and MEAS_REF;
  - passes and costs;
  - the held-out-location split;
  - SMALL-BIJ-H's exact D\* and D_ctx (secondary, exact).

**4D, revision attribution (NEW; SMALL-BIJ-H, exact, at 4 steps).**
- Central: KL(CONF) − KL(DEP) > 0 with CI lower bound > 0. This is dependency-guided vs confidence-only.
- Also required for PASS:
  - KL(UNIFORM) − KL(DEP) > 0 (random matched-count);
  - KL(none) − KL(DEP) > 0.
- Reported beside the rule, and it changes the interpretation: at matched cost, UNIFORM with more steps vs DEP, and
  improved forward ordering (SEQ; DYN at 3 passes; FIXED at 4) vs DEP.
  - If DEP passes the central rule but loses at matched cost, the claim is limited to "dependency detection targets
    revision better than uncertainty". It is not "revision is the better use of compute".
- v2's full-size 4D rules (preservation, precision) move to Stage 2 with full-size 4D.

**4E, discovery (NEW; replaces v2's absolute 90% / 80%).** POS-BIJ-H, at k = 4 committed variables.
- G_GEN_STATE top-1 accuracy ≥ 0.8 × the Bayes ceiling. The location is hidden, so the ceiling is the best any
  procedure can do.
- Paired G_GEN_STATE − G_GEN_CTX > 0 and G_GEN_STATE − G_GEN_POS > 0, each with CI lower bound > 0. These are the
  context-only and position-only baselines.
- On held-out locations: accuracy ≥ 0.8 × the held-out Bayes ceiling, and STATE − POS > 0 with CI lower bound > 0.
- Development: acc(k = 4) − acc(k = 0) > 0 with CI lower bound > 0.
- STATIC-BIJ null: abstain rate at k = 0 ≥ 0.8.

**Stage 1 summary.** The five rule outcomes are reported separately; there is no single combined GO.
- The central hypothesis is supported in Stage 1 if **4C and 4E PASS**: the learned state-dependent organization is
  found and it pays at matched compute. 4A and 4B are prerequisites for interpreting these.
- **4D PASS** supports selective revision by dependency.

### C5. Failure conditions

| finding | conclusion |
|---|---|
| F inadequate at full size (ratio > 0.25) | every full-size rule is INCOMPLETE; no claim about learning (the current expectation, §B8) |
| STATIC-BIJ shows a resolved 4A, 4B or 4C effect | construction leak: the rule FAILs, and the world is re-examined before any other reading |
| 4A FAIL | F's conditionals do not carry state-dependent dependence; 4B–4E are uninterpretable |
| 4B passes on COPY but degrades on BIJ, or G-EQ passes on BIJ | the gate learns value equality, not dependence |
| 4C FAIL against static\* or CTX_LEARNED | state-dependent organization does not buy parallel generation at matched compute |
| 4C ρ > 0.5 (resolved) | the gain is too small a share of the static excess |
| 4D central FAIL | dependency-guided selection does not beat confidence-only selection |
| 4E FAIL on held-out locations but PASS on training locations | the structural decision is memorized by position, not discovered |
| 4E development FAIL | discovery does not improve as decisions develop |

### C6. Runtime estimate (CPU, 3 threads per run, at most 2 runs at a time)

**Inputs.**
- F training: from the F probes, which ran 2 at a time at 3 threads each.
  - full-size F: 0.24 s/step, so 16,000 steps ≈ 65 min;
  - small F: 0.18 s/step, so ≈ 49 min.
- Other stages: full-size primitives timed at 3 threads with untrained weights (cost does not depend on the weights).
  - measured dC1: 0.67 s per state (m = 8, mi = 2);
  - teacher-forced scoring of 4,096 contexts: 2–4 s per policy;
  - removal utility: 0.3 s per 256 states;
  - pair information: 1.6 s per 64 states.
- Small-world exact 4C and 4D: from the P5 smoke runs (3 contexts), scaled to 64 contexts.
- Smoke runs themselves (P5, 2 threads, reduced sizes): 127–214 s per world, all complete, 0 non-finite values.
  They are overhead-dominated and are not used for scaling.

**Per run, in minutes.**

| stage | full world | small world |
|---|---|---|
| F (16,000 steps) | 65 | 49 |
| 4A/4B (measurement on 8 × 1,024 states; 5 gates × 2,000 steps) | 10 | 5 |
| generation targets (dC1 on 1,024 states) + 3 gates | 15 | 5 |
| 4C (fixed-order search for about 6 budgets; 6 policies × 2 budgets; MEAS_REF, with dC1 per pass, on 256) | 30 | 35 (exact, 64 contexts) |
| 4D (exact, 64 contexts) | — | 8 |
| 4E (MEAS_REF dC1 on 3 × 256) | 9 | 3 |
| **total** | **about 2.2 h** | **about 1.7 h** |

**Stage 1 total.**
- Runs: 6 full (POS-BIJ-H, POS-COPY-H, STATIC-BIJ × 2 seeds) and 4 small, about 20 CPU run-hours.
- **Wall time: about 10–11 h** at 2 concurrent runs of 3 threads. **About 7 h** at 3 concurrent (9 threads), if the
  shared machine has room.
- Uncertainty is about ±30%. The timings were taken while other processes shared the CPU.
- 0 GPU-hours.
- With option E1(a) (a larger F), F training would roughly double, adding about 1 h per full run.

## D. Transfer to the video generator (proposal; not designed)

**What would transfer if Stage 1 passes.** A cheap learned gate that reads the partially generated state and decides
which latent decisions to commit next, together and in parallel. It is trained on measured dependence from the plan
model's own conditionals, not on labels.

**Proposal, in three steps, each needing approval.**
1. **Measure before building (CPU or a small GPU slice).**
   - On cached video concept latents, compute removal utility and the one-step score dC1 with the existing concept
     plan model: which latent's commitment most reduces the remainder's parallel-commit penalty.
   - The test: does the ranking vary with the generated state (as 4A)? If it does not, a fixed order suffices for
     video, and nothing more is built.
   - The GD audit (§3c) adds a constraint: the D1 decoder ignores the fine arrangement. The measured decision must
     change which codes appear, not only their arrangement.
2. **Distill into a gate.**
   - Train a small gate (γ ≤ 0.4 of the plan model) on those measured targets, as in E3 3b U, the mechanism that
     passed.
   - Use it to schedule the plan model's parallel commits: P passes instead of sequential.
   - Compare to the best fixed schedule at matched FLOPs (as 4C), by held-out generation NLL of the plan model.
3. **Only then touch video quality.**
   - Decode both schedules' latents with the frozen decoder, on a non-sealed evaluation split, with the existing
     video metrics.
   - Revision (as 4D) is added only if 4D passes and the matched-cost comparison favors it.

## E. Requests for review

1. **Full-size F adequacy (needs a decision before Stage 1).** The full-world F ends at 0.613 after 16,000 steps
   (0.663 at 8,000), against a 0.25 requirement. Options:
   - (a) approve a larger F for the full worlds (for example D = 128, L = 4), re-probed CPU-only before Stage 1.
     This is an architecture change, not a threshold change;
   - (b) keep F as it is, accept that the full-size rules will likely be INCOMPLETE, and read only the small-world
     rules (exact 4C, 4D);
   - (c) shrink the full world (for example n = 10, V = 6).
   No option is taken without approval. Thresholds stay as written.
2. **Approve the NEW rules in §C4** (4C static\* and CTX comparisons, guarded ratio; 4D attribution; 4E relative to the
   Bayes ceiling) and MARGIN = 0.25.
3. **Approve Stage 1 execution**: 10 CPU runs, no GPU, no sealed pools.

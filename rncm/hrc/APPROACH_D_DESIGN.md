# Approach D for SD-HRC: design

Status (updated 2027-01-01): approved 2027-01-01 (option A; cap 2.20 union GPU-h after run 1); **D1 complete, reading
R2** (A PASS, C1 PASS, C2 FAIL); D3 not run. See §9 and `APPROACH_D_POSTMORTEM.md`. Original status at writing: "design
(2026-12-31), branch `sd-approach-d`. Not approved, not launched."
Companion documents:
- `APPROACH_D_PREREGISTRATION.md` (hypotheses, rules, budget)
- `APPROACH_D_IMPLEMENTATION_PLAN.md` (files, tests, runtime)
- `PROTOCOL_HRC.md` §16

## 1. What Approach D must establish, and what it cannot

**Central question.** Can the model keep and use useful predictive structure among its latent concepts through a
sparse set of dependencies, without every concept communicating with every other, and does that matter for the
videos it generates?

There are three separate claims, each with its own evidence and its own failure:

| claim | statement | evidence | what it cannot show |
|---|---|---|---|
| **A: structural** | after identical fine-tuning, a model restricted to the measured sparse graph predicts plans better than the same model restricted to a matched random graph | RM-CE on held-out contexts; MEAS versus the matched random controls | anything about videos |
| **B: adaptive** | starting from the measured graph, learned gates under a density constraint change the graph and do better than keeping it frozen, without collapsing | ADAPT versus MEAS: RM-CE, density, graph change | whether adaptation finds "true" structure (no ground truth in this domain) |
| **C: generative** | sampling videos with the selective graph preserves the dense model's quality (C1), and structure matters for generation: measured beats random and empty (C2) | LEGAL, VREF, trajectory error, coverage, identity on fresh samples; self-decoding and **cross-decoding** | C2 cannot be claimed from RM-CE alone |

**A prior warning, from S1 (§14.7).** The empty-graph arm generated videos as legal as the dense arm (LEGAL 0.455 /
0.465 against 0.470 / 0.464). In this domain the plan's internal dependencies may not matter for generation, whatever
their predictive value. D is designed so that this outcome is **detectable and reportable** ("predictive structure
without generative benefit", PREREGISTRATION §6.4), not hidden behind RM-CE.

## 2. Evidence the design rests on

1. **D0 (§15.4).** The measured top-k graphs beat uniform random graphs of the same size at 5–40% density on both
   seeds. At 20%: retention 0.79 / 0.93 against 0.53 / 0.52; Δ +2.9 / +5.2 nats. Untrained (masking only), evaluated on
   dev2 256..1279.
2. **S1's collapse (§14.7).** Learned hard-concrete gates with a per-edge price λ = 0.02 reached 0 density within 200
   steps. D0 shows the value exists. The likely mechanism is a per-edge price on *redundant* value: each edge's
   individual value is below λ, because other edges cover for it.
3. **Block structure of the measured graphs** (computed 2026-12-31 from D0's stored graphs):

   | graph (ρ = 0.20, 110 edges) | z¹→z¹ | z¹→z² | z²→z¹ | z²→z² | reciprocity |
   |---|---|---|---|---|---|
   | measured s40 | 24 | 18 | 8 | 60 | 0.47 |
   | uniform random s40 (r = 0) | 6 | 27 | 22 | 55 | 0.31 |
   | measured s41 | 50 | 2 | 0 | 58 | 0.87 |
   | uniform random s41 (r = 0) | 10 | 22 | 30 | 48 | 0.22 |

   The measured graphs are **mostly within-level**: 84 of 110 edges at s40 and 108 of 110 at s41. The uniform random
   control therefore differs from the measured graph in *which level blocks* are connected, not only in *which pairs*.
   D0 cannot separate the two, so a block-matched control is needed (§4.2).
4. **D0b pilot (EXPLORATORY, CPU, untrained; dev2 256..511).**

   *Written after the preregistration commit 13ba8b2, which fixed the arm set (RANDB as the primary control) and
   every threshold. Nothing in the preregistration was changed in response to this result.*

   The pilot used the untrained SDd checkpoints at ρ = 0.20 (110 of 552 edges), with S1's RM-CE masks, on 256 contexts
   never used for discovery or D0. Each random family has three draws at exactly the same edge count.
   - **block:** matches the measured graph's edge count in each level-block (z1→z1, z1→z2, z2→z1, z2→z2).
   - **degree:** directed edge swaps that keep every node's in- and out-degree.
   - **uniform:** D0's random graphs.

   | seed | dense | measured | block (3 draws) | degree (3 draws) | uniform (3 draws) | empty |
   |---|---|---|---|---|---|---|
   | 40 | 15.74 | 18.40 | 20.09 / 19.92 / 19.98 | 20.87 / 20.75 / 21.00 | 20.88 / 21.12 / 21.63 | 27.46 |
   | 41 | 19.51 | 20.39 | 22.55 / 22.87 / 22.85 | 24.57 / 25.33 / 24.89 | 25.21 / 25.55 / 25.32 | 31.57 |

   RM-CE in nats per context; lower is better.

   | seed | Δ uniform − measured | Δ degree − measured | Δ block − measured | retention: measured / block / degree / uniform |
   |---|---|---|---|---|
   | 40 | +2.82 [2.47, 3.17] | +2.48 [2.25, 2.70] | **+1.60 [1.34, 1.88]** | 0.77 / 0.64 / 0.56 / 0.53 |
   | 41 | +4.97 [4.58, 5.36] | +4.54 [4.21, 4.85] | **+2.36 [2.04, 2.68]** | 0.93 / 0.73 / 0.55 / 0.51 |

   Δ is in nats, with a 95% paired bootstrap CI over contexts.

   Reading:
   - **Reproduction.** The uniform Δ reproduces D0 on fresh contexts (D0 reported +2.9 and +5.2).
   - **Block structure.** Matching the level-block composition closes about 43% (s40) and 52% (s41) of the
     measured-versus-uniform gap. Roughly half of D0's advantage is "mostly within-level edges", which a random graph
     gets for free once the block counts are matched.
   - **Edge identity.** The other half is which edges inside each block are kept. Block-matched random graphs remain
     1.6 and 2.4 nats worse, and all three draws lie well above the measured graph on both seeds.
   - **Degree.** Preserving node degrees explains little, about 10%. Which concepts have many inputs is not the
     main story.
   - **Consequence for A-PASS.** The untrained block gap (+1.60, +2.36) is above the preregistered A-PASS threshold
     (≥ 1.0 with CI lower bound > 0) at both seeds, but s40 has a margin of only about 0.6 nats. RM-CE training
     could narrow it: each graph's plan prior adapts to its own edges. It could also widen it. A-PASS is not
     assured. Thresholds are unchanged.
   - **Interpretation.** The claim Approach D can make, if A passes, is that the measured graph's specific edges
     carry dependence beyond level-block composition. The pilot does not support any claim about cross-level
     ("hierarchical") structure.

   Outputs: `rncm/results/hrc/sd_s1/d0b/d0b_s40.json`, `d0b_s41.json`; script `rncm/hrc/hrc_sd_d0b.py`.

5. **Trunk sharing** (code): the gated plan forward and the video decoder share one transformer. Any graph-specific
   fine-tune changes the decoder too. Section 4.4 controls for this.
6. **Power** (from S1's per-video scores): paired LEGAL and VREF differences between two arms have SD 0.44–0.54 per
   context and sample. With 768 contexts × 3 independent samples, the CI half-width of an arm difference is about
   ±0.022. Generation effects below about 0.025 are not detectable. S1's arm differences were 0.00–0.03.

## 3. Model

- **Model.** `hrc_sd.SDGen` is unchanged. The gated, relay-free, single-hop plan forward: concept query j reads slot
  i's value token with bias log g_ij. The video path (`forward_hrc`) is dense and unchanged.
- **Initialization.** Every arm starts from **SDd_s<seed>** (`runs/hrc/gen_SDd_s<seed>/gen.pt`), the model on which the
  graph was measured.
  - So MEAS starts *aligned* with its graph, and the random controls must re-route. This favours MEAS at step 0,
    which is exactly what D0 measured.
  - D asks whether the advantage **survives** identical adaptation. If the random graph catches up after training,
    the measured structure was a property of the initialization, not a requirement of the task. That result is
    reported as a failure of A.
- **Frozen concept encoder.** `post.*` holds the posterior queries, blocks, code heads h1 and h2, and the z¹ embedding:
  this *is* the concept codebook (which code each slot takes for a given video). It is frozen (`requires_grad=False`,
  out of the optimizer; no buffers, no dropout). Consequences:
  1. z* is a fixed function of (c, v), the same for every arm, so RM-CE is computed on identical targets;
  2. concepts cannot re-organize to suit whatever graph they are given (the co-adaptation risk raised on 2026-12-31);
  3. any arm's plan is meaningful to any arm's decoder, which makes cross-decoding possible.
- **Trainable.** The trunk, the plan-side embeddings and heads (`z_emb`, `z_pos`, `z_type`, `z_head`), the
  context projection, and the video embeddings and heads. The video tokenizer is frozen and in eval mode (verified:
  `encode` runs with `update=False`).

## 4. Stages

### 4.1 D1: fixed measured graph (primary ρ = 0.20)

- MEAS = D0's `measured_0.20` of the same seed: the top 110 edges by context-mean I on discovery contexts 0..255.
- 1,000 fine-tuning steps with the objective of §5.

### 4.2 D2: matched controls (same budget, same everything except the graph)

| arm | graph | question |
|---|---|---|
| RANDB | **block-matched random**: MEAS's exact edge count in each level block, uniform within blocks (seed 66_000 + 1000·si) | does the specific *pair* structure matter beyond which level blocks connect? (primary structural control) |
| RANDU | uniform random, D0's `random_0.20_0` | does the D0 result survive training? (included only per §4.5) |
| DENSE | every edge | the ceiling at the same training |
| EMPTY | no edge | does any structure matter, for plans and for videos? |

Identical across arms:
- initialization (the same state dict; only the `fixed_graph` buffer differs);
- frozen encoder and codebook;
- data stream (`simcoupled.Source(1000·seed + 700)`), batch composition and role assignment, RM masks (random draws
  made before and independently of the graph);
- optimizer, learning rate and schedule;
- steps (1,000);
- evaluation contexts and keys.
Test `sd_d_identical_budget_cpu` enforces this.

### 4.3 D3: adaptive gates (only if A passes at both seeds)

- **Arm.** ADAPT: `SDGen` in learned mode, initialized from SDd with gate logits b_ij = +3 on MEAS edges and −3
  elsewhere.
  - At b = ±3, hard-concrete P(open) is about 0.99 / 0.02, so the initial density is about 0.20. The GateNet context
    term starts at w = 0.
  - Edges can be added, because the logit of a closed edge keeps a gradient through hard-concrete noise, and removed.
- **Density constraint, not a price.**
  - Lagrangian equality: L + μ · (ρ̂ − 0.20), where ρ̂ is the expected open fraction (hard-concrete P(open)).
  - Dual ascent: μ ← μ + η_μ (ρ̂ − 0.20), with η_μ = 0.05 per step, μ unconstrained in sign.
  - This removes S1's failure mode: no per-edge price can drive every gate shut, because closing edges below 20% makes
    μ negative, which *rewards* opening.
- **Budget.** 1,000 steps. The same data, schedule and initialization as MEAS. The gate group's LR is 3e-3, as S1.
- **Comparison.** ADAPT versus MEAS (frozen) at the same density target.

### 4.4 Cross-decoding: separating plan structure from decoder drift

- Because the trunk is shared (F7), an arm can generate better videos because its *decoder* drifted, not because its
  *plans* are better.
- Control: every arm's plans (identical plan keys) are also realized by the **common decoder** (the untouched SDd of
  the same seed, with its own dense video path). The encoder is frozen, so code semantics are shared.
- Reading:
  - a generation difference present under both self-decoding and cross-decoding is a **plan** effect;
  - a difference present only under self-decoding is a **decoder** effect, and is not evidence for C2.

### 4.5 Secondary densities and RANDU

- ρ = 0.10 and 0.40 are **not trained** in the primary budget: each would cost about 0.3 union h for two arms and two
  seeds.
- They are evaluated exploratorily at no GPU cost, by D0-style masking of the trained DENSE arm on CPU (does the
  measured structure persist inside a model trained densely with RM-CE?).
- RANDU is trained only if the approved budget includes it (PREREGISTRATION §8, option B).

## 5. Objective

Notation:
- z* = argmax q(z | c, v), the frozen encoder's codes (24 slots).
- H ⊂ {1..24} the hidden set; V = H^c.
- p_G(z_j | c, z*_V) the gated plan conditional under graph G: concept j reads visible slot i only if G_ij = 1.

**Plan rows (the 14 of 32 rows that were A, B, P in recipe v2):**

  L_plan = E_{|H| ~ U{1..24}, H uniform of that size} [ (24 / |H|) Σ_{j ∈ H} − log p_G(z*_j | c, z*_V) ]

This is exactly the evaluation estimator RM-CE (S1 §14.3), with fresh masks per row. Evaluation uses fixed keyed masks
on held-out contexts. It covers:
- within-level conditionals: H ⊂ z¹ or H ⊂ z², with the rest visible;
- cross-level conditionals in both directions;
- the fully hidden case (|H| = 24: the plan given only the context).
So every edge type in G receives gradient in proportion to its use under random visibility. This is the fix for
training/evaluation mismatch, the user's point A of 2026-12-31.

**Video rows (R, R1, R2, R0, RH; unchanged from SDd's training):** L_video = Σ_r w_r L_ARDM,r(v | c, visible z), with z
*sampled* from the frozen q and the dense video path.

**Total:** L = L_video + w_plan · L_plan, with w_plan = 3.0 (the summed weights of the replaced A, B, P terms). Plus, for
ADAPT only, μ (ρ̂ − ρ*).

**Dropped relative to S1:** the A and B KL rows, the P ARDM rows, the leave-few-out rows, and the L0 price.
- With E frozen, the A and B rows only trained the prior toward q. RM rows train the same conditionals, toward z*.
- **The ELBO is no longer the plan objective.** The likelihood bound is still reported (via `hrc_lik`), but it is not
  a D claim.

**RM-CE-training confounds, identified in advance:**
1. **argmax versus samples.** The prior is trained on z*, but the decoder is trained on q samples. The mismatch is
   small where q is peaked. The sample-versus-argmax agreement is logged at every validation and reported.
2. **Training on the metric.** All arms are trained on the same metric, so RM-CE comparisons among arms are fair. RM-CE
   improvement is, however, the most likely *and least informative* outcome. That is why C is separate.
3. **Mask distribution versus generation schedule.** The f22 sampler uses particular visibility patterns: z¹ in two
   passes, then z² given z¹. RM covers them but weights them differently from generation. RM-CE can improve while
   the f22-relevant conditionals do not. Readout: the per-|H| RM-CE curve, and the f22-pattern conditional CE.
4. **Plan-versus-video balance.** w_plan = 3.0 keeps S1's balance. Trunk drift is then measured (validation video
   terms on discovery contexts) and controlled (cross-decoding).

## 6. Evaluation (what is measured, where)

- **Contexts:**
  - discovery 0..255: graphs, training validation;
  - D0b 256..511;
  - secondary evaluation 256..1279 (D0's);
  - **primary 1280..2047** (768 contexts), never used for graph selection, D0 or D0b.
- **Plan prediction:** RM-CE per context (8 S1 masks), against DENSE, EMPTY and the matched controls; 2,000-draw paired
  bootstrap CIs.
- **Representation:**
  - the encoder hash and z* agreement;
  - DENSE's post-training dependence map against MEAS (Jaccard of the top 110; I-mass share);
  - for ADAPT: density (mean and SD over contexts), Jaccard with MEAS, edges added and removed, and whether added
    edges are high-I in DENSE.
- **Video generation** (f22 schedule: 4 plan + 4 realization passes, identical for every arm):
  - 3 independent (plan, realization) keys per context on 768 contexts;
  - LEGAL, VREF, determined-frame trajectory error (DET_px), distance to the nearest valid future (VREF_dist),
    identity consistency (IDN);
  - COV / ceiling: 128 contexts × 16 plans;
  - realization consistency: a second realization of plan key 1;
  - cross-decoding: plan key 1 by the common decoder.
- **Compute:**
  - training FLOPs (counted with `hrc_cost.flops` on the D step);
  - inference FLOPs and passes (identical by construction, F12);
  - union runtime (ledger);
  - the exploratory `sd_generate` schedule for sparse graphs (fewer passes are possible in principle; reported with
    its pass count).

## 7. Expected failure modes and how each shows up

| # | failure | signature | design response |
|---|---|---|---|
| 1 | random controls catch up after training (the advantage was the initialization) | MEAS − RANDB Δ shrinks below 1 nat; the per-step validation curves converge | A fails, reported as "structure not required by the task" |
| 2 | the advantage is block structure, not pairs | MEAS beats RANDU but not RANDB | "level-block structure" claim only; the D0b pilot flags this in advance |
| 3 | RM-CE improves, generation does not | A passes; C2 CIs include 0 | "predictive structure without generative benefit" (pre-specified); S4 is the generative test |
| 4 | decoder drift masquerades as plan quality | self-decoding difference without a cross-decoding difference | not counted for C2 |
| 5 | the sparse model damages generation | C1 non-inferiority fails | "sparsity costs quality" |
| 6 | ADAPT oscillates or collapses | density outside [0.10, 0.30] at step 250 | early stop of ADAPT; B fails "constraint not maintained" |
| 7 | ADAPT just re-learns MEAS | Jaccard ≥ 0.9 and RM-CE equal | "adaptation adds nothing" (a valid outcome) |
| 8 | seeds disagree | s41's graph is almost purely within-level; s40's has 26 cross-level edges | every rule requires both seeds; disagreement is reported as such |
| 9 | underpowered generation contrasts | CIs about ±0.022 | effects below about 0.025 are reported as "not detectable", not as "no effect" |
| 10 | argmax/sample mismatch distorts generation | low agreement at validation | reported; if agreement < 0.9, C is labelled "confounded by code mismatch" |
| 11 | dev2 reuse | dev2 has informed earlier choices | primary set 1280..2047 is clean with respect to graph selection and D0, but dev2 is a development set; confirm2 and confirm3 stay sealed and no D result is "confirmatory" in the sealed-set sense |

## 8. Honest assessment

**Feasibility: high.**
- Every component exists: fixed-graph gated plan forward, frozen-encoder loading, the S1 runner's safety pattern,
  the D0 estimator, `hrc_eval` scoring.
- New code: an RM-row step loss, an encoder freeze, block-random graphs, a Lagrangian gate constraint, cross-decoding,
  and the decision logic. That is about the size of the S1 implementation, all testable on CPU.

**What D isolates well.**
- **Claim A.** With a frozen encoder, identical initialization, data, masks, schedule and steps, the *only* difference
  between MEAS and RANDB is which pairs are connected inside each level block. A pass is strong evidence that specific
  measured dependencies carry predictive value that training cannot route around.
- **Claim B.** The density-constrained ADAPT-versus-MEAS comparison is clean, though it is conditional on A.

**What D isolates poorly or not at all.**
- **Claim C.**
  1. S1 already showed the empty graph generates as well as dense in this domain.
  2. The power floor is about 0.025.
  3. The shared trunk makes self-decoding differences ambiguous; cross-decoding mitigates but does not eliminate this.
  The most likely result is A passing and C2 inconclusive or negative.
- **"Hierarchical" structure.** The measured graphs are largely within-level (s41: 2 cross-level edges of 110). A
  pass for A supports "selective dependencies among concepts", not "hierarchical" dependencies. The paper should not
  call it coarse-to-fine structure unless the cross-level blocks carry the advantage, which a block-level ablation
  could test (not in this budget).
- **The paper's central generative claim ("selective dependencies improve generation")** needs a domain where
  dependencies change outcomes. That is S4 (interacting digits), which D does not replace.

**Bottom line.**
- Approach D can establish claim A rigorously and test B fairly.
- For C, it can establish *non-inferiority* (sparse does not hurt) but is unlikely to establish *benefit*.
- Its main value for the paper is showing that the S1 collapse was an optimization failure, and that measured sparse
  structure is real and survives training. That makes S4's generative test credible.

## 9. Post-result note (added 2027-01-01 after D1; §1–§8 unchanged)

- **Outcome:** A PASS (+1.71 / +2.10 nats against RANDB), C1 PASS, C2 FAIL: reading R2. A-SUFFICIENT was not met
  (retention 0.72 / 0.81). D3 was not run.
- **§7 row 10 applies.** The sample-versus-argmax agreement was 0.71 / 0.60, below 0.9, so C is labelled "confounded by
  code mismatch". The analysis code did not apply this label; it is recorded in PREREGISTRATION §10.
- **§7 row 3 occurred as anticipated.** RM-CE improved and generation did not change: "predictive structure without
  generative benefit". §8's expectation that "the most likely result is A passing and C2 inconclusive or negative" was
  borne out. C2's upper CI bounds also exclude a benefit of 0.02 (post hoc).
- **§5, the "14 rows":** the implemented rule gives 15 (PREREGISTRATION §0, clarification 1).
- **What this design did not control,** found in the audit:
  - one block-matched draw per seed, so CIs are over contexts only;
  - RANDB does not match the degree sequence;
  - graph selection used leave-one-out dependence, but evaluation averages random visibility;
  - only a third of open edges carry information at a given mask.
  See `APPROACH_D_POSTMORTEM.md` §3.3.
- **Next direction (proposal only):** `CONTEXT_DEPENDENT_DEPENDENCIES_DESIGN.md`.

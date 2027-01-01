# Learned selective dependence and revision in hierarchical generative representations (SD-HRC)

Written 2026-12-31, after B-opp (PROTOCOL_HRC.md §13.6). **Status: design proposal only.** Nothing in it has been
launched. The only new computation is the CPU dependency map in §1.2. This document replaces the Direction B design
in `PROPOSAL_HRC_NEXT.md` §5.3–§5.6. B-opp's outcome stands: GO_B_learn = false for those checkpoints. Direction A
(the generation objective) is independent of this design and is not part of it.

**The aim is not stronger coupling.** B-opp showed that a coarse edit barely changes the fine plan. The fix is not to
make every concept depend on every other. The model should learn five things:
1. which concepts need one another;
2. which can be developed independently;
3. when a later concept invalidates an earlier one;
4. which dependent concepts must then be regenerated;
5. when the current representation is already sufficient and should stay unchanged.

Dependence is kept only where it pays for itself in prediction, and it is used only when it is needed.

---

## 1. Evidence from existing results

### 1.1 Already established (PROTOCOL_HRC.md §12.11, §13.6)

| finding | value (s40 / s41) | consequence for the design |
|---|---|---|
| fine plan's response to swapping the whole coarse plan | 0.12 / 0.10 nats per slot; 79–81% of fine slots unchanged | coupling is weak *on average*; whether it is selective is §1.2 |
| fine slots unchanged when one coarse slot is edited (same keys) | 88% / 95% | a coarse edit cannot propagate, so revision has nothing to act through |
| coarse-given-fine conditional | equal to the factorized prior (role V never trained) | upward information must be trained; it cannot be read out |
| oracle single-slot coarse edits | help on average (−3 nats), harm 30–34% of the time; edits interact (sum of singles ≠ joint) | dependencies among concepts matter for which edits are safe |
| edited slot expressed in the realized video | encodes back to its own value less often (6.06 vs 6.82 of 8 slots at s40) | video→concept consistency is a usable but noisy signal |
| fine plan consistent with its coarse plan vs a fine plan from another plan | +0.076 LEGAL at s41 (s40 n.s.) | consistency *between dependent concepts* helps generation where it exists |
| slot redundancy | Σ per-slot information > joint information; unique slot contributions ≤ 0.4 nats | redundant copies produce trivial "dependencies" (see §6, F3) |
| strongest equal-budget control | plan-likelihood reranking of 8 whole plans: +0.065 / +0.102 LEGAL, at an identity cost | every revision result must beat it |

### 1.2 Dependency map of the existing generator (new; CPU; `hrc/hrc_depmap.py`)

<!-- DEPMAP -->

---

## 2. Formulation

**Notation:**
- c is the context (320 tokens).
- z = (z¹ ∈ [256]⁸, z² ∈ [256]¹⁶) are the concept slots, indexed S = {1..24}.
- v is the video (340 tokens).
- E is the posterior encoder.
- M is the any-order masked generator.

All conditionals below are M's conditionals with the video hidden: the *plan prior*.

**Dependence.** Slot j *needs* slot i in context c if p(z_j | c, z_O) changes when z_i is revealed or changed. The
quantity that matters is the conditional mutual information:

I_ij(c, O) = I(z_i ; z_j | c, z_O)

It sets the error of sampling i and j in the same pass (a product of marginals) and the error of keeping z_j fixed
after z_i changes.

**What is learned.** A context-dependent directed graph G(c) ∈ {0,1}^{24×24}. G_ij = 1 means "j's conditional reads
i". It is trained so that each edge is open only if it improves the plan prior's log-likelihood by more than a
preregistered price λ, in nats per edge per context. This is a minimum-description-length structure score, the same
logic as BIC / L0 structure learning. Under it, maximal dependence is never optimal: an edge that buys less than λ is
removed.

**The five capabilities, as operational quantities:**

| capability | quantity | used for |
|---|---|---|
| 1. which concepts need one another | open edges of G(c), checked against the model's measured I_ij | regeneration set, schedule |
| 2. which can be developed independently | independent sets of G(c) among undecided slots | parallel generation; fewer passes where independent |
| 3. later information invalidates an earlier concept | Δ_i = log p(ẑ_i \| c, z_{O_i}) − log p(ẑ_i \| c, z_{pa(i)}), the drop in the committed value's log-probability from commit time (O_i = what was decided then) to now (all of i's parents decided) | trigger |
| 4. which dependents to regenerate | ch(i) = {j : G_ij = 1, j decided}, propagated only while regenerated values change | selective regeneration |
| 5. representation sufficient, stay unchanged | no slot with Δ_i > τ_Δ and regret r_i = max_a log p(a \| ·) − log p(ẑ_i \| ·) > τ_r; or (S3) the value head predicts no gain > m | halting (the default action is no-op) |

---

## 3. Architecture (SD-HRC)

The base is the existing M: D = 320, 8 layers, 8 heads, sequence [c 320 | z¹ 8 | z² 16 | v 340] = 684. The posterior
encoder E (d = 160, 2 layers) is unchanged, and so is the 8 + 16 slot layout. Four additions:

**A1. Plan rows with relay-free, single-hop concept attention.** A *plan row* is any training row or inference pass
with the video fully hidden.
- Video hidden states carry no information there, but in E2 they can still *relay* information between concept slots.
  So can context hidden states, which attend to concepts. That would make any graph meaningless.
- In plan rows the attention mask (additive, broadcast over heads, all 8 layers) is:

| query \\ key | context (320) | concepts (24) | video (340) |
|---|---|---|---|
| context | ✓ | ✗ | ✗ |
| concept j | ✓ (hidden state, layer ℓ) | self: hidden state; other slot i: **layer-0 value embedding of slot i**, with bias log g_ij(c) | ✗ |
| video | ✓ | ✓ | ✓ (outputs unused) |

- In the implementation the 340 video positions are left out of plan rows entirely. Nothing in a plan row reads
  them, so this is equivalent to masking them, and a plan pass is 344 query tokens plus 24 value tokens instead of
  684.
- "Single hop": concept j reads other concepts' *values* (their input embeddings, projected by layer ℓ's K and V),
  not their evolving hidden states. G is then exactly the direct dependency graph. A closed edge, or a hidden slot
  (mask embedding), cannot leak information through a third slot.
- A CPU test (§8) checks that perturbing z_i leaves p(z_j | ·) bit-identical when g_ij = 0.
- **Video rows** (video partly or fully visible, or video-reconstruction targets) keep E2's dense attention.
  Realization may use every concept.

**A2. Gate network φ.** About 26 k parameters, which is negligible.
- Gate logits:

  α_ij(c) = w · tanh(W_c · h̄_c + e_i^src + e_j^dst) + b_ij

  where h̄_c is the mean of M's layer-0 context embeddings (stop-gradient into M), W_c is 320 × 64,
  e^src, e^dst ∈ ℝ^{24×64}, w ∈ ℝ⁶⁴ and b ∈ ℝ^{24×24}. The diagonal is fixed open.
- Gates during training are hard-concrete (Louizos et al. 2018):

  g_ij = clip((ζ−γ)·σ((log u − log(1−u) + α_ij)/β) + γ, 0, 1)

  with u ~ U(0,1), β = 2/3, γ = −0.1, ζ = 1.1.
- At evaluation the gates are binary: g_ij = 1[σ(α_ij) > ½], applied as a 0 / −∞ mask.
- At initialization b_ij = +3 (P(open) ≈ 0.99), so every evaluation gate is open and the model starts at the dense
  single-hop network (tested bit for bit). The gate network has its own optimizer group (LR 3·10⁻³, no weight decay).
  Adam's per-step movement is about the learning rate, so at the trunk's LR (1.2·10⁻⁴) a logit could move only about
  0.4 in 3,000 steps and no edge could close.
- *Extension, not in the first experiment:* α also reads the decided slots, α_ij(c, z_dec), so that dependence can
  switch on when a decided value makes it relevant.

**A3. Leave-few-out role L (new plan rows).**
- Video hidden; all concept slots visible except a random subset H with |H| ~ U{1, 2, 3}, drawn from both levels.
- Cross-entropy CE(sg q, M) on H, summed over the hidden slots and averaged over L rows, with weight 1.0. Targets
  are E's posteriors (stop-gradient) and inputs are detached, as in role P.
- The L rows reuse the first 4 videos of the batch and their posterior draws, so there is no extra E pass.
- This trains the full conditionals p(z_i | c, z_{−H}), including coarse-given-fine, which E2 never trained.
- 4 rows per step, added to E2's 32 (+12.5% compute), identical in every arm.

**A4. Value head ψ** (only in experiment S3).
- A 2-layer MLP on the mean of the 24 concept hidden states of a plan pass. It predicts the expected consequence
  score of realizing z, s̄(c, z) = E_v[LEGAL + VREF − 10⁻³·min(VREF_dist, 100)], estimated from 4 fresh realizations
  (B-opp's lesson: one realization is mostly luck).
- Trained offline on the model's own plans and revisions on **training-split contexts**, with stop-gradient into M.

**Tensor shapes per plan pass (batch B):**
- tokens (B, 684);
- gate logits (B, 24, 24);
- concept-row attention bias (B, 1, 24, 344): 320 context columns plus 24 concept columns, broadcast over 8 heads;
- the concept columns' K and V come from the layer-0 concept embeddings, (B, 24, 320) projected per layer.
- Extra cost per pass over E2: one 24 × 24 bias and 24 extra K/V projections per layer, under 1% of FLOPs.

---

## 4. Objective and gradient paths

L = L_E2 + L_L + λ · E_c[ Σ_{i≠j} P(g_ij(c) ≠ 0) ]

- **L_E2** is E2's full recipe, unchanged: roles, shares, free bits, warm-up and corruption. Its plan-row
  concept-prediction terms (R1, R2 and every role with video hidden) are computed with the gated single-hop
  attention. Its video-row terms use dense attention.
- **L_L** is the cross-entropy of the leave-few-out rows, summed over hidden slots, with the same weighting as R2's
  per-slot concept cross-entropy.
- **P(g ≠ 0)** = σ(α − β·log(−γ/ζ)) (the hard-concrete L0 term).
- **λ** is in nats per edge per context. It is preregistered at **λ = 0.02**: an edge must improve the plan prior by
  0.02 nats per context to survive. That is about a fifth of the whole-coarse-plan effect measured in §1.1. No λ
  search is proposed. If density lands outside [2%, 90%], that is reported as a failure mode (§6) and any change
  needs approval.

**Gradient paths:**

| parameter | gradients from | not from |
|---|---|---|
| M trunk | L_E2 (all rows) + L_L | λ-term; value head (S3: stop-gradient) |
| gate net φ | plan-row concept losses (L_E2 plan rows + L_L) + λ-term | video rows (they do not use gates) |
| posterior encoder E | L_E2 exactly as in E2 (reconstruction, rate, its existing objectives) | gates, L_L, value head: concept targets are stop-gradient codes (gradient isolation preserved) |
| value head ψ (S3) | regression on offline consequence targets | — |

**Likelihood status.** The video likelihood bound (ARDM) is evaluated on video rows and is unaffected. The plan prior
is still a set of any-order conditionals. With binary evaluation gates, it is a *restricted* conditional family whose
log-likelihood is evaluated exactly as before. The random-mask plan conditional cross-entropy (RM-CE; PROTOCOL §14.3) is therefore comparable across arms; it is not reported as a plan likelihood. The λ-term is a structure prior,
not part of a bound.

---

## 5. Inference algorithm and pass accounting

```
SD-generate(c):                                            # dependency-aware plan, then realization
  U ← all 24 slots;  G ← G(c)  (1 gate-net call, ~0 FLOPs)
  while U ≠ ∅ and passes < P_max (= 4, E2's plan budget):
      lp ← plan pass (gated)                                   # 1 M pass
      A ← greedy independent set of U under G ∪ Gᵀ, by confidence max_a lp_j(a)
      if passes = P_max − 1: A ← U                              # budget cap: decide the rest
      sample z_A; store commit log-probs ℓ⁰_j = log p(z_j | c, z_dec) for j ∈ A;  U ← U \ A
  v ← realize(c, z)                                         # 4 dense passes, unchanged
SD-revise(c, z, ℓ⁰):                                       # before realization; R_max = 2 rounds
  for round in 1..R_max:
      colour the decided slots so that no colour class contains an edge of G ∪ Gᵀ (greedy)
      for each colour class K: hide K, one gated pass -> lp_i for i ∈ K        # χ(G) passes, not 24
      Δ_i ← ℓ⁰_i − lp_i(ẑ_i);  r_i ← max_a lp_i(a) − lp_i(ẑ_i)
      cand ← {i : Δ_i > τ_Δ and r_i > τ_r}  (tabu: a slot revised in this call is not revised again)
      if cand = ∅: stop                                        # sufficient: no change (the default)
      i* ← argmax_{cand} r_i;  z_i* ← argmax_a lp_i*(a)
      R ← ch(i*) = {j decided : G_{i*j} = 1}                      # depth 1 in S2; deeper propagation is a parameter
      regenerate R given (c, z_{−R}) with SD-generate restricted to R (≤ 2 passes);
      stop propagation at j if the regenerated z_j = old z_j
      (S3 only: accept the revision iff V_ψ(new) − V_ψ(old) > m, else revert and stop)
  return z, then realize
```

**Preregistered thresholds (fixed before any result):**
- τ_Δ = log 2: the committed value became at least half as likely once more was decided.
- τ_r = log 4: a clearly better alternative exists.
- R_max = 2.
- m = 0.02 (S3).
- The τ-curve is reported only as a secondary, exploratory analysis.

**Pass accounting:** M pass ≈ 2.31 GFLOPs per sample; E pass 0.19.

| procedure | M passes |
|---|---|
| E2 ancestral (plan + realization) | 4 + 4 = 8 |
| SD-generate | ≤ 4 + 4 = 8 (fewer plan passes when G is sparse) |
| SD-revise, per round | χ(G) + ≤ 2 |
| worst case (R_max = 2, dense G) | 8 + 2·(24 + 2) = 60 |
| expected (χ ≈ 3–5, 0–1 revision) | 8–20 |

Every result is reported against controls given the **same measured pass count per context**: reranking, more
realization passes, untargeted remasking.

---

## 6. Failure modes and how each is detected

| # | failure | detection | response |
|---|---|---|---|
| F1 | gates all close (λ too strong) | density < 2%, RM-CE of L ≫ D | report; no re-tuning without approval |
| F2 | gates all open (λ too weak) | density > 90% | report; selectivity untestable at this λ |
| F3 | **redundancy shortcuts**: edges between redundant copies dominate | edge mass correlates with the slots' marginal code MI; ablating one of a redundant pair leaves NLL unchanged | report the share of edge mass on redundant pairs; interpret structure only on the rest |
| F4 | static structure (G ignores c) | variance of σ(α_ij) over contexts ≈ 0 for all edges | report "static graph"; the z-dependent extension becomes a candidate |
| F5 | single-hop / relay-free change harms generation | LEGAL / VREF of D at step 0 and final vs E2; D is the control for this | if D < E2 by > 0.03 LEGAL, the architecture change itself is the confound and is reported |
| F6 | invalidation = posterior matching (B-opp lesson): Δ, r flag slots whose change does not improve outcomes | revision harm rate on fresh realizations ≥ the no-op baseline's | S3 (consequence value) is the remedy, tested only if S2 fails this way |
| F7 | oscillation (A → B → A) | tabu list; count of reverted slots | capped by the tabu list and R_max |
| F8 | the measured gain is selection noise | all outcomes on fresh realizations (B-opp protocol); the method itself never uses the scorer | — |
| F9 | train/eval leakage in S3 | value data from training-split contexts only; dev2 only for evaluation | — |
| F10 | the domain has too few genuine dependencies (two non-interacting digits) | measured I_ij and §1.2: if almost nothing depends on anything, revision has nothing to do | the second domain (S4) |

---

## 7. Smallest decisive experiments, controls and decision rules

**Arms.** Every arm fine-tunes the E2 final checkpoint, both seeds, for 3,000 steps with the same data stream, batch,
rows and LR (warm-up 200 to 0.3 × peak, cosine to 0):

| arm | plan-row attention | gates |
|---|---|---|
| **D** | single-hop, relay-free | fixed open (dense) |
| **L** | same | learned, λ = 0.02 |
| **Rm** | same | fixed random graph, density = L's final density at that seed (run after L) |
| *(optional)* **Hh** | same | fixed hierarchical template: coarse→fine plus within-level edges, density matched |

All arms train the L role. D isolates the architecture change; Rm isolates *which* edges were learned from *how many*.

**S0 (CPU, done here):** §1.2.

**S1: is the learned structure the right one, and does it cost likelihood?** About 1.5 GPU-h training plus 0.3 h
evaluation.

*Measurements:*
1. RM-CE (random-mask plan conditional cross-entropy) and the video ARDM bound on dev2 0..1023.
2. Gate density and context variability.
3. **Structure validity:** AUROC of G_ij against the model's own measured I_ij(c, O). Exact over 256 codes; CPU;
   256 contexts.
4. **Semantic validity, against the simulator's known factorization:** slots are attributed to digit 1 / digit 2 /
   identity by a per-slot probe. Then report the share of open-edge mass within a digit's motion slots vs across
   digits (the digits do not interact, so cross-digit motion edges should be closed), and vs motion↔identity.
5. Generation: LEGAL / VREF / IDN / COV at matched plan passes, comparing SD-generate (L) vs the fixed 2 + 2 schedule
   (L, D, E2).

*Draft rule, to be preregistered as PROTOCOL §14 before launch:* S2 proceeds only if, at both seeds,
- L's RM-CE ≤ D's + 0.5 nats per context;
- L beats Rm by ≥ 1.0 nat per context (CI > 0);
- density is in [2%, 90%].

**S2: does selective revision improve outcomes at equal compute?** Inference only, about 0.3 GPU-h.

*Arms on the L checkpoints:*
- SD-revise (gated children);
- revise-all (regenerate every decided slot after the edit);
- revise-random-children (same count);
- detection-only (no revision);
- D + revise (dense graph: does selectivity matter?).

*Equal-pass controls:*
- PLAN reranking of whole plans (the B-opp winner);
- fine-only best-of-k by PLAN;
- ReMDM-style untargeted remasking of concept slots;
- extra realization passes.

*Readouts:* the B-opp protocol (fresh realizations; the method never uses the scorer); success / harm / no-op rates;
the share of contexts left unchanged and their outcome vs base (capability 5); pass counts.

*Draft rule:* GO if SD-revise − the best equal-pass control ≥ +0.03 LEGAL, with CI > 0 at both seeds, VREF not worse
by more than 0.01, and COV not lower by more than 5% relative. *Selectivity claim* only if SD-revise ≥ revise-all at
fewer passes, or > revise-all at equal passes.

**S3 (only if S2 detects inconsistencies but harms too often, F6):** the consequence value head. Offline data: 4,096
training contexts × 4 natural plans × up to 4 revisions × 4 fresh realizations, about 0.4 GPU-h. Then S2 is re-run
with value-gated acceptance and halting. RL is not proposed. It would be justified only if the value head's ranking is
accurate but greedy acceptance is myopic, i.e. multi-step revision sequences beat greedy ones under the value head.

**S4 (optional; needs dataset-generation approval):** a second in-house domain with *sparse genuine interactions*:
two digits that collide elastically when their boxes overlap. Cross-digit dependence then exists only in colliding
contexts. That is the cleanest test of capabilities 1–4: does G open cross-digit edges exactly when a collision is
plausible? It needs training from scratch (≈ 2.2 h for 2 seeds plus a G-FLAT baseline ≈ 1.9 h) and does not fit
alongside S1–S3 in the remaining budget.

**Controls across the programme:**
- existing HRC (E2);
- HRC with the improved objective: Direction A, orthogonal and not combined here;
- SD-HRC with learned revision (L + SD-revise);
- equal-compute non-revision controls (above);
- G-FLAT and G-HIER (existing samples, unchanged).

**Metrics:**
- LEGAL, VREF, IDN, COV, trajectory error (VREF_dist);
- concept usefulness (the likelihood factorial) and emergence (T3);
- structure validity (AUROC vs I_ij, semantic alignment);
- revision success / harm / no-op rates;
- passes, FLOPs, latency and training compute.

---

## 8. Correctness tests before any launch (CPU)

1. **Closed edge, no leak:** with g_ij = 0, changing z_i leaves p(z_j | ·) bit-identical, through any third slot,
   context or video column.
2. **Initialization:** dense gates with b = +6 reproduce D's forward pass exactly. D's change relative to E2 is
   measured, not assumed.
3. **Gates are used in plan rows only:** video-row gradients do not reach φ.
4. **No gradient into E** from L_L, φ or ψ.
5. **Schedule:** the greedy independent set has no internal edge; the pass cap is honoured; SD-generate with an empty
   graph uses one plan pass; with a complete graph it falls back to the cap.
6. **Colouring:** no colour class contains an edge; the LOO conditionals from coloured passes equal those from
   one-slot-at-a-time passes when the graph is exact (single-hop).
7. **Revision:** a slot with Δ ≤ τ_Δ is never revised; the tabu list prevents A→B→A; propagation stops at unchanged
   values; detection-only leaves z bit-identical.
8. **Keyed randomness:** results do not depend on batch composition, as in the existing sampler tests.

---

## 9. Costs and run order (remaining budget 8.15 union GPU-h; ledger 7.85 / 16)

| step | GPU (union h) | depends on | parallel with |
|---|---|---|---|
| CPU tests (§8), implementation | 0 | approval of this design | — |
| S1: D and L, 2 seeds × 3,000 steps (concurrent pairs) | ≈ 0.95 | tests | — |
| S1: Rm, 2 seeds | ≈ 0.45 | L (density) | S1 evaluation of D / L |
| S1 evaluation (lik, generation at matched passes, structure measures on CPU) | ≈ 0.3 | each arm | Rm training |
| S2 | ≈ 0.3 | S1 rule passes | — |
| S3 (conditional) | ≈ 0.7 | S2 shows F6 | — |
| **total S1–S3** | **≈ 2.7** | | leaves ≈ 5.4 h; S4 would need ≈ 4.1 h and separate approval |

Training cost is scaled from E2's measured 2.14 union h for 14,118 steps × 2 concurrent seeds, plus 12.5% for the L
rows.

---

## 10. Literature and novelty

**Closest prior work, and what each does not do:**
- **Dependency-aware parallel decoding.**
  - [DEMASK (Ringel et al. 2026)](https://arxiv.org/abs/2604.02560) learns a pairwise-dependency predictor over masked
    positions of a text diffusion LM and unmasks low-dependency sets together, with a TV bound.
  - [EB-Sampler (Ben-Hamu et al. 2025)](https://arxiv.org/abs/2505.24857) bounds dependence through an entropy
    criterion, without training.
  - **Overlap:** capability 2. **Difference:** these estimate dependence among *tokens* at decoding time for speed.
    They neither learn a structure inside the representation (gated conditionals) nor use it for invalidation,
    selective regeneration or halting.
- **Learned unmasking order.** [Path Planning (Peng et al. 2025)](https://www.arxiv.org/abs/2502.03540v2),
  [Where-to-Unmask (2026)](https://www.arxiv.org/abs/2602.09501),
  [Adaptive Order Policies (2026)](https://arxiv.org/pdf/2606.00295). Order is learned; dependency structure is not.
- **Learned remasking / correction.** [ReMDM](https://arxiv.org/html/2503.00307) (training-free),
  [PRISM](https://arxiv.org/pdf/2510.01384v2), [RemeDi](https://arxiv.org/html/2509.23653v1),
  [Corrective DLMs](https://arxiv.org/html/2512.15596), [NAVIRA](https://arxiv.org/pdf/2606.06031),
  [informed correctors](https://arxiv.org/abs/2407.21243), [Token-Critic](https://arxiv.org/pdf/2209.04439). They learn
  *which* tokens are wrong. None regenerates only the *dependents* of a revised element through a learned structure,
  and none works on learned latent concepts with commit-time invalidation (Δ).
- **Learned interaction structure.** [NRI (Kipf et al. 2018)](https://arxiv.org/abs/1802.04687) infers interaction
  graphs among *given* objects for dynamics. [RIM (Goyal et al. 2019)](https://arxiv.org/abs/1909.10893) has modules
  that communicate sparsely through attention.
  [VAEs with jointly optimized latent dependency structure (ICLR 2019)](https://iclr.cc/virtual/2019/poster/953) learn
  a *static* structure over continuous latents. None of them couples the structure to generation-time revision.
- **Sparsity machinery.** [L0 / hard-concrete (Louizos et al. 2018)](https://arxiv.org/abs/1712.01312).
- **Hierarchical video generation** (VAR, MVAR, HVG, Matryoshka, nested diffusion; see `PROPOSAL_HRC_NEXT.md` §7)
  fixes the dependency direction coarse → fine.

**Candidate contribution:** one *learned, context-dependent, sparse* dependency structure over *learned discrete
concepts* of a video generator, trained by a likelihood-vs-structure-price objective. The same structure drives
parallel development (2), invalidation of committed concepts by later ones (3), selective regeneration (4) and
halting (5). It is validated against both the model's own conditional MI and the simulator's known factorization, and
against equal-compute controls.

**Honest novelty assessment:** every *component* has precedent. The claim is the unification, plus evidence that the
learned structure is the *right* one and that it is what makes revision pay. If S2 fails, the structure-learning
result (S1) alone is a modest, workshop-level contribution.

---

## 11. ICML assessment

**Would be defensible if:**
- (a) S1 shows a sparse structure that matches I_ij and the simulator's factorization at small likelihood cost, and
  beats random structure of equal density;
- (b) S2 shows selective revision beating every equal-pass control, including reranking, with a low harm rate and a
  high correct-no-op rate;
- (c) at least one domain has genuine sparse interactions (S4), at 3 or more seeds.

**Current risk, stated plainly:**
- In two-digit SM-MNIST the digits never interact. Genuine invalidation events are mostly wall bounces, where a
  sampled fine-level bounce can contradict a coarse endpoint.
- The learned structure may therefore be close to empty. That would be the *correct* answer for this domain (good for
  capabilities 1, 2 and 5) but leave little for 3 and 4.
- So S4 is likely needed for a main-track paper, and S1–S2 on the current domain are best read as the cheap
  feasibility gate.

**Prediction, written before any result:** L ends at 10–40% density with RM-CE within 0.5 nats of D and clearly
better than Rm. Cross-digit motion edges are mostly closed. S2 gives a small positive effect at most, below the +0.03
margin over PLAN reranking, on this domain.

---

## 12. Implementation status (2026-12-31; CPU only)

**Code:**
- `hrc/hrc_sd.py`: SDGen, gate network, gated plan forward, `sd_step_loss`, `sd_plan_stats`, `sd_generate`,
  `loo_conditionals` and `sd_revise`. Revision supports `children` = graph / all / random and `apply=False` for
  detection only.
- `hrc/hrc_sd_train.py`: the S1 fine-tuning trainer. It refuses the GPU without `runs/hrc/SD_S1_APPROVED`, which is not
  written.

**Tests** (`tests/test_hrc.py`, all CPU):

| test | §8 item(s) |
|---|---|
| `sd_closed_edge_no_leak_cpu` | 1 |
| `sd_dense_init_and_load_cpu` | 2 |
| `sd_gradient_paths_cpu` | 3, 4 |
| `sd_legacy_equivalence_cpu` | the SD loss with gating off reproduces E2's loss exactly |
| `sd_schedule_cpu` | 5, 8 |
| `sd_colouring_loo_exact_cpu` | 6 |
| `sd_revise_rules_cpu` | 7 |
| `sd_train_resume_cpu` | trainer in all three modes; exact resume |

**S1 evaluation** (added 2026-12-31, CPU only; preregistered as PROTOCOL_HRC.md §14 before any S1 result):
- `hrc/hrc_sd_eval.py`, with stages `lik`, `struct`, `sem`, `gen`, `score` and `analyze`, plus `decide` (§14.4). Its
  GPU stages refuse without `runs/hrc/SD_S1_APPROVED` and at or above the ledger limit of 10.05 h.
- Tests: `sd_s1_metrics_cpu`, `sd_s1_dep_info_and_fixed22_cpu` and `sd_s1_eval_pipeline_cpu`.
- **Changes from the §7 draft, all made before any result:**
  - The structure test (R2) uses the RM-CE. E2's factorized bound cannot see within-level or
    fine→coarse edges, so a gated-bound guard (R1b) is added.
  - I_ij is measured on SDd, because SDl's own closed edges have I = 0 by construction.
  - Identity is dropped from the semantic attribution, because z contains no identity.
  - Hh is not part of S1.
  - The compute allowance is 2.2 h, not 1.7 h (§14.6).

**Added after review (2026-12-31, before any result):**
- "Plan NLL" is renamed RM-CE everywhere (the estimator is unchanged).
- The predictive, mechanistic and semantic structure claims are kept separate (PROTOCOL §14.4a).
- Outcome classes 1–5 are defined in §14.4; GO_S2 is class 1 at both seeds.
- `hrc/hrc_sd_run_s1.py` is the S1 runner. A GPU phase starts only if the ledger plus its estimate is at most 10.05 h.
  It stops cleanly on a failed job. Test: `sd_s1_runner_cpu`.

**Not implemented yet:**
- the S2 evaluation harness with its equal-pass controls;
- the S3 value head.

## 13. Approvals requested (nothing launched)

1. ~~Approve this design for implementation and CPU tests (§8).~~ Approved and done (2026-12-31); no GPU used.
2. ~~Preregister S1 and write its evaluation (CPU).~~ Done: PROTOCOL_HRC.md §14 and `hrc_sd_eval.py`.
3. **S1** (SDd, SDl, SDr; 2 seeds; training + evaluation): an allowance of 2.2 union GPU-h, with a hard ledger limit of
   10.05 h. Not approved yet.
4. Conditional on §14.4's GO_S2: **S2**, about 0.3 GPU-h. S3 only if S2 shows F6.

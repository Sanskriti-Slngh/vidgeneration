# Generated-state dependence: critical review and experimental protocol (GD)

- **Status:**
  - written 2027-01-01, after CD0 and CD1 were closed as failed; before any GD data;
  - CPU implementation and correctness checks approved; **no run approved**.
- **Preserved:**
  - CD0 (STOP), CD1 (NO-GO) and D1 verdicts;
  - confirm2, confirm3 and the Study 1 pool stay sealed;
  - CD2 and S4 are not launched.
- **Rules.** The decision rules in §3.7 are fixed here, before any GD data exist. Smoke runs (≤ 4 contexts) check
  plumbing only and are not analysed.

## 1. Critical review

### 1.1 What CD0's low map agreement actually is

- **The map has no estimation noise once the plan is fixed.**
  - CD0's map I(c, z) = KL(p(z_j | c, z_{−j}) ‖ p(z_j | c, z_{−{i,j}})) is a deterministic function of the context
    and the **complete plan** z.
  - Given (c, z) it has no estimation noise at all: 25 exact passes, not a sample.
  - The low agreement between "two samples of the same context" (raw r = 0.18 / 0.23; top-110 Jaccard 0.36 / 0.40) is
    therefore **variation of the dependence map over plan content**. By construction it is not noise in estimating a
    fixed map.
- **Three sources can produce that variation:**
  1. **Context-specific independence over generated variables (what the hypothesis claims).** The joint p(z | c)
     has conditional-independence structure that depends on the *values* of some plan variables. Which slots inform
     which then changes with what has been generated. This is "context-specific independence" in the
     graphical-model sense, with generated variables as part of the context.
  2. **Redundancy and saturation effects of the measure.**
     - The leave-one-out KL of edge i → j is large only if z_i carries information about z_j that the other 22
       values do not.
     - Whether that holds depends on the values of the others, even when the underlying structure is fixed: a
       deterministic relation with two redundant parents gives 0 for each parent.
     - Such value sensitivity is real, but it is a property of the *measure*, not new structure.
  3. **Approximation irregularity.** The network's conditionals respond to inputs in ways that do not reflect the
     data distribution. They are idiosyncratic, would not generalize across contexts, and could not be exploited by a
     learned gate.
- **Consequences.**
  - CD0 cannot tell these apart, and neither can a stability comparison alone.
  - Two further properties separate (1) from (2) and (3):
    - **systematicity:** the value-dependence is *predictable* from the generated values on held-out contexts;
    - **usefulness:** an edge choice that conditions on the generated values predicts *held-out* targets better than
      choices that cannot see them.
  - Experiments 1 and 2 are built around those two properties.
- **CD0 measured the wrong object for generation.**
  - Its map is taken at a **complete** plan: all 23 other values visible.
  - A generator never sees a complete plan. At a generation step it sees the context, the slots already generated
    (V) and nothing of the rest (H).
  - The structure a generation-time gate could exploit is the dependence of the next decisions on the **already
    generated** values, given (c, V, z_V).
  - Part of CD0's variation comes from values that are generated *later*. A gate cannot use that part at the moment it
    decides, though a gate recomputed after those values exist could.

### 1.2 What "emerges during generation" can mean operationally

| object | depends on | exploitable by |
|---|---|---|
| U_ij(s), M2_ij(s): how much hidden slot j depends on generated slot i, at state s = (c, V, z_V) | context, mask, **generated values** | a gate recomputed at each generation state |
| M3_ij(s): mutual information between two *not yet generated* slots i, j ∈ H, given s | same | a gate that plans the next stage's structure; tells whether generated decisions *create* interactions among future decisions |
| M1_ij(c, z): CD0's full-plan map | context and the complete plan, including future values | only after the fact (revision) |

- **Leakage rule for state-dependent gates.**
  - A gate may read c, the mask V and the **visible** values z_V, never hidden values z_H.
  - Reading z_V does not leak hidden targets.
  - It does open a side channel: the gate pattern itself carries information about z_V to every target. So a
    value-reading gate's "sparsity" is not the same budget as a value-blind gate's.
  - This is acceptable for generation, but any comparison of budgets must say so, and the value-shuffled control
    (PLAN-SHUF) must use the same side channel.
- **Order dependence.** Under a fixed joint distribution, which context-specific independences a generator can use
  depends on the generation order: the keying variables must be generated first. Experiments here use E2's f22 order
  (z1 in 2 + 6 slots, then z2 in 5 + 11). A negative result is specific to that order.

### 1.3 Is the 24-slot representation suitable?

**Evidence already on record** (PROTOCOL_HRC §14.7, `identity_probe.json`):
- **No object alignment:** per-slot digit attribution (ridge gain in R² for a digit's future positions over a
  simulator-state baseline) found **0 of 24 slots** attributable to either digit, at both seeds.
- **No digit identity:** identity is not decodable from z1 / z2 at all (accuracy at chance: 0.11–0.14 against
  0.12).
- **Low code use:** z1 slots use only 23–30 of their 256 codes on 2,048 contexts.
- **Dense information:** every sparse graph loses about 3 nats to DENSE in D1, and the fixed global graph keeps only
  62–84% of the gap. Information is spread over many slot pairs.

**Consequences (the identifiability argument).**
- A dependency graph is a statement about a *coordinate system*.
- If the generative factors (each digit's position, velocity, bounce timing) are sparse in their own dependencies,
  but each code slot mixes several factors, the slot-level dependency graph is **dense and value-sensitive** even when
  the factor-level graph is sparse and fixed.
  - Example: slot i encodes a mixture of digit A's and digit B's state, so whether i informs j depends on which
    component dominates for the current values.
  - This produces source (2)-type value-dependence that looks like "dependence emerging during generation" without
    any new interactions.
- The HRC encoder was trained with a dense prior. Nothing pushed its codes toward a factorization in which
  dependencies are sparse or interpretable.

**Verdict for the design.** In this representation Experiments 1–2 can establish or falsify
- *systematic, exploitable generated-state dependence of this distributed code*;

they cannot establish or falsify
- *interactions between concepts* in the semantic sense.

So:
- a positive result is a predictive property of this code;
- a negative result falsifies the hypothesis **for this representation only**.

The general hypothesis needs a setting with identifiable concepts: the toy of Experiment 4 (proposed), or a
factorized or interacting domain (S4). Experiment 0 re-runs the attribution on the D1 model itself, so the caveat
rests on that model, not on an earlier one.

### 1.4 Why CD1's learning mechanism failed (from the CD1 diagnostic; to be tested, not assumed)

1. **The straight-through surrogate measured the wrong quantity.**
   - With multiplicative gates, ∂L/∂g_ij at g = 1 equals the gradient of edge ij's attention logit.
   - At a trained optimum that is about 0 on average, whatever the edge is worth: it prices *scaling* an open edge,
     not *removing* it.
   - A DENSE toy model's gradient at the all-open graph identified the true edges only at chance per context
     (AUROC 0.51–0.57).
2. **The gate shared the predictor's trunk through the pre-pass.** Gate gradients reshaped the predictor, and LCD
   ended worse than EMPTY in 4 of 4 runs.
3. **Not yet ruled out:** the gate architecture (pre-pass states → bilinear scores) may be unable to *represent*
   regime-specific graphs at all. Only a supervised positive control can rule this out, which is why Experiment 3
   starts there.

### 1.5 The proposed architecture: dependencies recomputed as concepts develop

**Sketch.** At each generation stage t, with state s_t = (c, V_t, z_{V_t}):
- a **separate** dependency network reads the state (context, mask, visible values) and scores the usable edges
  V_t → H_t;
- the plan prior predicts the next slots under the selected edges;
- **invalidation:** after committing, a previously committed slot i is re-opened for revision if its support changed
  materially, i.e. its conditional under the new state falls below a threshold, or new strong edges into i appear;
- **preservation:** slots with no strong incoming dependence from the newly committed slots keep their values.
- This is the learned cross-scale revision line (ncm_bidir), with the trigger coming from dependence rather than a
  fixed schedule.

**Critical points.**
1. **It presupposes Experiments 1–2.** If the dependence of the next decisions on the generated values is not
   systematic and useful, recomputation has nothing to track.
2. **Invalidation changes the sampled distribution.**
   - Resampling a committed slot when the dependence "looks changed" is a data-dependent move.
   - Without an acceptance rule (Metropolis–Hastings or Gibbs with the model's conditionals) the sampler no longer
     targets p(z | c).
   - Its quality must then be shown generatively, not only predictively.
3. **"Preserve unrelated concepts" needs concepts that can be unrelated.**
   - With no slot attributable to an object (§1.3), "unrelated" has no semantic meaning here. It reduces to "low
     measured dependence".
   - That measure is value-sensitive, the very thing under study.
4. **No generative payoff is measurable in this domain.** EMPTY generates as well as DENSE here (S1, D1), so the
   realized videos are not sensitive to the plan. Any generative claim needs a plan-sensitive decoder or an
   interacting domain.
5. **Cost.** Recomputing a full dependence map per stage is expensive: 18 plan passes per state for U and M2. A
   practical version must *predict* the map, with a separate network trained on measured utilities, the same estimator
   Experiment 3b tests.

### 1.6 Threats to validity

- **Selection–evaluation leakage.**
  - Every edge choice must be a function of (c, V, z_V) and of data from *other* plans or contexts only.
  - Evaluation targets (z_H of a completion, z*_H of a posterior plan) never enter selection.
  - A test enforces this: the maps are invariant to any change of z_H.
- **Budget matching.**
  - Only *usable* edges (visible source → hidden target) carry information.
  - Every policy gets the same number of usable edges and the same **per-target degree** d.
  - Edges from hidden sources, whose value tokens are mask embeddings, stay open in every policy. The frozen model
    therefore sees the same number of non-informative keys as in training.
- **Off-distribution model.** The DENSE model was trained with every edge open. Its predictions under sparse graphs
  are off-distribution, equally for every policy. The ORACLE-free ceilings (DENSE-usable, EMPTY-usable) are
  reported.
- **Prior versus posterior plans.**
  - Prior samples test the model against itself.
  - Posterior plans (z* from the real future) test transfer to the codes generation is supposed to produce.
  - Both are reported; the rule uses the posterior plans.
- **The measure.** CD0 showed that the leave-one-out KL is a poor per-context selection criterion, even with
  leakage. The primary criterion here is the **add-one expected utility** U, which matches the degree-limited
  evaluation. The removal measure M2 is secondary.
- **Multiplicity.** One primary state (S2, after z1), one primary evaluation (posterior plans), and two degrees
  (d = 1, 2) that must agree in sign. Everything else is secondary.
- **Two seeds.** Replication is at the level of whole models. The two seeds' codes are **not** comparable
  (different encoders), so there is no cross-seed map comparison.

## 2. Hypothesis and what would falsify it

**H-GD.** The dependence of not-yet-generated concepts on already generated ones varies with the generated
*values*, beyond what the context and the visibility pattern explain:
- **systematically:** predictable on held-out contexts;
- **usefully:** an edge choice conditioned on the generated values predicts held-out targets better than choices
  that cannot see them, at a matched usable-edge budget.

| finding | falsifies |
|---|---|
| F1. The plan-level share of the state map's variance is < 0.2 (PDI, §3.2) at both seeds | "generated values materially change dependence" in this representation |
| F2. The held-out R² of plan-level map deviations from the generated values has a CI including 0 at either seed | systematicity **as detected by this probe** (ridge on the model's code embeddings, 128 contexts × 8 plans). Reads "not shown to be systematic", not "unpredictable": a richer probe or more data could still find structure (amendment A6) |
| F3. PLAN does not beat BEST (the better of VIS and CTX) by ≥ 0.5 nat (CI lower bound > 0), or does not beat PLAN-SHUF by ≥ 0.25 (CI lower bound > 0), at both seeds and at the same d, on posterior plans | usefulness |
| F4. F1–F3 are negative **and** Experiment 0 confirms the distributed code | the hypothesis *in this representation*; the general hypothesis stays open (§1.3) |
| F5. The supervised toy control (3a) fails the CD1 rule | that **this gate, optimiser and budget** did not recover the structure. Read with the training traces: a supervision loss that does not fall points to optimisation, one that falls points to selection or evaluation. It does not prove the architecture cannot represent the structure. No learned-gate experiment is interpretable until the control passes (amendment A6) |
| F6. 3a passes but the utility gate (3b) fails | measured utility is not a sufficient learning signal at this budget |

**H-GD is supported (in this representation) only if** the Experiment 1 rule **and** the Experiment 2 rule both pass
(§3.7).

## 3. Protocol

### 3.0 Common

- **Models:** D1 `gen_DENSE_s40`, `gen_DENSE_s41` (RM-CE trained, dense).
- **Arithmetic and randomness:** FP32 plan passes; keyed random draws on CPU (as CD0).
- **Contexts:** dev2 768..1279. This is the part of D1's secondary range that CD0 did not use; it is disjoint from
  D1's primary set (1280..2047), its discovery set (0..255) and CD0's contexts (256..767).
  - **ranking set** 768..1023: global scores;
  - **evaluation set** 1024..1279.
  - No sealed pool is touched.
- **New keys:** 87_001–87_008 (partial plans), 87_101–87_104 (completions), 87_201 (M3 Monte Carlo), 87_300 (S3
  order), 87_400 (value-shuffle derangement), 87_500 (random policy), 87_600 (probe folds); toy 88_000–88_999.
  Checked against `tools/splits.py` by a test.
- **States** (E2's f22 generation order):
  - **S2 (primary):** z1 complete. V = z1 slots 0..7 (|V| = 8); H = the 16 z2 slots.
  - **S3 (secondary):** z1 plus the first z2 pass. V = z1 ∪ 5 z2 slots chosen by a per-context order (key 87_300),
    the same for every plan of a context; |H| = 11.
- **Partial plans:** z1 sampled from the prior given c with the f22 z1 passes (keys 87_001..87_008). For S3, the
  5 z2 slots are then sampled with the same key.
- **Completions:** z_H sampled given (c, z_V) with the f22 z2 passes (keys 87_101..87_104).
- **Graphs:**
  - all edges stay open except visible → hidden, which the policy sets;
  - "DENSE-usable" opens all V × H edges; "EMPTY-usable" opens none.
  - Only the hidden targets' cross-entropy is scored, and only their queries read value tokens (single hop).

### 3.1 Experiment 0: representation audit (CPU)

- **Attribution:** `hrc_sd_eval.slot_attribution` (the preregistered `sem` method) on the D1 DENSE z* of dev2
  0..2047, per seed.
- **Plus:**
  - the joint R²: all 24 slots together versus the best single slot, predicting each digit's future positions over
    the same baseline;
  - a mixing index per slot: min(gain_0, gain_1) / max(gain_0, gain_1).
- **Labelled "distributed"** if no slot is attributed and the joint gain exceeds the best single slot by ≥ 3×.
  Descriptive; it qualifies F4.

### 3.2 Experiment 1: context versus generated-state dependence

**E1-U (primary; state S2, then S3).**
- 128 evaluation contexts (1024..1151) × 8 partial plans each.
- At each state, compute the usable-edge maps:
  - **U_ij(s)** = E_{z_j ~ p_Du(· | s)}[log p_{i}(z_j | s) − log p_∅(z_j | s)], the expected gain from giving hidden
    target j the single visible source i. p_Du is DENSE-usable, p_{i} opens only i → H, p_∅ is EMPTY-usable.
  - **M2_ij(s)** = KL(p_Du(z_j | s) ‖ p_{Du∖i}(z_j | s)), the removal measure.
  - Both are exact and deterministic given s: 1 + 1 + 2|V| passes.
- **Conditions compared:**

  | condition | construction |
  |---|---|
  | identical context, identical partial plan | the deterministic map (no completion enters U / M2; identical by construction, a test) |
  | identical context, different partial plans | 8 plans per context |
  | different contexts | plans of different contexts, same V |
  | identical visibility pattern, shuffled values | context c, V fixed, z_V taken from the same-index plan of another context (derangement 87_400) |

- **Statistics:**
  - **PDI** = Σ_edges σ²_plan|c / Σ_edges (σ²_c + σ²_plan|c), from the balanced nested method of moments; bootstrap
    over contexts.
  - **Systematicity R²_sys:**
    - the plan deviations U(c, p) − mean_p U(c, ·) (128 usable edges) are predicted by ridge regression from the
      generated values, i.e. the model's own code embeddings of z_V (8 × 320 features);
    - two folds by context parity (87_600), λ chosen by inner CV on the training fold;
    - held-out R² against the zero baseline the deviation definition implies; bootstrap over test contexts.
  - **Distances:** 1 − Pearson over usable edges, and top-d set overlap, between real plans of a context, real
    versus shuffled values, and different contexts. Also each map's distance to its context's mean map.

**E1-M1 (the CD0 link).**
- 64 contexts (1024..1087) × 4 partial plans × 4 completions = 1,024 full-plan maps (CD0's estimator, 25 passes
  each).
- Nested variance components over context / partial plan / completion, per edge block (V×V, V→H, H→V, H×H).
- This states what share of CD0's sample-to-sample disagreement comes from the partial plan and what share from the
  later completion.
- The shuffled-values condition is added for 1 plan per context.

**E1-M3 (future interactions created by the generated values; state S2).**
- 64 contexts × 4 plans.
- M3_ij(s) = E_{z_i ~ p(z_i | s)} KL(p(z_j | s, z_i) ‖ p(z_j | s)) for i ≠ j ∈ H, with 8 Monte Carlo draws of z_i
  (key 87_201) in two halves of 4.
  - Split-half reliability gives the Monte Carlo noise floor.
  - PDI is corrected for Monte Carlo variance (σ²_plan − σ²_e / 2).
- Shuffled-values condition for 1 plan per context.
- 1 + 16 × 8 = 129 passes per state.

### 3.3 Experiment 2: predictive usefulness (states S2 primary and S3 secondary)

**Policies.** Each hidden target gets exactly d ∈ {1, 2} visible sources (degree-matched), so d·|H| usable edges.

| policy | score used for the top-d sources of target j | depends on |
|---|---|---|
| VIS | mean U over the ranking set's states (768..1023, 4 plans each), same V | mask only (global, visibility-restricted) |
| CTX | mean U over the **other** 7 partial plans of the same context | context and mask |
| **PLAN** | U at the state itself | context, mask, **generated values** |
| PLAN-SHUF | U of another partial plan of the same context | context and mask, with the value side channel |
| CTX-SHUF | CTX of another evaluation context (derangement) | wrong context |
| RAND-1..3 | random d sources per target (key 87_500 + r) | nothing |
| DENSE-usable / EMPTY-usable | all / none | — |

**Evaluations, reported separately.**
- **Posterior plans (primary):**
  - 256 evaluation contexts; state s = (c, V, z*_V), with z* the posterior argmax from the real future;
  - targets z*_H;
  - U is computed at (c, z*_V) and never uses z*_H;
  - for CTX and PLAN-SHUF, the other plans are prior samples of the same context.
- **Independent completions:**
  - 256 contexts × 2 prior partial plans × 2 completions;
  - targets are completions drawn given (c, z_V) with keys that no selection uses.
- **Loss:** 24/|H| Σ_{j∈H} CE_j, in nats per state.
- **Contrasts:**
  - Δ(X − PLAN) for X ∈ {VIS, CTX, PLAN-SHUF, CTX-SHUF, RAND, EMPTY-usable};
  - Δ(VIS − CTX), which re-tests context dependence with a better criterion than CD0's;
  - paired bootstrap over contexts (2,000 resamples).
- **Secondary:**
  - the removal measure M2 as the selection score;
  - S1 random masks with z*_V (the CD0 setting, usable-edge matched). **Deferred (recorded before any data, for
    cost; see §5).** It is not implemented and no conclusion depends on it.

### 3.4 Experiment 3: repairing the CD1 learning mechanism (CPU; the CD1 toy and settings unchanged)

Unchanged settings: toy worlds, k = 24, 2,000 steps, batch 256, AdamW lr 2e-3, seeds 40 / 41, evaluation contexts,
masks, swap derangement and the CD1 rule. The failed CD1 results are reused, not rerun.

**3a, supervised positive control** (reported separately, labelled as a positive control):
- **SUP-LCD:** CD1's LCD plus a supervision term λ·BCE(σ(s_ij), T_ij(r(c))) on every off-diagonal edge, against
  the true graph of c's regime; λ = 1.
- **SUP-LCI:** the same with LCI, which can learn only the regime average.
- **SUP-SEP (secondary):** a separate context-only gate network (MLP on c: 8 → 64 → 64 → 144), supervised, with
  the predictor trained by RM-CE under its top-k graph and no gradient from the gate into the predictor.
- The CD1 rule is applied to each pair (LCD-type versus LCI-type).

**3b, unsupervised: measured edge-removal utility, frozen predictor, separate gate network.**
- **Frozen predictor F:**
  - the CD1 toy plan model, trained (2,000 steps) with RM masks and random graphs;
  - each edge is open with probability q ~ U(0.1, 1) per sample;
  - so it is calibrated under sparse graphs. Then frozen.
- **Utility:** for each training batch, with F under the all-open graph,
  r_ij = CE_j(graph without source i) − CE_j(all open), for visible i and hidden j.
  - One pass per source gives all targets: 1 + 12 passes, exact by the single-hop property (a test).
- **Gate networks** (separate from F):
  - **U-LCD:** the MLP on c as in SUP-SEP;
  - **U-LCI:** a learned constant score matrix (same loss).
  - Loss: MSE between s_ij and r_ij on the valid (visible i, hidden j) pairs, so s estimates E[r_ij | c].
- **Evaluation:** top-24 of the scores → graph → RM-CE of F under it. Also AUROC against the true graph, the gate
  swap and the null toy. The CD1 rule is applied.

**3c, straight-through with the same separation (isolates the estimator).**
- **ST-SEP-LCD / ST-SEP-LCI:** the same frozen F and separate gate networks, trained by the CD1 straight-through
  top-k estimator through F's RM-CE.
- Comparing 3b with 3c separates "estimator" from "shared trunk" as the cause of CD1's failure.

**Interpretation (fixed now).**

| 3a | 3b | 3c | reading |
|---|---|---|---|
| pass | pass | fail | the straight-through estimator was the failure; the utility estimator is viable |
| pass | pass | pass | the shared trunk was the failure |
| pass | fail | — | the measured utility is insufficient at this budget (F6) |
| fail | — | — | this gate / optimiser / budget did not recover the structure (F5, qualified by the training traces); fix the control before anything else |

### 3.5 Experiment 4: a generated-state toy (proposed; not implemented until approved)

- **The world:** the CD1 toy with the regime set by a **generated** slot (r = z_0 mod 4, z_0 uniform) instead of by
  c. The context moves only the marginals.
- **A context-only gate cannot know the partition; a state gate that reads z_0 once it is visible can.**
- **Arms:**
  - utility-trained gates reading (c) or (c, V, z_V);
  - a value-shuffled state gate;
  - ORACLE.
- **Rule** (to be frozen with its approval):
  - state-gate AUROC ≥ 0.9 on states with z_0 visible;
  - Δ(context gate − state gate) > 0 with CI lower bound > 0;
  - the value-shuffled control ≥ 0.25 worse.
- This is the identifiable-concept test of H-GD that §1.3 says the real representation cannot provide.

### 3.6 Reported for every experiment

- The execution device and the FP32 / CPU-noise conditions.
- The test record.
- A CPU re-computation on a subset if a GPU is used (as CD0).
- Which quantities are exploratory.

### 3.7 Decision rules (frozen)

- **E1 rule.** "Generated values explain dependence beyond context and mask" at state S2 if, at **both** seeds:
  - PDI_U ≥ 0.2, **and**
  - R²_sys > 0 with CI lower bound > 0.
  - Otherwise F1 or F2.
  - S3, M2, M1 and M3 are secondary.
- **E2 rule.** "Generated-state edge selection is useful" if, on **posterior plans** at state S2, at both seeds and
  for the same d ∈ {1, 2}:
  - Δ(BEST − PLAN) ≥ 0.5 with CI lower bound > 0, **and**
  - Δ(PLAN-SHUF − PLAN) ≥ 0.25 with CI lower bound > 0.
  - BEST is whichever of VIS and CTX has the lower mean loss at that seed and d. This is the conservative comparator.
  - **Label "not robust to the plan source"** if the completion evaluation does not give the same sign with CI lower
    bound > 0.
- **H-GD supported in this representation:** E1 and E2 both pass.
- **E3 rule.** The original CD1 rule, unchanged: AUROC ≥ 0.9 and LCD-type beats LCI-type (CI lower bound > 0) in the
  positive toy; in the null toy, |Δ| and |swap| within 10% of the positive toy's. Applied separately to 3a, 3b and 3c
  at both seeds.
- "Beats by ≥ x" means: point estimate ≥ x **and** 95% CI lower bound > 0.

## 4. Implementation and correctness checks (CPU; approved)

- **Code:**
  - `hrc/gd_common.py`: samplers, state maps, policies, evaluation;
  - `hrc/gd_run.py`: the Experiment 0–2 runner; CPU or GPU, refuses the GPU without an approval marker;
  - `hrc/gd_analyze.py`;
  - `hrc/gd_tests.py`;
  - `hrc/cd1_repair.py` and `hrc/cd1_repair_tests.py`: Experiment 3.
- **Correctness checks** (results in `results/hrc/gd/gd_tests.json` and `cd1_repair_tests.json`):
  - single-pass U and M2 equal the per-edge brute force;
  - maps invariant to any change of z_H (no target leakage);
  - the samplers change only the slots they fill, with keys reproducible and distinct;
  - degree matching exact, with edges only visible → hidden;
  - the M3 Monte Carlo estimate against the exact expectation;
  - the variance-component estimator recovers known components on synthetic data;
  - the one-pass-per-source utility equals the per-edge removal in the toy;
  - the gate networks are separate from the frozen predictor, which receives no gradient;
  - fresh keys; disjoint contexts.
- **Smoke runs** on ≤ 4 contexts, for timing only.

## 5. Projected compute

Recorded after the CPU smoke runs and before any full run. No full run has been made and no data has been analysed.

### 5.1 Implementation notes (recorded before data)

- **Files.** `gd_common.py`, `gd_run.py`, `gd_analyze.py`, `gd_tests.py` (Experiments 0–2); `cd1_repair.py`,
  `cd1_repair_decide.py`, `cd1_repair_tests.py` (Experiment 3).
- **SUP-SEP.** It is implemented in both forms (SUP-SEP-LCD, an MLP on c; SUP-SEP-LCI, a constant score matrix), so the
  CD1 rule can be applied to it as a pair, as §3.4 requires.
- **References for 3b / 3c.** The frozen predictor F is also evaluated under the dense, empty and true graphs
  (F-DENSE, F-EMPTY, F-ORACLE). These are descriptive and do not enter the rule.
- **Experiment 3 rule.** `cd1_repair_decide.py` imports AUROC_MIN and NULL_FRAC from `cd1_decide.py` unchanged.
  It applies the rule to each family (3a SUP, 3a SUP-SEP, 3b U, 3c ST-SEP) separately.
- **Full-run guard.** Both runners refuse a full run unless `runs/hrc/GD_RUN_APPROVED` exists.
  `gd_run.py` refuses a CUDA device unless `runs/hrc/GD_GPU_APPROVED` exists. With CUDA it also writes a ledger job
  to the main checkout's HRC ledger and stops at the approved budget.

### 5.2 Experiments 0–2 (`gd_run.py`)

**Plan forwards per seed, FULL configuration:**

| block | rows |
|---|---|
| S2 | ≈ 109.6k |
| S3 | ≈ 34.6k |
| M1 | ≈ 34.6k |
| M3 | ≈ 41.3k |
| **total** | **≈ 220k per seed, ≈ 440k for two seeds** |

**Option A, CPU only:**
- at the measured 25.7 rows/s with 4 threads, about 4.8 h per seed;
- both seeds run as two parallel processes: about 5 h wall;
- 7–9 h wall if the machine is contended (the smoke ran at 18–19 rows/s).
- No GPU.

**Option B, GPU forwards only** (sampling keyed on CPU, FP32, as in the CD0 amendment):
- at about 700 rows/s, about 0.175 h of compute for both seeds in one job, about 0.2 h with overhead;
- **requested cap 0.3 GPU-h and 8 GiB** (the expected peak is about 5 GiB, as in CD0);
- the ledger stands at 10.64 h of 16 h, so the cap would leave at least 5.06 h;
- graph construction, statistics and decisions stay on CPU;
- a CPU replay check on a subset, as for CD0: identical samples, map agreement, top-d edge swaps.

**Experiment 0 (representation audit):** CPU only, a few minutes (the 64-context smoke took 11.6 s; the full run
uses 2,048).

**Analysis (`gd_analyze.py`):** CPU only, under 30 min.

### 5.3 Experiment 3 (`cd1_repair.py`; CPU only, no GPU requested)

**Measured cost per step** (batch 256, 4 threads):

| training | s/step |
|---|---|
| SUP shared | 0.22 |
| SUP-SEP | 0.094 |
| F | 0.090 |
| U gate (13 passes) | 0.35 |
| ST-SEP gate | 0.052 |

- One run (one toy and one seed) trains two SUP, two SUP-SEP, one F, two U and two ST-SEP models, at 2,000 steps
  each: about 0.85 h of training plus evaluation, so about 1 h at 4 threads.
- Four runs (pos and null, seeds 40 and 41), two or four at a time: **about 2–2.5 h wall** (3–4 h if contended).

### 5.4 Not included

Experiment 4 (the generated-state toy) is proposed only. Its cost will be projected when it is implemented, if that is
approved.

## 6. Amendments before any full run (2027-01-01, the user's conditions 1–7)

Recorded and committed with their regression tests (`gd_amend_tests.py` → `results/hrc/gd/gd_amend_tests.json`,
all_ok) **before any full output exists**. The numerical thresholds of §3.7 are unchanged. Earlier verdicts (CD0
STOP, CD1 NO-GO, D3 NOT RUN) are unchanged, and no sealed pool is touched.

**Approved devices and budget.**
- E0 and E3 run on CPU.
- E1–2 run on the TITAN RTX: **0.3 GPU-hours total across both seeds and every retry**, 8 GiB.
- Independent CPU and GPU work run concurrently.

**A1. Combined GPU allowance.**
- Both seeds run in one process and one ledger job (`gd_run.py --seeds 40,41 --device cuda`).
- Every GD GPU job's label starts with `GD E1-2 GPU`.
- At start, the runner sums the hours of all earlier such jobs in the main HRC ledger (retries and smoke runs
  included).
  - A job not marked done counts to its last tick plus 60 s.
  - One that ticked within 5 min may still be running, so the runner refuses.
- The run stops (between chunks of seconds) when prior hours plus its own elapsed time reach 0.3 − 0.005 h. It also
  refuses to start if nothing is left.
- Units are saved as they finish, so a retry resumes and spends only the remaining allowance.
- **Phases run primary-first for both seeds:**
  - A: S2, E1-U and E2;
  - B: S3, then E1-M1 / E1-M3;
  - C: coupled M1.

  A budget stop can therefore only remove secondary outputs.
- **Tests:** accounting of earlier, crashed and live jobs; the stop condition; refusal; one allowance shared by both
  seeds' runners.

**A2. Completion randomness (audit and fix).**
- **E1-M1 (audit).** The original keys 87_101 + r were shared by every plan of a context: completion r of plan p and
  of plan q used the same random numbers. The nested estimator assumes independent draws.
  - Under shared draws, the draw effect cancels from the plan means but not from the within-cell variance.
  - So σ²_plan is biased down. In the synthetic test it is 0.00 against a true 0.25.
- **E1-M1 (fix).**
  - **Primary:** independent keys 87_700 + 16p + r (shuffled values: p = 8), with the preregistered nested
    estimator. Synthetic test: 0.25.
  - **Coupled draws kept as a secondary** (`m1c`, keys 87_101 + r), analysed with a crossed estimator.
    - `vc3_crossed`: within a context, plan × draw is a two-way random design without replication.
    - E[MS_P] = σ²_e + Rσ²_p, E[MS_R] = σ²_e + Pσ²_r, E[MS_E] = σ²_e, by the Hoeffding decomposition of
      f(c, p, u_r). So σ²_p = (MS_P − MS_E)/R.
    - Validated on synthetic data: 0.25 on coupled and on independent draws.
    - The nested estimator on the coupled draws is reported only as a bias diagnostic.
- **E1-M3.** Key 87_201 was shared by the plans of a context, so Monte Carlo noise was correlated across plans and the
  σ²_e/2 correction over-subtracted. Fixed with keys 87_210 + p (shuffled: 87_219), so the noise is independent
  across plans and contexts and the correction is valid.
- **E2 completions.** Shared keys do not bias the paired policy contrasts, because the bootstrap is over contexts,
  the independent unit. They now use the independent keys for consistency. No selection uses them.
- **Tests:**
  - coupled keys give identical completions of identical partial plans, and independent keys do not (6/6 rows
    differ);
  - the keys are distinct and fresh against `tools/splits.py`;
  - the estimator checks above.

**A3. Posterior-matched control (POSTMATCH).**
- **The confound.** On posterior plans, PLAN scores with the map at (c, z*_V), while PLAN-SHUF (kept exactly as
  specified) scores with the map of a *prior* partial plan. A PLAN advantage can therefore come from plan-specific
  dependence or from the prior/posterior mismatch.
- **The control.** POSTMATCH scores with the map at (c, z*alt_V, same V). z*alt is the posterior plan of an
  **independently sampled valid future of the same context**:
  - dev2's stored reference future 0 (`EvalSet.refs`: every draw from frame 4's wall check onward redrawn);
  - rendered with the context's glyphs and appended to the recorded frames 0–4.
- **Tests:**
  - rendering the recorded positions reproduces the recorded frames exactly;
  - the context frames and the context encoding are identical;
  - the futures and their z* differ.
- **Reported (posterior only):** Δ(POSTMATCH − PLAN) and Δ(PLAN-SHUF − POSTMATCH), each with its M2 analogue.
- **Label, not a rule change.** If the E2 rule passes but PLAN does not beat POSTMATCH (CI lower bound > 0) at both
  seeds for the passing d, the result is labelled "PLAN's advantage over PLAN-SHUF is not distinguished from the
  prior/posterior mismatch".
- **Remaining limitation.** VIS and CTX are still built from prior plans. There is no posterior-matched analogue of
  the comparator BEST.
- **Cost:** two map sets, about 8k rows per seed.

**A4. S3 shuffled-context comparison.**
- **The bug.** At S3, V differs between contexts, so the donor's CTX scores were undefined (nan) on recipient-eligible
  edges. Selection then fell back to index order. The test reproduces it: 427 non-finite eligible scores on 6
  contexts.
- **The fix.** The donor context π(c) (derangement 87_401) draws P − 1 = 3 plans (keys 87_001..003, the donor's own
  noise) **at the recipient's visibility pattern**. Its maps are computed at the donor context, and CTX-SHUF is their
  mean, so the donor and the recipient have identical V.
- **Before every selection,** each policy's score must be finite on every eligible (visible → hidden) entry, or the
  run raises.
- **VIS at S3** averages over ranking states where the edge was usable (V varies). An eligible edge that no ranking
  state had usable is filled with the mean of the defined sources of the same target. The count is recorded; it is 0
  at S2 and expected to be about 0 at full S3 size.
- **Tests:**
  - donor V equals the recipient's;
  - the donor's z1 comes from the donor;
  - the override equals the default for the recipient's own pattern;
  - every policy has 0 non-finite eligible scores;
  - the pre-amendment construction fails.

**A5. Protocol and implementation reconciled.**
- **S3 sizes:**
  - evaluation: 128 contexts (1024..1151) × 4 partial plans;
  - ranking: 128 × 2;
  - completions: 128 × 2 plans × 1 draw;
  - CTX at S3 averages the other 3 plans;
  - E1 at S3 uses the same 128 × 4.
- **S2 as specified:**
  - E1: 128 × 8;
  - E2: 256 contexts, 8 plans, ranking 256 × 4, completions 256 × 2 × 2.
- **z\*:** computed once per seed.
- **Secondary M2 policy comparison, now implemented:**
  - VIS-M2, CTX-M2, PLAN-M2, PLAN-SHUF-M2 and (posterior) POSTMATCH-M2;
  - the same evaluations and d ∈ {1, 2};
  - contrasts Δ(BEST-M2 − PLAN-M2), Δ(PLAN-SHUF-M2 − PLAN-M2), Δ(PLAN-M2 − PLAN);
  - not part of any rule.
- **Shuffled-value conditions of E1-M1 and E1-M3** (computed before, never analysed) are now reported descriptively:
  the 1 − r distance of the shuffled-value map to the context's real-plan mean, against real plans' leave-one-out
  distance.
- **Missing outputs:**
  - A rule whose primary outputs are missing at either seed (budget stop or crash) is **INCOMPLETE**: no conclusion,
    neither a pass nor a falsification.
  - H-GD is FAIL if either rule FAILs, PASS if both PASS, and INCOMPLETE otherwise.
  - Missing completion outputs give "robust to plan source: unknown".
  - In E3, a missing run makes every family INCOMPLETE.
  - Tests cover these four cases.

**A6. Qualifications.**
- F2 and F5 are reworded in §2, and the F5 row of the §3.4 table to match. Thresholds are unchanged.
- E3 now records training-loss traces for every trained network, so a failed control can be read as an optimisation
  failure or otherwise:
  - the supervision BCE;
  - RM-CE;
  - utility MSE, with the target variance and the correlation between scores and utility.

**Tests: reused and rerun.**
- **Reused:** `gd_tests.json` T2–T7 (state maps, leakage, degree matching, M3 Monte Carlo, statistics). Their code
  is unchanged.
- **Rerun:**
  - the T1 sampler check `equals_f22` (`partial_plan` gained an argument);
  - the key-freshness check, for the amended key set (174 keys);
  - `cd1_repair_tests.py` (the trainers gained traces).
- **New:** `gd_amend_tests.py`.
- **CPU smoke:** both seeds, all phases, then the analysis and the E3 decision. Plumbing only; not analysed.

**Projected cost (amended).**
- **GPU:** about 278k plan rows per seed, about 556k for both, about 0.22 h at 700 rows/s plus model loading.
  - Phase A, the primary, is about 0.1 h for both seeds.
  - If the 0.3 h allowance is reached, the coupled-M1 secondary (phase C) is the first output lost.
  - Peak memory is expected to be about 5 GiB, with an 8 GiB limit.
- **CPU:** E0 takes minutes. E3 takes about 2–3 h wall for 4 runs at 2 threads each, concurrent with the GPU job.
- **Replay check after the GPU job:** the first 8 evaluation contexts of each seed recomputed on CPU:
  - identical plans and completions;
  - map agreement;
  - top-d swaps;
  - RM-CE differences.


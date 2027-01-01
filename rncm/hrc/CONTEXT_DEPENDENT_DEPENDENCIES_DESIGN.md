# Context-dependent selective dependencies: investigation and design

- **Status:** design only (2027-01-01, branch `sd-approach-d`). Nothing here is implemented, approved or launched.
  - No GPU job, marker or training run is proposed for automatic start.
  - The one computation done while writing it is a CPU re-analysis of existing files: §2.4, `hrc/cd_bounce_precheck.py`,
    labelled exploratory and post hoc.
- **Companions:**
  - `APPROACH_D_POSTMORTEM.md` (what D1 established and its limitations);
  - `CONTEXT_DEPENDENT_EXPERIMENT_MATRIX.md` (arms, hypotheses, controls, metrics, failure conditions, compute).
- **Stance.** The hypothesis is treated as a claim to be falsified. §7 lists the reasons it may be false or
  untestable here. The first stages are cheap CPU checks designed to stop the direction early if it has no basis.

## 1. The hypothesis, stated so that it can fail

**H-CD.** At a fixed budget of open concept-to-concept edges, a plan prior that chooses its edges from the current
context (and, in a variant, from the current prediction state) predicts held-out concepts better than the best
context-independent graph of the same budget.

The gain must satisfy all four conditions:
- (a) it is larger than what the same extra parameters and computation give when they cannot choose edges;
- (b) it disappears when the chosen edges are given to the wrong context;
- (c) it is not explained by moving the edge *count* between contexts;
- (d) it comes with edge choices that change when, and only when, the prediction problem changes.

Each condition has its own control (§4, §6). H-CD is not supported by a training-loss improvement, a held-out RM-CE
improvement alone, or gates that merely vary across contexts.

## 2. Q1: what is mathematically different between a fixed and a context-dependent graph?

### 2.1 Definitions

**Setting.** 24 slots; context c; hidden set H and visible set V = H^c; codes z. A parent-restricted predictor for a
hidden target j uses only the visible parents z_{P_j ∩ V}. For an ideal predictor with parent set P, the expected
loss is:

  ℓ_j(c, V, P) = E[ −log p(z_j | c, z_{P ∩ V}) | c, V ].

**Budget.** Σ_j |P_j| ≤ k (k = 110 at ρ = 0.20). The four graph classes at the same budget:

| class | parents chosen from | population loss |
|---|---|---|
| fixed | nothing (one graph) | L_fix(k) = min_P E_{c,V} Σ_{j∈H} ℓ_j(c, V, P_j) |
| context-dependent | c | L_cd(k) = E_c min_{P(c)} E_V Σ_{j∈H} ℓ_j(c, V, P_j(c)) |
| state-dependent | c and V (which slots are hidden, **not** their values) | L_sd(k) = E_{c,V} min_{P(c,V)} Σ_{j∈H} ℓ_j(c, V, P_j(c, V)) |
| dense | all | L_dense = E_{c,V} Σ_{j∈H} ℓ_j(c, V, all) |

**Ordering.** Because E[min] ≤ min E:

  **L_dense ≤ L_sd(k) ≤ L_cd(k) ≤ L_fix(k)** for ideal predictors.

**The quantity H-CD is about:**

  Δ_cd(k) = L_fix(k) − L_cd(k) ≥ 0.

It is the gap between "the minimum of the expectation" and "the expectation of the minimum". It is zero exactly when
one parent set is (near-)optimal for almost every context. So:
- H-CD is true in the population **only if the best budgeted parent sets genuinely differ across contexts**;
- it can only ever close part of the fixed-to-dense gap.

### 2.2 Consequences that bound what can be found

1. **Headroom.** At ρ = 0.20 the trained fixed measured graph (MEAS) is 3.43 nats (s40) and 3.19 nats (s41) above
   DENSE in RM-CE (D1). For ideal predictors, no graph of the same budget can gain more than this.
   - DENSE is not a strict bound for *learned* models: a restricted model could generalize better.
   - But the infinite training stream (§5.1) makes that unlikely to matter.
   - The budget only binds where MEAS loses to DENSE, so Δ_cd should be larger at lower density. ρ = 0.10 must be
     measured too.
2. **The dense model already selects softly.** Inside its open edges, a fixed-graph model already weighs parents by
   context and by value: attention weights depend on c and z_V. A fixed graph restricts only the **support**.
   - A context-dependent graph adds one ability: changing the support under a binding budget.
   - If the budget does not bind, Δ_cd → 0, whatever the "true" structure.
3. **Finite learning can reverse the population ordering.**
   - A context-dependent model must learn conditionals for many parent sets, and each edge is used in only some
     contexts, so it has fewer effective samples per conditional.
   - Δ_cd > 0 in the population does not imply that a model trained for 1,000 steps realizes it.

### 2.3 Prediction state: an effect that must not be mistaken for context dependence

- Under random visibility, an open edge i → j into a hidden j carries information only when i is visible. In D1
  that held for **34%** of such edges, for every graph (postmortem §3.3, limitation 7).
- A graph that may depend on V can therefore gain a great deal by pointing its budget at visible sources. This needs
  **no context information at all**: a fixed global ranking of edges, restricted to visible sources, does it.
- Consequences for the design:
  - the state-dependent variants must be compared against that rule (arm VIS);
  - budgets must be reported both **nominally** (open edges) and **effectively** (open edges from visible sources to
    hidden targets).

### 2.4 Leakage

- The gates must never read the **values** z_V. If they did, the gate pattern itself would carry information about
  z_V to every target: 23 binary choices per target is up to 23 bits. The "sparse" model would then be dense in
  disguise.
- Gates may read:
  - c, which every concept query already reads densely;
  - V, the mask pattern: which slots are hidden, not their codes;
  - the target identity j.
- The same rule applies to any **oracle**. A per-context graph chosen from the dependence map at the *true* codes z*
  uses the target's own information: it is a leaky upper bound and must be labelled as one. The leak-free oracle uses
  codes sampled from the model's own prior given c.

### 2.5 Evidence available now (none of it establishes H-CD)

| evidence | what it shows | why it does not establish H-CD |
|---|---|---|
| S1 learned gates (§14.7) | collapsed to density 0 within 200 steps; p_open SD over contexts exactly 0 | no information about context dependence: the gates closed before they could vary |
| exploratory dependency map on HRCe2 (128 contexts) | per-context top-10% share 0.47 versus 0.37 for the mean matrix (s40, coarse→coarse); the top edge equals the global top edge in only 5–30% of contexts; CV of strong edges about 1 | a different model (HRCe2, not SD); intervention sensitivity at the true codes (value-dependent); per-context top-k shares are inflated by in-sample selection even under pure noise |
| **CPU re-analysis, this design** (`results/hrc/cd_design/bounce_precheck.json`) | (1) A context's own top-110 edges hold 0.79 / 0.69 (SDd) and 0.92 / 0.92 (D1 DENSE) of its dependence mass, against 0.56 / 0.51 and 0.69 / 0.73 for the context-mean top-110. (2) Total dependence versus ground-truth determined frames (Spearman): SDd −0.26 [−0.37, −0.14] (s40) and −0.21 [−0.32, −0.09] (s41), the expected direction; **D1 DENSE +0.01 [−0.18, 0.20] and +0.01 [−0.16, 0.19]**, no relation after RM-CE training. (3) Ground truth varies little: in 76% of contexts both digits bounce inside the window, 22% one digit, 1–2% none | (1) is at z* (leaky) and in-sample, an upper bound. (2) is weak, and absent in the model this project would build on. (3) means this simulator offers little structural variation to select between |
| D1 DENSE after training | Jaccard(top-110, MEAS) = 0.47 / 0.57 | the dependence structure moves with training, so a graph measured before training is already partly stale: a fixed-graph weakness, not evidence for H-CD |

**Domain fact that shapes everything below.**
- In noise-coupled SM-MNIST the two digits move **independently**. All randomness enters at wall bounces: a new
  random velocity pointing away from the wall. A digit's future is fully determined by the context until its first
  bounce (`EvalSet.graphs[c][d]["first_bounce"]`).
- The ground-truth dependence structure of the *future* is therefore context-dependent in one specific way: which
  digit is uncertain, and from when.
- There is no digit-to-digit interaction. Dependence between variables describing different digits is zero in every
  context.
- The concept slots are **not** object-aligned: codes mix both digits (probe results).
- So the ground truth in *slot space* is blurred. It also varies little (76% of contexts have both digits
  stochastic).

## 3. Q2: what the current GateNet can represent, and what stops it

`hrc_sd.GateNet`:

  α_ij(c) = w · tanh(W_c h̄(c) + e_i^src + e_j^dst) + b_ij,

hard-concrete gates during training, thresholded gates at evaluation.

**What it can represent:**
- any fixed graph, through the bias b_ij;
- context effects that are edge-specific, through the tanh nonlinearity over a shared 64-dimensional context vector
  combined with source and target embeddings.
- In principle, therefore, a context-dependent graph.

**What prevents genuine context-dependent selection:**

1. **Input.** h̄(c) is the **detached mean** over the 320 context tokens of (ctx_proj(c_t) + pos_t + type).
   - ctx_proj is linear, and the positional term averages to a constant.
   - So h̄(c) is a linear function of the *spatially averaged* context latents.
   - Where the digits are, and how they move (what decides when each bounces), is largely averaged away.
   - Because of the detach, the gate cannot shape these features.
   - Whether the pooled latents even contain bounce timing is an empirical question (CD0 input check, §6).
2. **No prediction-state input.** The gate cannot see V, so it cannot move budget towards visible sources (§2.3).
3. **No per-context budget.** Independent per-edge gates with an average-density price (S1) or constraint (D3) let a
   context-dependent gate trade edge *count* between contexts. That is a different mechanism from choosing *which*
   edges, and it needs its own control (CNT).
4. **Optimization.**
   - With S1's per-edge L0 price the gates collapsed: each edge's individual value is below the price because
     redundant edges cover for each other.
   - D3's Lagrangian controller oscillated in its CPU test (density 0.33 → 0.04 → 0.35 …).
   - Hard-concrete gradients for closed edges are weak and noisy.
   - w starts at 0, so the gate starts context-independent and has to learn context use against that noise.
5. **No diagnostics.** S1 reported only the SD of P(open) over contexts. Nothing tested whether the gate variation
   was specific to the context, aligned with the ground truth, or useful.

**Design consequences for any new gate:**
- a **budget by construction**: exactly k open edges per context, top-k with a straight-through or relaxed top-k
  estimator. No price and no Lagrangian.
- a context representation that keeps spatial information and receives gradients. Proposed: a **context-only
  pre-pass**, the gated plan forward with every concept edge closed (the EMPTY graph), whose concept-query states
  h_j(c) feed the gate scores s_ij = f(h_i(c), h_j(c)). It reads no code value, so it is leak-free, and it costs one
  extra plan pass.
- an optional V input (mask pattern only) for the state-dependent variant.

## 4. Q3: distinguishing context-dependent structure from more parameters or computation

**Every learned arm reports:**
- parameters;
- FLOPs per plan pass;
- plan passes per prediction;
- nominal and effective edges.

**Controls:**

| control | what it holds equal | what it removes | a pass requires |
|---|---|---|---|
| **LCI**: learned context-independent graph | the same gate network and top-k budget; context input replaced by a learned constant (same parameters) | the ability to depend on c | LCD better than LCI |
| **LCD-shuf**: gate reads another context of the batch (random derangement), in training and at test | parameters, computation, the marginal distribution of gate inputs | the information linking the gate to *this* context | LCD better than LCD-shuf |
| **LCI-PP**: the context pre-pass is computed, but its states enter the plan pass as extra context tokens, not as gate scores; graph learned context-independent | the extra pass and its parameters | the ability to *choose edges* with that computation | LCD better than LCI-PP (otherwise the gain is extra depth, not selection) |
| **CNT**: global edge ranking, with a context-dependent number of edges per target copied from LCD's per-context counts | the count allocation of LCD | the choice of *which* edges | LCD better than CNT |
| **test-time gate swap**: LCD evaluated with the gates of another context | the trained model | context-specific gating at test time | a swapped LCD must get worse |
| **K-cluster graphs**: one fixed graph per context cluster (K = 4), clusters and graphs from discovery contexts | a few discrete graphs | continuous context dependence | reported, not gating; tells whether a handful of graphs suffices |

The random-graph references repeat Approach D's, with the single-draw limitation removed:
- MEAS, the fixed measured graph;
- RANDB, **3 block-matched draws per seed**;
- DENSE, the expressive ceiling;
- EMPTY, the floor.

## 5. Q4: improving prediction, not merely training loss

### 5.1 Training loss is a valid estimate here; selection and the distribution are the risks

- Training draws fresh videos from the simulator stream (`simcoupled.Source`), so the training loss on a new batch is
  an unbiased estimate of the expected loss *on the training distribution*. Classic sample overfitting is not the
  main threat.
- The threats are:
  1. choices (graphs, clusters, thresholds) made on the contexts later used to evaluate them;
  2. gains that do not transfer beyond the training distribution;
  3. gains on prediction states that generation never uses;
  4. gains in RM-CE that do not reach the intended codes (argmax versus samples, postmortem §3.3, limitation 6).

### 5.2 Tests

1. **Fresh evaluation pool.** Every dev2 range is now used (D0, D0b, D). A confirmatory stage needs a new pool,
   `dev3`:
   - a new seed in `tools/splits.py`, grep-checked to appear nowhere else in the repository;
   - built like dev2 (2,048 contexts, 64 references, 16 simulator samples);
   - confirm2, confirm3 and the Study 1 pool stay sealed.
   - Graphs, clusters, rankings and the ρ choice come from dev2 only.
2. **Held-out digit pairs.** The simulator never shows the five held-out class pairs ({0,7}, {1,8}, {2,5}, {3,9},
   {4,6}) together in training videos.
   - The dependence structure should not depend on digit identity. A gate that keys on identity (a nuisance) will not
     transfer.
   - Report LCD − LCI on held-out-pair contexts separately.
3. **Determined-future contexts** (`det2`, an existing dev pool of contexts with fully determined futures). No concept
   dependence should be needed there:
   - the EMPTY − DENSE gap should shrink;
   - a state- or context-dependent gate should gain nothing.
   - A gain on det2 would indicate something other than structure.
4. **Generation-relevant prediction states.** Report the f22-pattern conditional CE, the states the sampler actually
   visits, beside RM-CE.
5. **One primary contrast, frozen before data.** The preregistration of any GPU stage names it. Every other number is
   secondary.

## 6. Q5: controls for whether learned dependencies are meaningful

**"Same prediction problem, different context".** The simulator lets us build context pairs whose ground-truth
structure is known to be equal or different. A generator built on `simcoupled.simulate` and the existing renderer
would be needed; feasibility must be confirmed in the tools stage.

| pair type | construction | ground truth | prediction if H-CD holds |
|---|---|---|---|
| **P-NUIS** | same positions and velocities, different digit glyphs (classes) | identical stochastic structure | gates nearly unchanged: high Jaccard(G(c), G(c')) |
| **P-SWAP** | exchange the two digits' glyphs, same trajectories | identical structure, relabelled objects | total gate pattern nearly unchanged (slots are not object-aligned, so no exact permutation is expected) |
| **P-STRUCT** | same glyphs and positions; one digit's velocity changed so that its first bounce moves into or out of the window | structure changes for that digit only | gates change more than under P-NUIS, and the edges that change are those whose leak-free dependence changes in DENSE |

**Metrics:**
- **gate selectivity index:** E[1 − Jaccard | P-STRUCT] − E[1 − Jaccard | P-NUIS] > 0, CI over pairs;
- **alignment:** Spearman correlation between the per-edge gate change and DENSE's leak-free dependence change across
  P-STRUCT pairs;
- **decodability:** ground-truth bounce features (first-bounce times) should be decodable from LCD's gates on held-out
  contexts better than from LCD-shuf's gates, and better than nuisance features (digit classes) are.

**Limits of these tests:**
- Gates could change for P-STRUCT pairs because the context *looks* different, not because the structure changed.
  P-NUIS is matched for visual change only roughly.
- Slots are not object-aligned, so "the right edges" is defined relative to DENSE's own dependence, not relative to
  objects.
- They test *appropriateness*, not benefit. The RM-CE contrasts of §4 test benefit.

## 7. Why this direction might fail

1. **No exploitable structure.**
   - This simulator varies little in structure (76% of contexts have both digits stochastic).
   - The trained DENSE plan prior's dependence shows **no** relation to the ground-truth determined future (§2.5).
   - If Δ_cd is near 0 for this representation, no gate can find a gain. CD0 measures this first.
2. **Small headroom.** At ρ = 0.20 the total room above MEAS is about 3.2–3.4 nats. After subtracting what the
   controls also capture (LCI, VIS, CNT), the specific context effect may be below 0.5 nat.
3. **Soft attention already does it.** The gain from changing the support may be negligible next to context-dependent
   attention within a fixed support (§2.2).
4. **Optimization.**
   - S1's gates collapsed and D3's controller oscillated.
   - Top-k with straight-through estimators has biased gradients, and the gate may converge to a context-independent
     solution (w → 0 or equivalent).
   - Seen in the toy (CD1) first, this is cheap; seen in CD2, it costs GPU time and tells us nothing.
5. **The representation decides what can be found.** The frozen concept encoder fixes the codes, and their dependence
   is what it is. A context-dependent gate cannot create structure the codes do not have. Unfreezing the encoder would
   reopen the co-adaptation risk that Approach D closed.
6. **Measurement artefacts.**
   - Per-context dependence maps are noisy, and at the true codes they are leaky.
   - Per-context top-k selection on noisy maps looks "specific" even under pure noise.
   - CD0 therefore requires split-half reliability and a leak-free estimator.
7. **Code mismatch.** The RM-CE targets (argmax z*) differ from the decoder's inputs in 29–40% of slots. A
   predictive gain may not reach the codes that generation uses.
8. **No generative payoff in this domain.** EMPTY generates as well as DENSE (S1, D1).
   - Even a clean predictive H-CD result would say nothing about videos here.
   - A generative claim needs a plan-sensitive decoder (to be shown) or a domain with interacting objects (S4).
9. **Flexibility.** Many arms, metrics and densities invite selective reporting. Any GPU stage needs one frozen
   primary contrast and a frozen density.
10. **Two seeds.** As in D, two replications of a whole pipeline; small effects will not be distinguishable from
    seed-to-seed variation.
11. **Budget trade-off.** The HRC ledger has 5.44 h below its 16 h cap. A full CD2 + CD3 (§9) leaves about 3.2 h, and
    S4 (about 4 h, not approved) would no longer fit. Choosing this direction is choosing it over S4.

## 8. Stages and gates (details in the matrix)

1. **CD0: CPU, untrained, exploratory.** Does exploitable context-dependent structure exist in the trained D1 DENSE
   model? Each item below is computed at ρ = 0.10 and 0.20, at both seeds, on 256 contexts:
   - **(i) leak-free dependence maps:** codes sampled from the model's prior, two independent samples;
   - **(ii) split-half reliability** of per-context deviations from the mean map;
   - **(iii) masking comparison:**
     - global top-k (rankings from a disjoint context set);
     - leak-free per-context oracle top-k;
     - the oracle graph of a *different* context (shuffle);
     - count-matched global ranking;
     - K = 4 cluster graphs;
     - the visibility rule (global ranking restricted to visible sources);
   - **(iv) input check:** a linear probe predicting first-bounce times from GateNet's pooled input h̄(c) versus from
     the pre-pass states.
   - **GO** only if:
     - the leak-free oracle beats the global graph by ≥ 1.0 nat with CI lower bound > 0, **and**
     - it beats the shuffled oracle by ≥ 0.5 nat with CI lower bound > 0,
     - at both seeds at the same ρ, **and**
     - split-half reliability r ≥ 0.3.
   - Otherwise: **stop**, and report "no exploitable context-dependent structure in this representation". These rules
     are fixed here, before CD0 is run.
2. **CD1: CPU toy.** A small categorical model with a known context-dependent graph, plus a null toy with one fixed
   graph and context effects on marginals only.
   - Trains LCI, LCD, LCD-shuf and CNT with the real objective and gate code.
   - **GO** only if:
     - in the positive toy, LCD recovers the true graphs (AUROC ≥ 0.9) and beats LCI;
     - in the null toy, LCD does not beat LCI or LCD-shuf and the gate-swap effect is about 0.
   - Otherwise the method cannot tell structure from noise: redesign before any GPU request.
3. **CD-tools: CPU.**
   - the dev3 pool;
   - the counterfactual pair generator;
   - the top-k gate with a context pre-pass;
   - the arms of §4;
   - CPU tests: leakage, budget exactness, reproduction of D1's fixed-graph arms bit-for-bit (allowing their reuse),
     identical budgets.
4. **CD2: GPU, needs a preregistration and approval.** Training and RM-CE evaluation on dev3 of the §4 arms at the
   frozen ρ, with gate-swap, pair and decodability diagnostics.
5. **CD3: GPU, only if CD2 passes, with separate approval.**
   - First a plan-sensitivity check: realizing another context's plans with the common decoder. If generation ignores
     plans, stop: no generative test is possible here.
   - Then generation non-inferiority of LCD against DENSE and MEAS.

## 9. Compute (union GPU-hours; estimates from D1 measurements)

**Measurements used:**
- training: 530 s per pair of 1,000-step runs, so about 0.074 h per run when paired;
- RM-CE evaluation: about 0.018 h per arm-seed;
- generation evaluation: about 0.022 h per arm-seed;
- one dense plan pass on the CPU (batch 32, 4 threads): 1.75 s, so a 300-pass dependence map costs about 16 s per
  context.

| stage | GPU h | CPU |
|---|---|---|
| CD0 | 0 | about 10 CPU-h: leak-free maps, 2 samples × 512 contexts × 2 seeds, plus masking; about 5 h wall with both seeds in parallel |
| CD1 | 0 | 1–2 CPU-h |
| CD-tools | 0 | dev3 build (to be measured on 64 contexts first), tests |
| CD2 (full) | 1.12 training (14 runs: LCI, LCD, LCD-shuf, CNT, LCI-PP, 2 extra RANDB draws, × 2 seeds; about +15% per step for the pre-pass) + 0.55 evaluation (22 arm-seeds including the reused D1 arms on dev3) = 1.67; **cap 2.0 with margin** | scoring |
| CD2 (minimal: no extra RANDB draws) | about 1.5 with margin | |
| CD3 | 0.02 plan-sensitivity + about 0.27 generation | scoring |

- **Total if every stage runs:** about 2.3 h, leaving about 3.2 h of the 16 h cap.
- **Total if CD0 or CD1 stops the direction:** 0 GPU-h.

## 10. Recommendation

- **Approve only CD0 and CD1**: CPU, no GPU, no training of the real model.
  - CD0 decides, with rules fixed above, whether this representation has any context-dependent structure worth
    selecting.
  - CD1 decides whether the proposed controls can tell such structure from noise.
- Prepare CD2's preregistration only if both pass.
- **Close D3 as not run.** Its question is answered more cleanly by the LCI arm (budget by construction, no
  Lagrangian).
- Decide explicitly between this direction and S4 for the remaining 5.44 h. The evidence in §2.5 gives a
  **low prior** that this representation has exploitable context-dependent structure.

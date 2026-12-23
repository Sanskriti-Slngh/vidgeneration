# R-NCM v2: critical review of the proposal and revised architecture

2026-12-23. Status: **plan only. Nothing is implemented or run.** The input is `../../research_proposal.md`, called "the proposal" below. Prior work: `LITERATURE.md`. Our own earlier evidence: `../ncm_bidir/REPORT_adaptive.md`, `../ncm_bidir/results/REPORT.md`, `../ncm_mac/results/`, `../ncm_revisable/pilot/REPORT.md` and `../ancm/DESIGN.md`.

---

## Part A. Critical review of the proposal

### A1. The diagnosis is half right

**What it says.** In a residual hierarchy q_k = Q_k(z − Σ_{j<k} q_j), a coarse code has no meaning of its own. Revising it changes what every finer residual means, so "70/20/10 → 85" cannot be undone locally.

**What is right.** In a residual tokenizer the decoder sees only the *sum*. Our own tokenizer (`tok_joint`) uses only 58 of its 1,024 codebook entries at level 0 and 587 at level 1, against all 1,024 at every finer level. The coarse levels carry little, and InfinityStar reports the same imbalance (its stochastic-quantizer-depth fix).

**What does not follow.** Our evidence does not say that the residual structure is *why* revision failed. Three findings point elsewhere.

1. **ncm_bidir, gate G4.** Revision *with* the finer levels visible was no better than **blind** revision (0.484 vs 0.484 at level 0; 0.245 vs 0.236 at level 1).
   - Almost all of the teacher-forced gain was available without upward information.
   - That gain is what any re-sampling with more compute would give. It does not depend on cross-scale structure.
2. **Gate V.** A learned value had held-out AUROC 0.52. In the exploratory diagnostic, linear and logistic models reached 0.58–0.65, which is no better than edit size (0.63).
   - The system could not tell *which* concept was wrong.
   - A non-residual tokenizer changes what a code means. It does not, by itself, create a signal that marks errors.
3. **"A beneficial candidate existed at 38% of positions."** This is weaker evidence than it looks.
   - "Beneficial" was measured against one target: the recorded future, or the nearest of 16 valid futures.
   - With a stochastic target, choosing the best of several alternatives after the fact always finds some that move *toward* that target by chance.
   - The alignment analysis agrees. The true-reward AUROC was 0.919, but 62% of edits with r > 0 were not beneficial.
   - So the 38% is mostly **selection after the fact among valid alternatives**, not a store of correctable errors.

**Consequence.** The proposal assumes that errors exist, can be detected, and can be fixed locally by a better representation. Only the first part is shown, and the second is contradicted. A revised plan must first test **where generation errors come from** (experiment E2) before building a mechanism to fix them.

### A2. When can revision help at all?

Suppose an autoregressive model over levels were exact: p(c_0) p(c_1|c_0) … p(c_K|c_{<K}).
- Then sampling coarse-to-fine draws exactly from the model's joint distribution.
- Revising c_0 after seeing c_1 cannot improve the sample *in distribution*. Any change that improves single samples against some criterion must change the distribution.
- The ncm_bidir revision did change it: its diversity fell.

Revision can therefore help only by repairing an **approximation**. There are two candidates.

**(i) Parallel decoding within a level.**
- NCM samples all codes of level k at once from Π_i p(c_{k,i} | c_{<k}), a product of marginals.
- That is exact only if the codes within the level are conditionally independent given the coarser levels.
- The incoherence it creates (one object's codes disagreeing) is exactly what Gibbs-style re-sampling *conditioned on the rest* repairs, without moving the target distribution.

**(ii) Model error and exposure bias.**
- The model never saw its own imperfect coarse codes in training.
- Known fixes: training-time corruption (Infinity BSC, our NCM's uniform conditioning corruption, TensorAR), student-forced post-training (SAR), and remasking samplers (ReMDM).

Neither repair requires information to flow from fine to coarse. Upward feedback is useful only if the finer levels *detect* an inconsistency that the coarse level could not see. The G4 result (full ≈ blind) says that in our setting they did not.

**Revised claim.** Revision is worth keeping only as a **distribution-preserving resampling kernel**. Its value is measured against simply giving the forward sampler more steps at matched compute. Upward feedback is a separate hypothesis, tested by the blind ablation.

### A3. Influence masks: side channel or old idea

There are two ways to build a mask m_i.

**From the target video**, for example encoder attention maps passed to the decoder.
- The mask is a continuous, unquantized channel: shape, position and timing travel outside the discrete code.
- At generation time the generator must then also produce the masks. They become part of the token, and its capacity is no longer controlled.
- The proposal itself names this risk.

**From the code** (plus permitted context).
- The mask is the decoder's alpha compositing, Σ_n o_n·softmax(m_n), as in Slot Attention, SAVi and PlaySlot (Eq. 4).
- That is safe, but not new.

Further problems:
- Masks on the 256 finest tokens are just patches.
- Without pretrained features (DINO), slot masks are known to fail on textured scenes (SlotFormer, FORCE). Our no-download constraint rules those features out for the real-video stage.

**Decision.**
- Masks are kept only as a code-derived **competition variant** (Q-m). They must earn their place in E3.
- Influence is *measured*, without any side channel, by the decoder's sensitivity: swap one token and record the space-time extent of the pixel change.

### A4. Intervention training: the extra supervision is the confound

The factorial scheme A/B/C/D (two independently controlled bounces; compose A's shared part with B's and C's changed concepts to reconstruct D) has four problems.

1. **It is extra supervision that the baselines never see.** Coupled simulator pairs encode "these two videos differ only in one exogenous draw". A gain could come from more data, from the pairing, or from the pairing's *causal* coupling.
   - Fix: two controls. **Q-unpaired** gets the same videos with no pairing. **Q-randpair** gets pairs that share the context but not the noise.
2. **The composition A + B + C → D assumes the two events' effects combine independently.**
   - In SM-MNIST that holds exactly, because digits never interact and are rendered additively. But there the problem is easy: a per-digit token split is already modular.
   - Once objects interact (collisions), changing event 1 can create, remove or move event 2. Then D is not a composition of B's and C's changes.
   - Fix: the *training* target is always the **simulator-rendered counterfactual**, as in CoPhy, never a composition. Composition is kept only as a *test* in the non-interacting world.
3. **Learned token-to-event matching** is IIT's hand-chosen alignment Π made learnable. It is a discrete assignment problem with no gradient.
   - Fix: Locatello-style **adaptive selection**. The tokens whose pre-quantization embeddings differ most between the members of a pair are treated as changed; the rest are averaged.
   - This needs no matching module and no event labels.
4. **There is no route to real video.** Simulator pairs do not exist for BAIR or Kinetics.
   - Fix: on real video the paired loss is replaced by **temporal sparse-change pairs** (adjacent clips; Klindt et al.) or **whole-concept masking** (C-JEPA). Both are labelled exploratory. Any claim on real video must hold without simulator pairs.

There is also a deeper issue: **why would intervention training improve generation rather than control?**
- The proposal does not say. Force Prompting and C-JEPA suggest the usual outcome is better *control* or *reasoning*, with unchanged sample quality.
- We propose one specific link (H1, below) that makes a falsifiable prediction. Without it, a positive E3 result supports only a controllability paper.

### A5. One shared transformer with a joint loss: documented failure modes

**Shared weights for forward prediction and revision.**
- Our G3 failed this way. A2's forward cross-entropy was 1.1–4.1% worse than the matched no-revision fine-tune.
- Fix: no separate revision objective. Next-level prediction becomes a *special case* of one any-order masked objective (§B3), and a forward-only gate protects it (E2, gate F).

**The joint loss λ1…λ5 sends prediction and revision losses into the tokenizer.**
- EOSTok: next-token loss collapsed code usage from 99.8% to 51.8%.
- REPA-E: without a stop-gradient the latents collapse.
- Fix: staged training. The tokenizer gets only reconstruction, quantization and (where tested) swap losses. A predictive regularizer is one stop-gradient-controlled ablation (E6b).

**Five λ weights invite exactly the tuning the user ruled out.** Fix: every loss weight is fixed in advance from the defaults of the cited method, and none is swept.

### A6. RL controller: removed

- There is no signal that tells good edits from bad ones (gate V), and the adaptive-schedule study on Wan found almost no per-clip benefit (`../bottleneck/schedules/REPORT.md`).
- The EXPAND / REVISE / SPLIT / RESAMPLE / STOP policy is dropped from this roadmap.
- It can return only if E5 shows that *some* choice of what to revise beats random choice by a clear margin, held out (DECISION_TREE.md, node D5).

### A7. Evaluation targets in the proposal

The proposal's absolute targets (motion −10%, physical violations −20%, identity +3 points, diversity ≤5% worse, unintended changes −30%) were set before any baseline had been measured under the new protocol.

The revised criteria are:
- *relative to matched baselines*;
- with **validity-aware** metrics: a generated future is scored against the *set* of legal futures, never against the recorded one;
- with power fixed from E2's measured seed spread (EXPERIMENT_ROADMAP.md §0).

### A8. What survives

| component | verdict | why |
|---|---|---|
| Learned query groups | **kept**, as arm Q, and tested against a fair residual A* (same bits, stochastic quantizer depth) | Not novel, but the cleanest way to give coarse tokens a meaning of their own. It must beat a fixed residual tokenizer, not a crippled one |
| Influence masks | **demoted** to the code-derived variant Q-m, plus a decoder-sensitivity *measurement* | Side-channel risk; known mechanism |
| Intervention training | **rebuilt**: adaptive swap consistency on noise-coupled simulator pairs, with unpaired and random-pair controls; composition only as a test | Removes the matching module and the additivity assumption; isolates the pairing |
| Integrated revision | **rebuilt**: one any-order masked generator; revision is Gibbs re-sampling; tested against more forward steps, blind re-sampling, greedy revision and SAR | Distribution-preserving; makes the G3 failure mode testable; isolates upward feedback |
| Joint loss | **split** into stages; no generation loss into the tokenizer except in one controlled ablation | Collapse risk |
| RL | **removed** until node D5 | No signal |
| Factorial dataset | **kept**, built on a noise-coupled simulator whose marginal distribution equals our SM-MNIST | Exact coupling and an exact validity oracle; earlier checkpoints stay comparable |

---

## Part B. Revised architecture (R-NCM v2)

### B1. Hypotheses: each is falsifiable and maps to an experiment

**H1, factorization (the generation claim).**
- A parallel discrete video generator loses quality because tokens decoded together are not conditionally independent.
- Tokens trained to change one at a time under single interventions (swap consistency) have lower within-level dependence D_g at equal reconstruction. So they lose less to parallel decoding.
- **Signature:** the gain over controls is largest at one decoding step per level and shrinks as the steps per level grow.
- Tested in E2 (is there a gap at all?) and E4.

**H2, revision.**
- Gibbs re-sampling of drafted tokens, conditioned on all other tokens including finer ones, improves physical validity and identity at matched inference compute, without loss of coverage.
- Upward feedback is supported only if Gibbs re-sampling beats **blind** re-sampling, which regenerates from that level down without seeing the old finer tokens.
- Tested in E5.

**H3, control.**
- Swap-trained concepts allow single-event edits with fewer unintended changes than region re-masking in baselines, under noise coupling.
- Tested in E3 (tokenizer level) and E4/E7 (generation).

If H3 holds and H1 fails, the result is a **controllability** contribution (DECISION_TREE.md, node D3c).

### B2. Data: noise-coupled SM-MNIST (stage S)

**The generator.** A new `rncm/simcoupled.py`.
- 64×64, two 32×32 MNIST digits, integer velocities in [−4, 4], and the same wall rules as `ncm_mac/src/data.py::make_batch`.
- The difference: every exogenous draw is indexed. Draw (video v, digit d, bounce k) comes from a counter-based generator keyed on (seed, v, d, k), instead of one shared stream consumed in wall-hit order.
- E0 checks that the **marginal distribution is the same** as `make_batch`: the χ² test on (dx, dy) after a bounce and the bounce-time statistics must pass. If they do, every earlier checkpoint and FVD reference (`real_i3d_test2048.npy`) stays comparable.

**Splits.**
- train: MNIST train digits, seed 0 onwards, generated on the fly;
- val: MNIST test digits, seed 1234;
- dev-test: seed 2468, used for every decision;
- **final test: seed 4321, opened once per stage**, after that stage's preregistered decisions are made.

**Pairs.** Each pair has a base video x^a with noise table ε.
- The partner x^b uses ε with exactly one entry redrawn: entry (d, k), for a bounce k whose time t_k falls in the generated window (frames 5–14).
- The two videos are identical until t_k. After it, only digit d differs.
- Its later bounces reuse ε entries (d, k+1, …), so they are coupled too.

**Factorial quadruples** (tests only):
- A: base;
- B: event (d1, k1) redrawn;
- C: event (d2, k2) redrawn;
- D: both redrawn.

**Validity oracle.** `probe.Truth`, `_graph` and `legal_distance` give, per context, the set of legal futures. `diversity.true_futures` samples it.

### B3. Tensor shapes

The shapes below assume batch B. Clips have 15 frames: 5 of context (frames 0–4) and 10 generated (frames 5–14).

#### Tokenizer A*: residual baseline, matched bits

| stage | shape | notes |
|---|---|---|
| input | x_tgt (B, 10, 64, 64) | |
| encoder | existing `tokenizer.Encoder` (conv), d_lat = 64 → h (B, 64, 10, 8, 8) | |
| quantizer | `MultiscaleResidualVQ3D`, schedule (T, H, W) = (1,2,2), (1,4,4), (4,4,4), (4,8,8) | 4 + 16 + 64 + 256 = **340 codes**, VQ 1,024 each with EMA, Φ convs as in `tok_joint` |
| stochastic quantizer depth | levels > g dropped with p = 0.5, g uniform | InfinityStar's fix; makes the coarse levels carry information |
| decoder | existing `tokenizer.Decoder` | |
| loss | 10 × BCE + VQ commitment β = 0.25 | as `tok_joint` |

#### Tokenizer Q: learned query groups, same bits

| stage | shape | notes |
|---|---|---|
| encoder | as A* → h (B, 64, 10, 8, 8) → 640 feature vectors, Linear 64 → 192, plus Fourier space-time position | |
| queries | 340 learned queries (B, 340, 192) in groups G0..G3 of 4/16/64/256 | |
| query transformer | 2 layers, width 192, 4 heads. Each layer: queries self-attend block-causally (group g sees groups ≤ g), then cross-attend to the 640 features | |
| quantizer | per-token VQ, 1,024 codes, EMA, dimension 192 → 32 → 192 (factorized lookup) | Same quantizer family and code count as A*, so the bit count is identical: 340 × 10 bits |
| nested dropout | with p = 0.5, groups > g are replaced by a learned [DROP] embedding, g uniform | FlexTok / VideoFlexTok; the counterpart of A*'s stochastic depth |
| decoder | 640 position queries cross-attend to the 340 dequantized tokens (2 layers, width 192), then Linear 192 → 64 → (B, 64, 10, 8, 8), then the existing conv `Decoder` | |
| loss | as A* | |

#### Tokenizer Q-m: code-derived competitive masks

Q-m is the same as Q, with two changes:
- the encoder's cross-attention normalizes over the *queries within a group* (slot-attention competition, 3 iterations);
- the decoder composes per group: f(p) = Σ_g Σ_{i∈g} softmax_i(α(e_i, p))·v(e_i, p).

α and v are 2-layer MLPs on the token embedding e_i and the Fourier position p. The masks are a function of the codes only.

#### Tokenizer Q-swap: Q plus adaptive swap consistency on pairs

For a pair (x^a, x^b), with pre-quantization embeddings z^a, z^b of shape (B, 340, 32):

1. δ_i = ‖z^a_i − z^b_i‖² / mean_j ‖z^a_j − z^b_j‖², per token.
2. Changed set Ŝ = { i : δ_i > τ }, with τ = ½(max δ + min δ). This is Locatello's threshold, unchanged.
3. Shared tokens are averaged before quantization: z̄_i = ½(z^a_i + z^b_i) for i ∉ Ŝ.
4. Losses:
   - L_pair = recon(D(q(z̄ ∪ z^a_Ŝ)), x^a) + recon(D(q(z̄ ∪ z^b_Ŝ)), x^b).
   - L_swap = recon(D(q(z^a with Ŝ taken from z^b)), x^b). This follows from L_pair when the shared part is exactly shared, and is kept as an explicit term (weight 1).
   - Total: 0.5 × (standard Q loss on single videos) + 0.5 × (L_pair + L_swap) on pairs, with weights fixed.
5. Budgets are matched in FLOPs, so the paired arms see fewer distinct videos (`compute.py`: about 183 vs 70 GFLOP per example).

Gradient flow: Ŝ is a hard selection (no gradient through it); everything else is straight-through VQ.

**Degeneracy guards** (monitored, not tuned):
- the fraction of pairs with |Ŝ| = 0 or |Ŝ| = 340;
- code usage per group.

Pre-declared stop rule: if more than 50% of pairs are degenerate at the end of training, E3 has a technical failure (DECISION_TREE.md, node D3x).

**Controls**, each at the same FLOPs:
- **Q-unpaired:** both videos of each pair, used as independent single videos.
- **Q-randpair:** the partner shares the context frames but takes a *fully* redrawn noise table, so many factors differ and the pairing carries no single-intervention structure.

#### Generator AO-NCM: any-order masked concept transformer

| stage | shape | notes |
|---|---|---|
| context | frames 0–4 → the tokenizer's frozen conv encoder → (B, 64, 5, 8, 8) → 320 tokens, Linear 64 → 320 | |
| concepts | 340 positions | Input: code embedding (1,024 + [MASK]) + group embedding + index embedding. Index: A* level-grid coordinates; Q query id |
| backbone | 8 layers, width 320, 8 heads, full bidirectional attention over 660 tokens | 9.8M block parameters; forward 17.4 GFLOP |
| output | logits (B, 340, 1,024) | |

**Training mask patterns** (probabilities fixed in advance):
- **50% forward**: pick g uniformly; groups < g visible; group g masked at ratio r ~ U(0, 1] with a cosine schedule (MaskGIT); groups > g fully masked. This is NCM with iterative decoding inside a level, and r = 1 is exactly NCM.
- **35% any-order**: every concept masked independently with ratio r ~ U(0, 1]. Coarse tokens are often masked while finer ones are visible.
- **15% single-group revision**: one group g masked at ratio r; all other groups visible, finer ones included.
- **Corruption**: 10% of the visible codes are replaced uniformly at random (as in the uniform conditioning corruption of our earlier NCM), with the loss on the true code at masked positions only.

**Loss:** cross-entropy at masked positions.

**Sampling:**
- **forward(s):** level by level, with s parallel steps inside each level. s = 1 is NCM.
- **Gibbs(R, sel):** after a forward draft, R sweeps. Each sweep picks a set (by the fixed rule `sel`), masks it, and resamples it from the model at temperature 1, given everything else.
  - Rules: `rand-g` (random 25% of a uniformly chosen group) and `lowp` (the 25% with lowest model probability, as in ReMDM).
  - At temperature 1 with consistent conditionals this is a Gibbs kernel, so it leaves the model's joint distribution unchanged. That is why it should not collapse diversity.
- **blind(R):** mask group g and *all finer groups*, then regenerate them forward. There is no upward information.
- **greedy(R):** as Gibbs, but argmax, or a model trained on learned targets as in ncm_bidir. Expected to collapse diversity; it is a negative control.
- Compute is matched by **generator forward passes**: 8 for forward s = 2 on 4 groups; 16 for (forward 8 + Gibbs 8) vs forward s = 4.

**Baselines on the same tokens:**
- **NCM-forward:** the same backbone trained only on forward patterns with r = 1, i.e. the block-causal NCM.
- **MaskGIT:** the same backbone, global random masking, the cosine schedule ignoring groups.
- **Continuous flow:** the same backbone predicting the pre-quantization embeddings by flow matching; 16 Euler steps; decoded by the same decoder.
- **Classic baselines:** SVG-LP on pixels and SAR-style post-training of AO.

### B4. Diagnostics that test the mechanism, not just the outcome

**Within-level dependence D_g.** Computed with a separately trained small AO probe (2 layers) on held-out *real* codes:

D_g = E[ log p(c_{g,i} | c_{−(g,i)}, ctx) ] − E[ log p(c_{g,i} | c_{<g}, ctx) ], in nats per token.

It measures how much the other same-level tokens tell about c_{g,i}. Comparisons across tokenizers are normalized by the marginal entropy of each group. H1 predicts D_g(Q-swap) < D_g(Q-unpaired).

**Step curve Δ(s).** Quality at s = 1, 2, 4, 8 steps per level, at matched total passes.

**Influence map.** For token i, replace its code with a random code (20 draws) and decode. Record:
- the pixel-change area fraction;
- the temporal extent (first and last frame with change > 0.1);
- the fraction of change inside the single most affected object's track, from the probe.

This replaces the proposal's learned masks as an *observable* property.

**Swap accuracy** on held-out pairs. After the swap, the decoded state (from probe tracking) should match x^b:
- error of the changed digit after t_k;
- change of the unchanged digit (unintended);
- change before t_k (anticipatory leakage, which should be 0).

**Composition** on held-out quadruples. Decode A's tokens with Ŝ_AB taken from B and Ŝ_AC from C, then compare the probe state with D. Valid only in SM-MNIST, because the digits do not interact.

### B5. What the paper would claim if everything works, and the minimal version if only part works

| result | claim |
|---|---|
| Full | Interventionally trained concepts make parallel discrete video generation more nearly exact (H1, with its signature), and distribution-preserving fine-to-coarse revision repairs the rest at matched compute (H2), on synthetic, interacting and real video |
| Partial: H1 only | A tokenizer-level mechanism with a clear test (the step curve and D_g) |
| Partial: H3 only | A controllability paper with noise-coupled, validity-aware edit evaluation |
| None | A negative result plus an evaluation protocol (valid-future coverage and coupled locality). Publishable as a workshop or evaluation paper, not as an architecture |

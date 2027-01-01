# UA-HRC: Uncertainty-Adaptive Hierarchical Concept Models: research assessment

Status: design investigation only (2026-12-31). No training, no GPU, no new data. Branch `ua-hrc-design`.
Companion documents: `UA_HRC_IMPLEMENTATION.md` (code plan), `UA_HRC_EXPERIMENTS.md` (preregisterable design).
New evidence in this document comes from one exploratory CPU analysis of saved E2 results
(`hrc/ua_u0_headroom.py` → `results/hrc/ua/u0_headroom.json`, `u0b_predictability.json`). It is labelled EXPLORATORY
and changes no preregistered verdict.

## 0. Summary

- **Hypothesis.** A generative model should learn how much latent capacity each future needs, and should give
  uncertain futures more fine concepts.
- **Our own data mostly contradicts it in the current model and domain:**
  1. **Capacity is not the binding constraint.** The fine level uses about 5.5–6.6 nats against a ceiling of
     16 · ln 256 = 88.7 nats. That is below the 8 nats free bits grant at no cost (§1.1).
  2. **In likelihood, the fine level carries more information about uncertain futures.** Showing the true fine
     plan gains more nats of the true future where U is high: +6.1 nats more in the top uncertainty tertile than in
     the bottom at s40, CI [2.3, 10.4]; +2.3 at s41, CI [−0.7, 5.5].
  3. **That extra information does not become better generation, even for the oracle.** Adding the true fine plan
     improves LEGAL, VREF and true-trajectory error by the same amount or less at high U. All six
     (high − low tertile) slopes have CIs that include 0 or lie below it (§1.3).
  4. **The fine concepts the model generates help less as U rises.** At s41 the VREF gain of generated fine
     concepts has slope −0.12, CI [−0.21, −0.02].
  5. **The benefit is not predictable from context.** The per-context benefit of the fine level is not
     predictable from context features (5-fold CV R² ≤ 0 for every target at both seeds; §1.4). With one realization
     per context this is a weak test, and `UA_HRC_EXPERIMENTS.md` §2 budgets a stronger one.
- **The bottleneck at high uncertainty is the prior, not the capacity.** The prior cannot *generate* the right fine
  concepts for uncertain futures. Adding slots adds more of what it cannot generate.
- **Novelty is narrow.**
  - Variable-length, prefix-ordered latents are established: nested dropout, Matryoshka, FlexTok, ElasticTok.
  - So is generator-chosen length: EVATok's autoregressive model predicts each block's token count, including for
    frame prediction.
  - So are per-input slot selection (AdaSlot) and learned halting (ACT, PonderNet).
  - What remains unclaimed is narrow: allocation driven by *conditional predictive* uncertainty of a latent plan,
    validated against simulator ground truth.
- **Compute savings are small in our backbone.**
  - Fine-slot tokens are 16 of 684 per pass (2.3%).
  - The real cost of the fine level is its 2 plan passes out of 8, each a full 684-token forward (25%). Those
    passes are spent whether K is 4 or 16.
- **Recommendation: do not start UA-HRC training now.** The smallest experiment that could still rescue the quality
  hypothesis costs about 0.15 GPU-h: repeated realizations, to test whether the flat-in-U result is just noise. A full
  decisive experiment costs about 2.0 GPU-h (2.6 with a dedicated low-capacity model). SD-HRC's S4 (interacting digits) is the stronger next use of the
  remaining budget. UA-HRC's per-object variant belongs *inside* S4, if anywhere (§6, §8).

## 1. What the existing experiments already say

### 1.1 Capacity use of the fine level (E2 final checkpoints; PROPOSAL_HRC_NEXT §3.2)

| quantity (nats per video) | s40 | s41 |
|---|---|---|
| ceiling of z² (16 slots × ln 256) | 88.7 | 88.7 |
| free-bits allowance (16 × λ = 0.5) | 8.0 | 8.0 |
| mean KL(q² ‖ p²) over valid futures (within z¹ strata) | 6.58 | 5.55 |
| per-slot information ΣI (across valid futures) | 4.20 | 2.25 |
| per-slot prior mismatch ΣM | 2.38 | 3.30 |

- The fine KL sits *below* the free-bits allowance. With free bits, the encoder gets no rate gradient for slots under
  0.5 nats (hrc_loss.rate_term). So the fine level's rate is set by what reconstruction pulls in for free, not by
  competition for capacity.
- A fixed-slot VAE already allocates *information* adaptively. The per-video KL varies, and ρ(U, KL²) = 0.47 / 0.46.
  A slot the posterior does not use has KL ≈ 0 and costs nothing in the bound.
- Therefore "allocate more slots" and "represent more information" are different things here. UA-HRC has to justify
  itself on one of three grounds:
  1. compute;
  2. ordering and semantics (a prefix-valid hierarchy);
  3. quality in a regime where the slot count actually binds. Our regime is not one.

### 1.2 Information is not usefulness (PROPOSAL_HRC_NEXT §3.1, existing)

| ρ with simulator uncertainty U | s40 | s41 |
|---|---|---|
| KL² | 0.47 | 0.46 |
| decoding gain of z² vs hidden (true-future likelihood) | 0.08 | 0.03 (n.s.) |
| decoding gain of z² vs shuffled | 0.04 (n.s.) | 0.04 (n.s.) |

### 1.3 New: oracle and achievable headroom by uncertainty (U0; EXPLORATORY)

Setup:
- 512 dev2 contexts. One stored realization per condition, from the E2 `cond` evaluation.
- Conditions:
  - COARSE = z¹* visible, z² hidden;
  - FULL = posterior z¹*, z²*;
  - REGEN = z¹* plus z² generated by the prior.
- Gains are "> 0 = better". Trajectory error is measured against the true future on undetermined frames, in pixels.
- U tertile edges are 4.41 and 6.93.

| gain | seed | all | low U | mid U | high U | slope (high − low) |
|---|---|---|---|---|---|---|
| LEGAL, FULL − COARSE (oracle fine) | s40 | +0.090 | +0.094 | +0.118 | +0.058 | −0.035 [−0.152, 0.094] |
| | s41 | +0.111 | +0.140 | +0.135 | +0.058 | −0.082 [−0.199, 0.029] |
| LEGAL, REGEN − COARSE (generated fine) | s40 | +0.041 | +0.076 | +0.041 | +0.006 | −0.070 [−0.187, 0.047] |
| | s41 | +0.092 | +0.129 | +0.100 | +0.047 | −0.082 [−0.187, 0.023] |
| VREF, FULL − COARSE | s40 | +0.057 | +0.070 | +0.082 | +0.018 | −0.053 [−0.158, 0.058] |
| | s41 | +0.053 | +0.041 | +0.047 | +0.070 | +0.029 [−0.070, 0.123] |
| VREF, REGEN − COARSE | s40 | +0.037 | +0.041 | +0.059 | +0.012 | −0.029 [−0.135, 0.076] |
| | s41 | +0.020 | +0.053 | +0.071 | −0.064 | **−0.117 [−0.211, −0.023]** |
| true-trajectory error (px), FULL vs COARSE | s40 | +2.52 | +2.18 | +3.15 | +2.21 | +0.04 [−0.75, 0.75] |
| | s41 | +1.89 | +1.68 | +2.32 | +1.66 | −0.02 [−0.64, 0.63] |
| true-future likelihood (nats), L(Z1) − L(FULL) | s40 | +7.7 | +4.0 | +9.2 | +10.0 | **+6.1 [2.3, 10.4]** |
| | s41 | +6.9 | +4.5 | +9.2 | +6.8 | +2.3 [−0.7, 5.5] |

**Reading.**
1. **In likelihood, the fine level holds more about uncertain futures.** This replicates the ρ ≈ 0.46 finding, in
   nats of the true future.
2. **In generation, the oracle fine plan's benefit is flat or falling in U.** An allocator that gave uncertain futures
   more fine concepts would therefore, in this model, raise likelihood and leave LEGAL, VREF and trajectory
   accuracy unchanged.
3. **Generated fine concepts help *less* at high U,** significantly for VREF at s41. This is the "the prior is
   the bottleneck" signature. The ΣM (mismatch) term of §1.1, not capacity, limits the fine level at high U.

### 1.4 New: is the per-context fine benefit predictable from the context? (U0b; EXPLORATORY)

- Method: 5-fold cross-validated ridge regression (α = 1, standardized).
- Features (14): U, the number of determined frames, the context's state4 and the frame-4 positions.
- Null: 200 label permutations.

| target | s40 CV R² (p) | s41 CV R² (p) |
|---|---|---|
| oracle trajectory gain (px) | −0.035 (0.65) | −0.025 (0.32) |
| generated trajectory gain (px) | −0.024 (0.29) | −0.018 (0.17) |
| oracle LEGAL gain | −0.043 (0.80) | −0.038 (0.71) |
| generated LEGAL gain | −0.057 (0.97) | −0.048 (0.96) |
| oracle likelihood gain (nats) | −0.003 (0.015) | −0.042 (0.81) |

**Reading.**
- No generation target is predictable from these features.
- **Limitation:** each context has one realization, so a per-context LEGAL gain is a difference of two Bernoulli
  outcomes, and the noise ceiling is low. A linear model on 14 hand features is also a weak learner.
- This is evidence against easy allocation, not proof that no allocator exists. `UA_HRC_EXPERIMENTS.md` stage U0c
  removes the realization noise (about 0.15 GPU-h).

## 2. Formulation

Notation:
- c: the context.
- z¹: the 8 coarse slots.
- z² = (z²_1, …, z²_Kmax): the ordered fine slots.
- K ∈ 𝒦 = {0, 4, 8, 12, 16} (24 only with new parameters; §2.5 of the implementation plan).
- v: the 340 future tokens.

### 2.1 Generative model with allocation

p(v, z¹, K, z²_{1:K} | c) = p(z¹ | c) · π(K | c, z¹) · p(z²_{1:K} | c, z¹) · p(v | c, z¹, z²_{1:K}).

Two readings of K, with different training signals:

**(a) K as a latent variable (variable-rate VAE).**
- The posterior is q(K, z² | c, v, z¹). The ELBO gains a KL(q(K) ‖ π(K | c, z¹)) term, plus a rate over the *active*
  slots only.
- The optimal q(K) puts mass on the smallest K whose rate-plus-distortion is minimal. π learns to predict that from
  (c, z¹).
- This is principled, but it makes K a code. The allocator becomes a *prior over how much to say*, and the
  likelihood-versus-usefulness gap of §1.3 applies to it directly: K will rise with U, because information does.

**(b) K as a compute decision.**
- K* (c) = argmin_K E_v[ℓ(v; K)] + λ · cost(K), where ℓ is a *generation* loss. The allocator g(c, z¹) regresses the
  expected gain Δ_K(c) = E[ℓ(K_low) − ℓ(K)].
- The labels are measured with the true future during training. At inference, only (c, z¹) is seen.
- MSE regression recovers the conditional expectation even though each label is one noisy realization.
- This is the reading that matches the research question ("how much capacity does this future need"). It is the
  ElasticTok "neural regression" and EVATok "router" design, with *conditional predictive* labels in place of
  reconstruction-of-input labels.

**Recommendation: (b).** (a) optimizes the wrong target; §1.3 shows likelihood and generation quality disagree here.

### 2.2 Prefix consistency (the nested hierarchy)

Requirement: the meaning of slots 1..K does not depend on whether slots K+1..Kmax are active.

1. **Posterior.** q(z²_j | c, v, z¹, z²_{<j}) must not read slots > j. Today the 16 fine queries self-attend fully
   (`PostEnc.b2`, `XBlock.forward(self_mask=None)`). Each slot's posterior therefore depends on every other query's
   state, so the current checkpoints are **not** prefix-consistent. A causal `self_mask` gives exact prefix
   consistency by construction: slot j's posterior is then a function of queries ≤ j only.
2. **Decoder.** p(v | c, z¹, z²_{1:K}) must be trained for every K in 𝒦. This is nested dropout (Rippel et al. 2014)
   on R-type rows: hide the tail slots K+1..16 with the [MASK] embedding.
   - Today the decoder sees z² either all visible (R, RH) or all hidden (R1, R0). A partial hiding pattern is
     off-distribution for E2.
   - Nested dropout orders information by importance. For linear autoencoders it recovers PCA (Rippel et al.). So
     slot 1 will carry the most decodable fine information.
3. **Prior.** Generation fills z² in *index order* (prefix-first), so the first K generated slots never depend on
   later ones. The current sampler fills z² in a keyed random order (`kd.perm(16)`) in 2 passes. With a causal
   posterior and an ordered schedule, "extend 4 → 8 without changing the first 4" holds exactly.
4. **What consistency does not give: usefulness of each prefix.** Nested dropout guarantees that prefixes are
   *valid*. It does not guarantee that the benefit of the K-th slot is predictable from (c, z¹), which is the only
   thing an allocator can exploit (§1.4).

### 2.3 Uncertainty: what should drive allocation

In this domain, uncertainty splits into three measurable parts, with no ensemble needed:
- **Aleatoric:** H(v | c), the spread of valid futures. We have simulator ground truth, U from 16 simulator futures
  per context.
- **Model-side information:** I(z²; v | c, z¹) = mean_k KL(q_k ‖ q̄), the "ΣI" term. This is how much the fine posterior
  distinguishes valid futures.
- **Model error:** the prior mismatch M = KL(q̄ ‖ p). This is how far the prior's average prediction sits from the
  posterior's average. It is the closest available analogue of *epistemic* uncertainty: error that more data or a
  better prior would remove, not genuine multiplicity.

The identity mean_k KL(q_k ‖ p) = I + M is exact and already tested
(`tests/test_hrc.py::audit12_info_mismatch_decomposition_cpu`).

**Design consequence.**
- More slots can help only with the **I** part: genuine multiplicity that the decoder can use.
- More slots cannot fix **M**. Extra slots sampled from a mismatched prior add wrong detail, which is exactly what
  §1.3 row 4 shows.
- Epistemic uncertainty calls for more *inference* (revision, more plan passes, best-of-N scored by a critic), not
  more capacity.
- This division of labour is the cleanest conceptual contribution this direction offers. It suggests UA (capacity
  for aleatoric) and revision (computation for epistemic) are complementary, not rivals (§6).

**Estimating epistemic uncertainty at inference without the future.** The options:
1. **Seed ensembles.** Only 2 seeds exist, so this is too weak to be a primary measure.
2. **Prior self-consistency.** Disagreement between plan passes under different orders (a cheap proxy; untested).
3. **A learned predictor of M.** Regress M(c), which is measurable on training contexts with the simulator's
   futures, from c.

Option 3 is the only one that is testable now. It needs the 16-future simulator set for training contexts, which
`ev.sim_samples` provides for dev2 and which would have to be generated for train contexts: a dataset-generation step
that requires approval.

### 2.4 Cost model (grounded in `hrc_cost.py`, `results/hrc/cost_cpu.json`)

- One HRC sample costs 147.8 GFLOPs: 8 passes of 684 tokens, about 18.5 GFLOPs each.
  - z¹: 2 passes. z²: 2 passes. v: 4 passes.
- Fine slots enter as 16 of the 684 tokens.

| allocation | passes | GFLOPs per sample (approx.) | vs K = 16 |
|---|---|---|---|
| K = 16 (E2) | 8 | 147.8 | — |
| K = 4, 8 or 12, tail slots as [MASK] tokens | 8 | 147.8 | 0% |
| K = 4, 8 or 12, tail tokens dropped from the sequence | 8 | ≈ 144–147 | −0.5 to −2.3% |
| K = 0 (skip both z² passes) | 6 | ≈ 111 | −25% |
| learned halting, one pass per group of 4 slots | up to 10 | up to ≈ 185 | **+25%** |

Adaptive *slot counts* therefore buy almost nothing in this backbone. Adaptive *pass counts* (0 versus 2 fine passes)
buy 25%, and learned halting costs *more* than the fixed schedule. This differs from the tokenizer literature, where
tokens are the entire sequence the generator must produce, so length is compute.

## 3. Answers to the eight architectural questions

1. **Variable-length latents on the HRC backbone.**
   - The hidden-slot mechanism already exists: [MASK] embedding, `z*_hid`. K ≤ 16 is shape-compatible with the E2
     checkpoints.
   - K = 24 needs 8 new rows in `z_pos[1]` and `PostEnc.q2` and in the prior's position table, which makes it a
     different model.
   - Making K ≤ 16 *meaningful* needs a fine-tune (nested dropout plus a causal posterior).
2. **Sequential, independent or halting.**
   - Prefix-ordered with a **once-per-video K chosen after z¹** (π(K | c, z¹)). It matches the current 2-pass z²
     schedule and costs no extra passes.
   - Independent activation (AdaSlot-style per-slot gates) breaks prefix semantics and overlaps with SD-HRC's gates.
   - Halting after each group adds passes (§2.4) and is not justified unless passes become cheap (the relay-free plan
     forward of `hrc_sd.forward_plan`, 344 + 24 keys, is about half a full pass).
3. **Prefix consistency.** Exactly achievable: causal posterior self-attention, nested-dropout R rows and index-order
   prior sampling (§2.2). This part is technically sound.
4. **Posterior collapse of unused tail slots.**
   - Three risks:
     1. Tail slots trained rarely. FlexTok notes that uniform dropout under-trains late tokens.
     2. Free bits then *reward* tail slots for holding ≤ 0.5 nats of anything.
     3. Tail slots duplicate earlier ones.
   - Mitigations:
     1. Sample K from a distribution with adequate tail mass (uniform over 𝒦, not over 1..16).
     2. Apply free bits **only to active slots**, with λ scaled so the total free allowance does not grow with K.
     3. Log per-slot marginal gain (gain of K versus K − 4) as the collapse detector. A slot group with CI ≤ 0 is dead.
5. **Training the estimator without the future at inference.** Regress measured gains, computed with the true future
   at training time only, from (c, z¹) (§2.1b). The labels are noisy single-future outcomes; MSE targets the
   conditional mean. Use training contexts for labels and never the evaluation contexts.
6. **Preventing "always max".** Use a **budget constraint** (mean K fixed, e.g. 8, enforced by a Lagrange multiplier
   or by top-quantile thresholding of predicted gain over a batch), not a per-slot price. SD-HRC S1 showed that a
   per-unit price with redundant value collapses to zero. The symmetric failure, all-max, occurs when the price is
   too low. A budget makes every comparison budget-matched by construction.
7. **Allocation to uncertain *portions* of a trajectory.**
   - Not with the current slots. Each fine query cross-attends to all 340 tokens (10 frames × 2 digits), so a slot
     is global in time and object.
   - Per-segment allocation needs slots with time or object locality: block-local queries (ElasticTok's per-block
     lengths) or per-digit slot groups, the same requirement SD-HRC's S4 has.
   - This is a new posterior architecture and is not checkpoint-compatible.
8. **Many valid futures versus lack of knowledge.** Yes, in this domain, and without ensembles: I (information across
   simulator futures) versus M (prior mismatch), §2.3. At inference, M must be predicted. Whether a predictor of M
   from c generalizes is an open, testable question. The honest expectation is that allocation should follow I and
   revision should follow M.

## 4. Literature

Legend for "read":
- **M** = method and experiment sections read this session from the paper text (via fetched arXiv HTML; a few
  appendix points came from automated summaries and are marked as such in the notes).
- **S** = search-level only (abstract or project page).
- **K** = known from prior reading, not re-read this session.

| work | what varies | what decides it at inference | generator chooses length? | allocation signal | read |
|---|---|---|---|---|---|
| Nested dropout (Rippel et al., ICML 2014) | number of active units (prefix) | user | — | importance ordering (PCA for linear AEs) | S |
| Matryoshka Representation Learning (Kusupati et al., NeurIPS 2022) | embedding prefix size | user | — | — | S |
| ElasticTok (Yan et al., ICLR 2025) | tokens per frame block; tail tokens zeroed, ℓ ~ U{Mmin..Mmax} per block | reconstruction threshold searched *with the target*, or a neural length regressor (9% error, 1 NFE) | no generation study | observed content complexity (r = 0.77 with high-frequency content) | M |
| FlexTok (Bachmann et al., ICML 2025) | 1–256 ordered 1D tokens; nested dropout over powers of two; causal registers | user-fixed; early stopping proposed as future work | AR prior, user-fixed length | — (gFID flat across lengths; class accuracy plateaus around 32 tokens) | M |
| ALIT (Duggal et al., ICLR 2025) | 32–256 tokens added recurrently | reconstruction-loss threshold | — | image entropy and familiarity | S |
| CAT (Shen et al., NeurIPS 2025) | compression ratio, nested VAE | an LLM reading a *caption* | DiT on variable-length latents | text-estimated complexity | S |
| InfoTok (ICLR 2026) | tokens per video | the input's own ELBO (one extra decoder pass); source-coding bounds E[N] ≥ H | no generation ("beyond our scope") | ELBO of the observed video | M |
| AdapTok (CVPR 2026) | 1D video tokens per block, with an end-of-block token | quality scorer plus ILP under a budget | AR model over sequences with the end token (details unread: PDF blocked) | predicted reconstruction quality | S |
| EVATok (CVPR 2026) | tokens per temporal block ∈ {32…512} | ViT router trained on proxy-reward search labels | **yes: the AR model first predicts each next block's length token**; evaluated on class-to-video and K600 frame prediction | content complexity and reconstruction; no uncertainty analysis; allocation fit only qualitative | M (appendix from summary) |
| KATok (arXiv 2608.24293) | keep/drop per token with a sparsity loss | a learned selector | diffusion with joint content-position generation | content richness | S |
| AdaSlot (Fan et al., CVPR 2024) | number of slots per image | mean-field Gumbel keep/drop per slot, λ·E[ΣZ] penalty; "without regularization the model greedily keeps all slots" | no generative use | object count (reconstruction) | M |
| ACT (Graves 2016), PonderNet (Banino et al. 2021) | computation steps | a halting unit with a ponder cost or a geometric prior | — | learned halting | K |
| Mixture-of-Depths (Raposo et al. 2024); MoE (Shazeer et al. 2017; Switch) | tokens per layer; experts per token | learned router under a *fixed capacity budget* | — | learned | K |
| Rate–distortion VAEs: Ballé et al. 2018 (hyperprior); Alemi et al. 2018 (ELBO as an R–D trade-off); free bits (Kingma et al. 2016) | rate per sample (continuous) | the posterior | — | a per-sample rate already adapts | K |
| SVG-LP (Denton & Fergus 2018); SV2P; SLRVP (Franceschi et al. 2020) | — (fixed latent size) | — | — | SVG-LP's learned prior predicts *when* stochasticity is needed (low variance on most frames) | S |
| Clockwork VAE (Saxena et al., NeurIPS 2021) | temporal rate per level (fixed by design) | design | — | hierarchy separates slow and fast content | S |
| AHEAD (arXiv 2606.02486) | rollout horizon | sample-variance uncertainty (5 flow samples) crossing a threshold | — | total predictive variance; no aleatoric/epistemic split | M |
| S-QUBED (arXiv 2510.02571); deep ensembles; Kendall & Gal (2017) | — | — | — | aleatoric/epistemic decomposition | S / K |

Could not be read: AdapTok's full text (HTTP 403 from CVF; arXiv ID not located) and Variational Nested Dropout (Cui
et al., TPAMI 2023; arXiv ID not located). Both are in the table or listed as search-level only and are not used for
any novelty claim.

## 5. Novelty assessment (honest)

**Already covered, not our contribution:**
- variable-length latents and nested, prefix-valid token sequences (nested dropout, Matryoshka, FlexTok, ElasticTok,
  CAT);
- per-input slot selection (AdaSlot);
- learned routers for length, with a generator that predicts its own per-block length, including for video frame
  prediction (EVATok, AdapTok);
- learned halting (ACT, PonderNet);
- budgeted routing (MoD, MoE);
- the fact that a VAE's rate already adapts per sample (the R–D literature);
- uncertainty-triggered compute (AHEAD).

**Plausibly unclaimed (narrow):**
1. **Allocation by *conditional predictive* uncertainty of the future.** Every adaptive tokenizer read here allocates
   by the complexity of the *observed* signal (reconstruction, ELBO, frequency content). In prediction, what matters
   is the spread of valid futures given the context, which is a different quantity. A static but complicated scene
   needs many tokens and no plan; a simple scene with a fork needs a plan.
2. **An aleatoric/model-error split that drives two mechanisms.** More capacity for I, more inference for M, measured
   against simulator ground truth (§2.3).
3. **A validation standard.** Allocation must predict *held-out* improvement on fresh realizations and beat random
   allocation at the same mean budget. It is not validated by the model's own uncertainty score. EVATok evaluates
   allocation fit only qualitatively.

**Risks to this novelty:**
- (1) can be described as "EVATok's router with a different label". The contribution stands only if the label matters
  empirically: if allocation by predictive uncertainty beats allocation by content complexity at equal budget.
- Our U0 result suggests it does not, in this domain.
- Whether (2) is new depends on literature on adaptive compute for *latent-plan* models, which this search did not
  exhaust.
- **Verdict:** a modest analysis contribution at best. It is not a new architecture.

## 6. Relationship to SD-HRC and revision

| mechanism | question it answers | uncertainty it addresses | status |
|---|---|---|---|
| UA-HRC | how much to represent | aleatoric information I | premise contradicted in this domain (§1.3) |
| SD-HRC | which concepts must communicate | dependence structure | S1 collapsed; D0 pending; S4 designed |
| revision | which concepts to reconsider | model error M | B-opp oracle opportunity exists (PROPOSAL_HRC_NEXT §1.7) |

**They are complementary in principle.**
- The interfaces are compatible: SD gates over active slots only; revision over active slots only; K fixed per video
  after z¹.
- The §2.3 division (capacity for I, inference for M) is a coherent story.

**Combining them now is unnecessary.**
- All three share the same prerequisite, which the current model lacks: **slots tied to objects or time.** UA's
  per-segment allocation, SD's cross-digit edges and revision's "which digit changed" all need it (S1: 0 of 24
  slots attributable to a digit).
- The sensible order:
  1. build per-object slots once, in S4;
  2. test SD's context-dependent edges there;
  3. only then test per-object allocation (more slots for the digit whose future forks after a collision) as an
     add-on.

## 7. Limitations of this assessment

- U0 and U0b use one stored realization per context and condition, 512 contexts and E2 only. The slot counts are fixed
  (we cannot observe K = 4 or 8 behaviour without nested training). The result is exploratory and post hoc.
- U is simulator trajectory spread. It measures aleatoric uncertainty of *positions*, not of identity or appearance.
- "FULL" uses the posterior of the *true* future. It is an oracle for this future, not for the valid-future set.
- The literature search read the method sections of the closest works. It is not exhaustive for 2026 video-prediction
  papers.
- The conclusions hold for this backbone, where plan tokens are a tiny share of compute. In a model where the latent
  *is* the sequence (a 1D tokenizer plus a generator), the compute argument reverses.

## 8. Recommendation

| question | answer |
|---|---|
| Genuinely new? | Only narrowly: allocation by conditional predictive uncertainty, with an I/M split and held-out validation. The mechanism is largely covered (EVATok, ElasticTok, FlexTok, AdaSlot). |
| Feasible with current code? | Yes for K ≤ 16, with one fine-tune: causal posterior mask, nested-dropout R rows, ordered prior sampling, allocator head, all in new files (`UA_HRC_IMPLEMENTATION.md`). K = 24 or per-segment allocation is not checkpoint-compatible. |
| Smallest experiment that could validate or falsify it? | U0c: repeated realizations of COARSE, REGEN and FULL on 512 contexts (about 0.15 GPU-h) to test whether the fine level's *generation* benefit rises with U and is predictable once realization noise is averaged out. If not, the quality hypothesis is falsified for this domain, and U1 (about 2.0 GPU-h) is not worth running. |
| GPU-hours | U0c ≈ 0.15. The full decisive experiment U1 ≈ 2.0 union h (2.6 with a dedicated low-capacity model) (`UA_HRC_EXPERIMENTS.md` §5). |
| Stronger than continuing SD-HRC? | **No.** UA's core premise already fails on existing data (the benefit of fine concepts does not rise with uncertainty). SD-HRC still has an untested premise in a domain built to test it (S4). |
| Biggest risk | The fine level is limited by the **prior's ability to generate** fine concepts for uncertain futures (mismatch M), not by capacity. Allocating more slots where the future is uncertain adds information the prior cannot produce correctly. U0 already shows the symptom: generated fine concepts help less as U rises. |

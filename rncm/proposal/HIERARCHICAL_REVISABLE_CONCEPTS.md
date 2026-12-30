# Proposal: Hierarchical Revisable Concepts (HRC), a rate-canonicalized concept hierarchy with any-level revision

**Status:** proposal for review.
- No HRC training has been run.
- Stage 0, the training-free test on G-FLAT, has been run under approval; see `study3/stage0/REPORT_STAGE0.md`.
- Every training stage in §6 needs your approval.

**Revision log.**
- *2026-12-29 (after review):*
  - §2.3 rewritten. The first draft's claim that the objective was "the variational bound" is withdrawn. It is replaced by a
    derivation that separates the bound term from the auxiliary terms, and a per-token vs per-video scale error is fixed.
  - Collapse, informativeness and hierarchy-emergence tests added (§3.5).
  - The implementation plan is revised (§6).
  - The Stage 0 result is incorporated.
  - Terminology: "precision" in the Study 3 tables is LEGAL = 1 − ILL. VREF denotes valid-reference precision.
**Companion review:** `rncm/study3/cgcdiag/REVIEW_CGCDIAG.md` holds the evidence: items 1–4 of the review request and the measurements behind each design choice.
**Unchanged:** the V-C verdict of the CGC diagnostic stands, and CGC is not trained. confirm3, confirm2 and the Study 1 pool stay sealed. No closed ledger is written, and no earlier verdict changes.

## 0. Bottom line

- **Recommendation: one architecture, HRC.** It is a single bidirectional masked model over
  `[context | coarse concepts z¹ | fine concepts z² | video tokens v]`. Each segment has its own mask rate, so one network gives
  the plan prior, the realizer, and the coarse-given-fine conditionals that revision needs.
- **Concepts come from a posterior encoder** trained through the video likelihood. Its only extra gradient is a per-level rate:
  the KL to a prior that sees **only the context and coarser levels, never same-level slots**.
- That rate is computable exactly for categorical slots. It is designed to do three things:
  1. remove the within-level shortcut that PPL-3 measured;
  2. push slots toward conditional independence given the context, which is what parallel plan sampling assumes (the "prior hole");
  3. let effect-equivalent codes share posterior mass, so the prior is not penalized for choosing either member.
- **Revision** resamples coarse slots that the full state disagrees with, using the model's own p(z¹ᵢ | everything else), and
  then refits the fine slots.
- **Novelty is modest at the component level** (§5). Every ingredient has close precedents: hierarchical VAEs, LARP/CRT, FlexTok,
  MaskGIT/Token-Critic/ReMDM, and bisimulation. What may be new is the combination (a rate on the context-only factorized prior plus any-level revision of learned concept levels), together with measured evidence of whether revision fixes real errors.
  The architecture is worth a paper only if it beats G-FLAT / G-HIER at matched compute. The plan in §6 is built so that it can
  fail early and cheaply.
- **The first step is training-free (Stage 0).** Do G-FLAT's own any-subset conditionals detect harmful generated tokens, and does
  one revision sweep beat best-of-N at matched compute?
  - If not, "revision from coarse-given-fine conditionals" is not the lever on this data. Only the rate-canonicalization half
    of HRC would remain, and I would come back to you before any training.

## 1. What the evidence requires of an architecture

The key facts, with their sources (the companion review gives the numbers):

| # | fact | source | design consequence |
|---|---|---|---|
| F1 | All arms plateau at precision ≈ 0.53 (G-HIER 0.536 / 0.532, G-FLAT 0.519 / 0.504). Learned-plan priors are lower (SS 0.435 / 0.388; C0 0.441 / 0.415), but their posterior plans are much better (ORACLE 0.65–0.69). | REPORT_S3, PPL-3, PPL-4 | the headroom is in predicting a plan, not in realizing one |
| F2 | Opening the prior's gradient into the encoder, with partly visible same-level slots, taught the prior to predict slots from each other (CE drop for m = 0 → 1 up 2.45 / 2.71 nats). Context dependence fell, and the plan lost information (VQ ORACLE 0.67 → 0.46). | PPL-3 | a rate into the encoder must not be computable from same-level slots |
| F3 | Sampled codes with a soft prior target (SS) gave the best plan prior. Information moved from exact codes to code neighborhoods (exact-code hit rate 0.07–0.08, yet ORACLE stayed at 0.61–0.67). | PPL-4 | keep sampled selection and soft targets; treat neighborhoods, not identities, as the unit |
| F4 | Among plans the realizer accepts, the code-level scores of the CGC diagnostic rank futures barely better than chance (ρ 0.12–0.21). Exact importance weights collapse (ESS 1.0). | CGC diagnostic (V-C) | do not train the prior on credit assigned by the realizer to individual candidate plans; use the analytic rate instead |
| F5 | Plan-code equivalence is mostly embedding-local. Embedding distance predicts a substitution's realizer effect with cross-validated R² of 0.93 / 0.81 / 0.64 (C0 / SGSS / LAT40SG). Far-apart codes with a nearest-neighbour-level effect: 0% / 0% / 4.4%. The realizer largely ignores the variation between posterior draws of one future (13–22× smaller than a random plan's). Random-code effects on trajectories partly cancel and genuinely interact (≈ 0.57 non-additive for pairs). | review item 3 | effect-equivalence comes from metric neighbourhoods and rate canonicalization. An explicit equivalence model is a fallback only for representations where embedding and effect diverge (§3.4). Equivalence is judged on plans in context, not on codes alone |
| F6 | The actual step of the existing losses is near-neutral toward useful plans. Within-context ρ is −0.05 to 0.19 single-reference and 0.05 to 0.29 expected over valid futures. 39–54% of useful plans lose probability, and realized training raised useful and non-useful plans alike. The push proxy's sign is biased: 80–87% of plans "pushed down", vs 51–54% actually. | review item 1 | more futures per context would not fix the objective; its target must change. The proposal changes the representation and the prior's factorization rather than the per-plan credit. Training signals are checked by finite-difference effects, not proxies |
| F7 | The coarse revision attempts of NCM had nothing to work with: coarse logits saw no fine evidence (critic AUROC ≤ 0.57), fine levels were deterministic, and edits were harmful 26–31% of the time. | ncm_bidir REPORT_adaptive | revision needs native coarse-given-fine conditionals, stochastic fine levels and an intrinsic acceptance score |
| F8 | About a third of the futures counted as precise fail legality on all three realizations. | review item 2 | report every outcome under both definitions: precise, and precise-and-legal |

## 2. Architecture

### 2.1 Variables
- c: context frames 0–4, tokenized by A_ovr (320 tokens, always visible).
- v: future video tokens, the 340 A_ovr tokens of frames 5–14. This is the **same observation layer** as G-FLAT / G-HIER, so the
  comparison isolates the latent concepts.
- z¹ = (z¹₁ … z¹_{K1}): K1 = 8 coarse concept slots, categorical over C1 = 256 codes.
- z² = (z²₁ … z²_{K2}): K2 = 16 fine concept slots, categorical over C2 = 256 codes.
- Total plan size: 24 slots vs LAT40SG's 20, chosen to roughly match the plan bits of the existing arms.

### 2.2 Networks
1. **Joint masked model M** (one transformer, matched in parameters to G-FLAT, about 12.6 M).
   - Input: `[c | z¹ | z² | v]`, with per-segment type embeddings and a [MASK] id per segment.
   - Outputs: logits for every masked position in z¹, z² and v.
2. **Posterior encoder E** (a small transformer, about 2.5 M, counted in the parameter match), giving q(z¹ | c, v) and
   q(z² | c, v, z¹), categorical per slot.
   - **Slot order is learned coarse-to-fine by nested dropout** (FlexTok / Rippel et al. 2014): during realizer training, z² is
     dropped (masked) entirely with probability 0.5, and z¹ with probability 0.1.
   - So z¹ alone must support a coarse reconstruction, and z² adds refinement *on top of* z¹ rather than as a residual.
   - This answers design note 5 (F7): a change to z¹ does not redefine what z² slots mean.

### 2.3 Objective: what is a bound, what is not (revised 2026-12-29 after review)

**Correction.** The first draft said that "β = 1, so the realizer and rate terms together form the variational bound". That was
wrong in three ways, and it also hid a scale error:
1. The realizer term was a masked cross-entropy at cosine-sampled rates, **averaged per masked token**. That is not
   −log p(v | z, c), nor a bound on it.
2. Nested dropout and free bits change the objective.
3. The sampling prior is not the prior inside the bound.
4. **Scale error.** The rate was a sum over slots (nats per video), while the realizer term was nats per token. At β = 1 the rate
   would have been overweighted by roughly the number of masked tokens, a direct route to posterior collapse.

The derivation below fixes the scale and labels every term.

**Generative model (the object any bound refers to).**
p_θ(v, z¹, z² | c) = p_fac(z¹ | c) · p_fac(z² | z¹, c) · p_θ(v | z, c), where:
- p_fac(z¹ | c) = Πᵢ M_θ(z¹ᵢ | c): M with all of z¹, z² and v masked;
- p_fac(z² | z¹, c) = Πⱼ M_θ(z²ⱼ | c, z¹): z¹ visible, z² and v masked;
- p_θ(v | z, c) is the distribution of M's random-order unmasking sampler over v, with c and all of z visible.

**Posterior.** q_φ(z | c, v) = Πᵢ q_φ(z¹ᵢ | c, v) · Πⱼ q_φ(z²ⱼ | c, v, z¹), factorized over slots within each level.

**ELBO.** By Jensen and the chain rule of KL for this factorization:

log p_θ(v | c) ≥ E_q[log p_θ(v | z, c)] − KL(q(z¹ | c, v) ‖ p_fac(z¹ | c)) − E_{q(z¹)}[KL(q(z² | c, v, z¹) ‖ p_fac(z² | z¹, c))]

- Because q and p_fac both factorize over the slots of a level, each KL is an **exact** sum of per-slot categorical KLs,
  Σᵢ Σ_k q_ik (log q_ik − log p_ik).
- The second KL is estimated with one z¹ ~ q, which is unbiased.

**The reconstruction term is intractable. Its usable form is the masked-diffusion bound** (absorbing-state masking; Shi et al.
2024 "MD4", Sahoo et al. 2024 "MDLM"). With masking fraction t ~ U(0, 1), each token of v masked independently with probability
t (linear schedule α_t = 1 − t):

L_MD(v | z, c) = E_t E_mask [ (1/t) Σ_{i masked} −log M_θ(v_i | v_unmasked, z, c) ] ≥ −log p_θ^∞(v | z, c)

- This bounds the likelihood of the continuous-time random-order unmasking process. The 4- and 8-pass samplers actually used
  are discretizations of it, and their discrete-time bound is at least as large. Reported bound values carry that caveat.
- L_MD is a **sum over tokens, in nats per video**. It is commensurate with the KL terms (nats per video). The per-token mean
  of the first draft was not.

**The bound term actually optimized:**

L_bound = E_q[L_MD(v | z, c)] + KL¹ + E_q[KL²] ≥ −log p_θ(v | c), in nats per video, with β = 1.

**Terms that are *not* part of the bound, stated as such:**

| term | what it is | effect on the bound statement |
|---|---|---|
| free bits, λ = 0.5 nats per slot: KL_slot → max(λ, KL_slot) | relaxation against collapse | since max(λ, KL) ≥ KL, the relaxed loss is still ≥ L_bound ≥ −log p. It remains an **upper bound**, but its **minimizer is not the ELBO's**, because KL below λ is unpenalized. **Evaluation always reports L_bound with λ = 0.** |
| nested dropout: realizer rows with z² hidden (share fixed below) | auxiliary reconstruction for the one-level model p(v \| z¹, c) | trains a different conditional. Not part of the full model's bound |
| L_prior: CE(sg q, M) on rows with z¹ / z² masked at partial rates t₁, t₂ | distills the **within-level sampling prior** p_mask | not in any bound. **Samples come from p_mask, not p_fac**, so the bound describes the p_fac-model, and p_mask's quality is measured empirically. KL(q ‖ p_mask) and KL(q ‖ p_fac) are both reported |
| L_rev: CE(sg q(z¹), M) on rows with z¹ partly masked and z², v partly visible | trains the coarse-given-fine conditional for revision | not in any bound; kept only if Stage 0 / Stage 2 support it |
| straight-through gradient for z ~ q in E_q[L_MD] | gradient estimator | biased gradient; the objective value is unaffected. Fixed now, following the PPL-4 SS precedent. The rate gradient is exact |

**Rows, one M pass each.** Compute per step matches G-FLAT's one pass per row, plus the encoder. Every row draws z ~ q, then
takes one role. Each role's loss is divided by its share, so its expected weight is exactly the weight written above:

| role | share | visible to M | loss | gradient into E |
|---|---|---|---|---|
| R: realizer, full plan | 0.35 | c, z¹, z²; v masked at t ~ U(0, 1) | (1/t)-weighted masked CE (part of L_MD) | yes (straight-through) |
| R1: realizer, coarse plan only | 0.10 | c, z¹; z² hidden; v masked at t | (1/t)-weighted masked CE, auxiliary | yes (straight-through) |
| A: rate and prior, coarse | 0.15 | c only (z¹, z², v all masked) | KL¹ with free bits. The same pass gives the t₁ = 1 prior rows | **yes, exact** |
| B: rate and prior, fine | 0.15 | c, z¹ (z², v masked) | KL² with free bits | **yes, exact** |
| P: within-level prior | 0.15 | c; z¹ masked at t₁, z² masked at t₂, independent U(0, 1); coarser level visible when the finer level is the target; v masked | CE(sg q, M) at masked slots | no |
| V: coarse-given-fine | 0.10 | c, z², v visible at rate 1 − t_v; z¹ masked at t₁ | CE(sg q(z¹), M) | no |

These shares, λ, K1 = 8, K2 = 16, C1 = C2 = 256 and the encoder size are **fixed before any training. There is no search.**

**Why the rate uses a factorized prior that sees only the context and coarser levels.**
- In roles A and B, every same-level slot is hidden. So the encoder cannot lower its rate by making the slots of a level
  predictable from each other, which was the PPL-3 shortcut (F2).
- p_fac charges redundancy between slots twice. That drives slots toward **conditional independence given (c, coarser levels)**,
  which is the condition under which parallel sampling produces combinations the posterior actually uses (F1).
- **KL² is conditioned on z¹.** Information in z² that z¹ already determines is predictable by p_fac(z² | z¹, c) and costs
  little. Duplicating z¹'s content in z² is not free unless it is predictable. This is the mechanism meant to make z² a
  *refinement* of z¹ rather than a copy. Whether that happens is tested (§3.5), not assumed. In A_ovr it did not happen: coarse
  tokens are ignored once fine tokens are present (Stage 0-CPU).

**Effect-equivalent codes.**
- If codes a and b have the same effect on v, L_MD is indifferent between them. KL then moves q's mass toward whichever of them
  p_fac predicts, or spreads it in proportion to p_fac.
- The prior's soft target sg(q) covers both members, so predicting either is not penalized.
- This is the standard behaviour of an ELBO with a learned prior. It is not a new mechanism, and it handles the metric-local
  equivalence measured in review item 3 (F5).

**One observed future per context.**
- L_bound is an ordinary per-example bound. Its expectation over the data distribution averages over valid futures without
  multi-future data.
- Review item 1 showed that the existing losses are weakly aligned with usefulness *even in expectation over valid futures*
  (ρ ≤ 0.29). So more futures per context would not fix them.
- HRC changes what the prior must predict, not the per-plan credit. Whether that helps is H-rate, and it is measured.
- The item-1 finite-difference check is rerun on HRC's own losses (CPU).

### 2.4 Inference
1. **Ancestral, the default.** Sample z¹ with MaskGIT-style iterative unmasking (L_prior head), then z² given z¹, then v given z,
   using the same steps and temperature schedule as G-HIER.
2. **Revision (R sweeps, R ∈ {0, 1, 2} reported).**
   - For each coarse slot, score s_i = log M(z¹ᵢ | c, z¹₋ᵢ, z², v): the L_rev conditional, with the whole current state visible.
   - Remask the k = 2 lowest-scoring coarse slots and resample them from M(· | c, rest).
   - Refit z² given the new z¹ (L_prior head), then regenerate v.
   - Accept the new state if its pseudo-log-likelihood (sum over z¹, z² and a fixed random 25% of v) exceeds the old one's.
     Otherwise keep the old state.
3. **Compute accounting.** Every revision sweep is charged in forward passes. It is compared with best-of-N under the same
   pseudo-likelihood score at an **equal number of forward passes**, never against plain sampling alone.

### 2.5 Known limitation, stated in advance
Self-consistency revision can only repair errors that show up as *inconsistency* between levels (design note 7 in ncm_bidir).
A coherent but wrong future, for example a consistent wrong velocity, looks right to any bidirectional model. Stage 0 measures
directly how much of the generation error is of the detectable kind.

## 3. Hypotheses (each with a measurable signature)

1. **H-rate: the factorized context-only rate makes plans predictable without destroying them.**
   - PRIOR precision rises above SS's (0.435 / 0.388), and ORACLE stays ≥ 0.60.
   - Signature: posterior total correlation given c falls, and the PPL-3 shortcut measures (CE drop m 0 → 1; KL at m = 8) do not
     move toward the open-path values.
2. **H-rev: the coarse-given-fine conditional flags harmful coarse decisions, and revising them helps at matched compute.**
   Signature: held-out AUROC of s_i for "harmful" slots (definition in §6, Stage 0) ≥ 0.70, against NCM's 0.57.
3. **H-arch: together these beat the no-plan and designed-plan baselines.** HRC precision exceeds G-HIER's at matched training
   compute, under both outcome definitions.
4. **H-equiv: effect-equivalence is metric-local, so no explicit equivalence model is needed.** The review's item 3 tests this on
   the existing generator. If it fails for HRC's learned codes (§6, Stage 2 diagnostics), the fallback is an effect-calibrated
   metric term, stated in §3.4.

### 3.4 Fallback component, used only if item 3 or Stage 2 shows far-apart interchangeable codes
An effect-calibration term:
L_eff = E_(i, a, b) [ ( ‖e_a − e_b‖² − κ · KL( M(v | z_{i←a}) ‖ M(v | z_{i←b}) ) )² ], with stop-gradient on the KL side.
It is estimated on 2 random slot substitutions per batch, with κ fixed as the median ratio at initialization.
It is not part of the main proposal: on the current evidence (F5) it would add cost with no expected benefit.

### 3.5 Failure-mode tests (pre-specified; run at the midpoint checkpoint and the final checkpoint of every HRC run)

All of these are computed on dev2 contexts 0–255 (held out from training) and both seeds, under fixed keys. Each test has a
threshold fixed now. "Matched keys" means that every compared variant is realized with the same realization keys.

| # | failure mode | measurement | flag (fixed now) | consequence |
|---|---|---|---|---|
| T1 | **posterior collapse** | per-slot KL(q_i ‖ p_fac,i) on held-out data, with λ = 0; active slot = mean KL > 0.1 nats | at either level, < 25% of slots active, or total level KL < 2 nats | at the midpoint, at both seeds: **stop the run** and report |
| T2 | **loss of informative concepts** | (a) ORACLE: LEGAL / VREF when realizing the posterior plan of the true future. (b) posterior gain G = L_MD(v \| c, z hidden) − L_MD(v \| c, z ~ q), in nats per video | ORACLE LEGAL < 0.55 at the midpoint, or < 0.60 at the end; or G ≤ 0 | midpoint, both seeds: **stop**. End: report as a failure of H-rate |
| T3 | **no emergent coarse level: z¹ carries little of the plan** | NOPLAN = realization with z fully hidden. ORACLE_z¹ = z¹ from q, z² hidden. ORACLE_full | (ORACLE_z¹ − NOPLAN) < 0.5 × (ORACLE_full − NOPLAN), in LEGAL | the hierarchy is reported as **not emergent**. Revision results are then uninterpretable as coarse-concept revision |
| T4 | **a nominal coarse level: z¹ is ignored once z² is present** (the A_ovr pattern) | expected trajectory displacement under matched keys: D¹ = replace z¹ with a random plan, z² kept; D² = replace z² with a random plan, z¹ kept. Signed vectors are compared before magnitudes, with noise removed by split-half estimates (review item 3 method) | D¹ < 1.0 px per tracked position, or D¹ < 0.25 × D² | the coarse level is **nominal** |
| T5 | **duplication instead of refinement** | the reduction in z²'s rate from conditioning on z¹: KL(q(z²) ‖ p_fac(z² \| c)) − KL(q(z²) ‖ p_fac(z² \| c, z¹)) (an extra role-B-style pass with z¹ hidden, evaluation only); and the share of z¹'s information recoverable from z² (a probe accuracy of z¹ from z² on held-out data) | reported, with no threshold. A z¹-from-z² probe accuracy above 0.9 indicates duplication | descriptive |
| T6 | **the within-level shortcut returns** | the PPL-3 shortcut measures on p_mask: CE drop from m = 0 to m = 1 visible same-level slots, and context KL at m = 8 | CE drop more than 1 nat above SS's value at both seeds | reported as the shortcut returning |
| T7 | **sampling prior vs bound prior** | KL(q ‖ p_mask) vs KL(q ‖ p_fac); PRIOR LEGAL with p_mask vs with p_fac (independent slot sampling) | none | descriptive. It shows whether the within-level prior is needed at all |

- **A_ovr itself fails T4, which is why T4 is needed.** In Stage 0-CPU, replacing all 20 coarse tokens with random codes moved
  decoded trajectories by about 0.2 px, while a decode from the coarse levels alone was about 11 px off.
- A label such as "coarse-to-fine concept hierarchy" is earned only by passing T3 and T4.

## 4. How HRC differs from what has been run

| | G-FLAT | G-HIER | LAT40SG / SS (PPL-3/4) | CGC (not trained) | **HRC** |
|---|---|---|---|---|---|
| learned plan | no | no (designed coarse group) | yes | yes | yes, two levels |
| prior gradient into the encoder | — | — | blocked (open path harmful) | — (credit by realizer) | **only an exact KL to the factorized context-only prior** |
| coarse-given-fine conditional | yes, over A_ovr tokens | no | no | no | **yes, over learned concept levels** |
| revision | no | no | no | no | **pseudo-likelihood-gated resampling** |
| scale entanglement | — | residual groups | flat slots | flat slots | **nested-dropout order, not residual** |

## 5. Related work and a critical novelty assessment

| line | closest work | overlap with HRC | what is not covered there |
|---|---|---|---|
| hierarchical discrete latent VAEs | VQ-VAE-2 (Razavi 2019); HQA (Williams et al. 2020); NVAE (continuous) | multi-level latents, prior per level | no coarse-given-fine conditional; levels are sampled once, top-down |
| tokenizer trained for its prior | **LARP** (ICLR 2025: AR prior loss back-propagated into a video tokenizer); CRT (Ramanujan et al. 2024, from memory); MAETok / VA-VAE / "diffusability" (2025–26) | **closest to the rate term:** a prior loss shapes the tokens | LARP's prior is autoregressive over the same tokens. It can therefore reward within-sequence predictability, the shortcut PPL-3 measured. HRC's rate is context-only and factorized per level by design. LARP's tokens are not hierarchical and are not revised |
| coarse-to-fine ordered 1D tokens | **FlexTok** (ICML 2025, nested dropout); One-D-Piece | ordering by nested dropout | ordered tokens are generated once, autoregressively; nothing revises earlier tokens |
| coarse-to-fine generation | VAR (2024); HMAR (CVPR 2025); MilliVid (2026) | hierarchical scales | top-down only. HMAR masks within a scale; no fine-to-coarse revision found |
| masked generation with revision | MaskGIT; **Token-Critic** (ECCV 2022); ReMDM (NeurIPS 2025); training-free self-correction (2026) | resampling of low-scoring tokens | these revise observation tokens at one level, with an external critic (Token-Critic) or remasking. They do not revise *learned concept levels* using fine evidence |
| any-subset conditionals | G-FLAT itself; MAR (NeurIPS 2024); Diffusion Forcing (NeurIPS 2024, independent per-token noise levels) | independent mask/noise rates per segment | Diffusion Forcing varies noise per frame over time; HRC varies it per abstraction level |
| effect-defined equivalence | bisimulation (DBC, ICLR 2021); MDP homomorphisms (van der Pol 2020); value equivalence | equivalence defined by consequences | those are about control and state abstraction. HRC needs only the generative case, and handles it by rate canonicalization |
| latents learned by effect | Genie (2024); LAPO (ICLR 2024) | a VQ bottleneck learned through its effect on the next frame | per-step action latents with no hierarchy or revision; the prior over them is not the object of study |
| concept-level language modeling | Large Concept Models (2024); Coconut (2024); H-Net dynamic chunking (2025–26); block / masked diffusion LMs | predict in a learned concept space; learned chunking | text, a single level or a learned chunking, no cross-level revision |

**Assessment, written to be hard on the proposal.**
- Every component has a precedent. Rate-shaped tokens (LARP/CRT), ordered coarse-to-fine latents (FlexTok), resampling of
  low-scoring tokens (Token-Critic/ReMDM) and any-subset masked training (MaskGIT/MAR/G-FLAT) are all published.
- What I have not found published is the conjunction of three things:
  1. a **context-only, factorized-per-level rate** designed against a measured within-level shortcut;
  2. **revision of learned concept levels from fine evidence** through the model's own conditionals;
  3. a controlled environment where both can be checked against known valid futures.
  The search was not exhaustive (§Sources); a closer match may exist.
- A reviewer would reasonably call this "LARP + FlexTok + Token-Critic on a toy dataset". It becomes a meaningful contribution only
  if one of these holds:
  1. H-rev passes and revision fixes real errors at matched compute, which is evidence that fine-to-coarse revision works for
     learned concepts;
  2. H-arch passes, so a learned concept hierarchy finally beats the no-plan baseline. That would be the first time in this line
     of work. Every learned plan so far has lost to G-FLAT / G-HIER by 0.08–0.15.
- Without one of those it is a negative result. It would still be useful as a measured negative result, but it would not be an
  architectural contribution.

## 6. Conditional experimental plan (each stage needs your approval; budgets are caps)

### Stage 0: training-free go/no-go on existing G-FLAT checkpoints (GPU, ≤ 1.5 GPU-h; dev pools only)
- **Question.** G-FLAT already has any-subset conditionals over all 340 A_ovr tokens, including coarse-group-given-fine.
  - Do those conditionals detect harmful generated tokens?
  - Does revision driven by them improve generation at matched compute?
  If the answer is no here, where the conditionals exist and are trained, revision of learned concepts is unlikely to be the lever.
- **Data.** 512 dev3t contexts, 4 samples each, from GFLAT_s40 and GFLAT_s41 (existing `gen.pt`).
- **Measures** (fixed now):
  1. **Token level.**
     - Take each sample, and for each of 16 random coarse-group tokens substitute the true-future token at that position.
       Then regenerate the remaining *fine* tokens. A token is "harmful" if this substitution **lowers** the sample's mean
       per-frame trajectory error (over the 3 realization keys) by more than 1 px. That is, the original token was hurting
       the sample.
     - Score: s_i = log p(x_i | x₋ᵢ, c), computed in a single pass with position i masked.
     - Outcome: AUROC of −s_i for harmful vs not, with held-out halves split by context.
  2. **Sample level.** AUROC of the mean pseudo-log-likelihood for precise vs not, under both definitions.
  3. **Revision.** One and two sweeps of §2.4 (k = 2 coarse tokens) vs best-of-N under the same score, at equal forward passes.
     Outcomes: precision (both definitions), COV, and IDN failure.
- **Decision rules, fixed now.**
  - **GO for the full HRC**, both seeds: the token-level held-out AUROC is ≥ 0.70 **and** revision beats best-of-N in precision by
    ≥ 0.03 with the 95% CI above 0.
  - **PARTIAL**: AUROC ≥ 0.70 but no revision gain. Proceed with HRC minus revision (H-rate only) and report revision as not
    useful at this scale.
  - **NO-GO for revision**: AUROC < 0.70. Revision is dropped. I would return with the rate-only design and its expected value
    before asking for any training.

### Stage 0-CPU (no approval needed beyond this proposal's acceptance; CPU only)
1. **Effect-redundancy of the A_ovr tokens.**
   - Substitute true-future tokens with nearest-neighbor and random codes, decode with the tokenizer, and measure the per-frame
     trajectory displacement.
   - This tells whether G-FLAT's own targets are effect-redundant (many token sequences, one video), which would bound what any
     token-level prior can reach.
2. **Fix the branching-intent evaluator** (review item 4) and re-run `bi_validate` as a **new, separately named validation**. The
   preserved failed `validation.json` is not overwritten.

### Stage 1: HRC implementation and tests (CPU only; no approval needed for code, approval needed before Stage 2)
- Unit tests:
  - the analytic KL equals a Monte-Carlo estimate;
  - no gradient reaches E from L_prior or L_rev;
  - the factorized rate's prior cannot see same-level slots (an attention-mask test);
  - the nested-dropout schedule is applied;
  - the parameter count matches G-FLAT within ±5%;
  - a smoke train of 50 steps runs on CPU.

### Stage 2: HRC training vs G-FLAT and G-HIER (GPU, ≤ 12 GPU-h, needs approval)
- **Arms** (seeds 40 and 41, matched compute: 7,500 steps × batch 32, the same 240k videos):
  1. **HRC**, the full design;
  2. **HRC-SG**: the same, with the rate's gradient into E blocked. This isolates H-rate, and it is the SS-like control;
  3. **HRC-noREV**: no extra training run. HRC's checkpoint with R = 0. Free.
  G-FLAT and G-HIER are the existing checkpoints, scored on the same contexts and draws.
- **Outcomes** (dev3t, as PPL-4): PRIOR precision under both definitions, COV, IDN failure, ORACLE, the shortcut measures, and
  posterior total correlation.
- **Primary comparison.** HRC (best of R ∈ {0, 1, 2}, chosen on dev2, then scored on dev3t) − G-HIER in precision. Margin 0.03, at both seeds, 95% CI above 0. This is H-arch.
- **Secondary comparisons.** HRC − HRC-SG (H-rate). R = 1 vs R = 0 at matched compute (H-rev).
- **Stop rule.** If HRC's ORACLE falls below 0.55 at the midpoint checkpoint at both seeds, stop and report. That is the PPL-3
  failure mode returning.

### Stage 3: generalization on branching intent (GPU, ≤ 6 GPU-h, needs approval; only after a Stage 2 GO and a passing new evaluator validation)
- The same three arms on the branching-intent environment.
- Additional outcome: whether revision changes the **coarse intent** when late fine evidence contradicts it. This is the
  NCM motivating case, measured with the corrected evaluator.

### Never, under any stage
- opening confirm3 or confirm2;
- writing the closed ledgers;
- tuning β, free bits, K1/K2 or k after seeing outcomes;
- any action on other users' processes.

## 7. Decisions needed from you
1. Approve Stage 0 (≤ 1.5 GPU-h, existing G-FLAT checkpoints, training-free), or ask for changes to its decision rules.
2. Approve the Stage 0-CPU items: the A_ovr effect-redundancy analysis, and a corrected branching-intent evaluator under a new name.
3. Confirm that HRC is the architecture to pursue if Stage 0 passes. Alternatively, choose rate-only (H-rate) from the start.
4. Stages 2 and 3 are listed for planning only. I would come back with Stage 0 results before asking for them.

## Sources
- LARP: https://arxiv.org/abs/2410.21264
- FlexTok: https://arxiv.org/abs/2502.13967
- Token-Critic: https://arxiv.org/abs/2209.04439 ; MaskGIT: https://arxiv.org/abs/2202.04200
- ReMDM (remasking discrete diffusion): https://arxiv.org/abs/2503.00307
- VAR: https://arxiv.org/abs/2404.02905 ; HMAR: https://arxiv.org/abs/2506.04421
- MAR (diffusion loss): https://arxiv.org/abs/2406.11838 ; Diffusion Forcing: https://arxiv.org/abs/2407.01392
- FSQ: https://arxiv.org/abs/2309.15505
- Genie: https://arxiv.org/abs/2402.15391 ; LAPO: https://arxiv.org/abs/2312.10812
- DBC (bisimulation): https://arxiv.org/abs/2006.10742 ; MDP homomorphisms: https://arxiv.org/abs/2002.11963
- Clockwork VAE: https://arxiv.org/abs/2102.09532
- Large Concept Models: https://arxiv.org/abs/2412.08821 ; Coconut: https://arxiv.org/abs/2412.06769
- H-Net (dynamic chunking): https://arxiv.org/abs/2507.07955
- MilliVid / HDR: https://arxiv.org/pdf/2606.09056
- Keep-or-Drop adaptive video tokenizer (joint mask prior): https://arxiv.org/pdf/2608.24293
- Composable visual tokenizers / generator-free learnability diagnostics: https://arxiv.org/pdf/2602.03339
- From memory, not re-fetched this session: VQ-VAE-2 (Razavi et al. 2019); HQA (Williams et al. 2020); NVAE (Vahdat & Kautz
  2020); CRT, "When worse is better" (Ramanujan et al. 2024); nested dropout (Rippel et al. 2014); MAETok and VA-VAE (2025).
- arXiv ids for FlexTok, ReMDM, HMAR, MAR, Diffusion Forcing, Genie, LAPO and Clockwork VAE are from memory. The papers themselves
  were confirmed in this session's searches; the exact ids should be re-checked before citation.

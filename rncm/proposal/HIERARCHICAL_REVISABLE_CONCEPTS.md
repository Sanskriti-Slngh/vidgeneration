# Proposal: Hierarchical Revisable Concepts (HRC), a rate-canonicalized concept hierarchy with any-level revision

**Status:** proposal for review.
- No HRC training has been run.
- Stage 0, the training-free test on G-FLAT, has been run under approval: **NO-GO for revision** (`study3/stage0/REPORT_STAGE0.md`).
  Revision is removed from the primary design.
- Every training stage in §6 needs your approval.

**Revision log.**
- *2026-12-29 (after review):*
  - §2.3 rewritten. The first draft's claim that the objective was "the variational bound" is withdrawn. It is replaced by a
    derivation that separates the bound term from the auxiliary terms, and a per-token vs per-video scale error is fixed.
  - Collapse, informativeness and hierarchy-emergence tests added (§3.5).
  - The implementation plan is revised (§6).
  - The Stage 0 result is incorporated: §0, F9–F10, role V removed, revision deferred to a descriptive check, and §6 replaced by
    Phases A–D.
  - Terminology: "precision" in the Study 3 tables is LEGAL = 1 − ILL. VREF denotes valid-reference precision.
**Companion review:** `rncm/study3/cgcdiag/REVIEW_CGCDIAG.md` holds the evidence: items 1–4 of the review request and the measurements behind each design choice.
**Unchanged:** the V-C verdict of the CGC diagnostic stands, and CGC is not trained. confirm3, confirm2 and the Study 1 pool stay sealed. No closed ledger is written, and no earlier verdict changes.

## 0. Bottom line (revised after Stage 0, 2026-12-29)

- **Stage 0 result: NO-GO for revision.** Training-free self-consistency revision on G-FLAT failed every preregistered rule at
  both seeds:
  - G-FLAT's coarse-given-fine conditionals do not detect harmful coarse tokens (held-out AUROC 0.47–0.49, threshold 0.70).
  - One revision sweep does not beat best-of-N at matched passes, FLOPs and latency (Δ LEGAL −0.003 / +0.005).
  - Guided revision is indistinguishable from random-position revision.
  - Scope, as preregistered: this is evidence against **training-free self-consistency revision on G-FLAT**, not against
    learned hierarchical revision in general. Details: `study3/stage0/REPORT_STAGE0.md`.
- **Why it failed, and why that matters for the architecture (F9, F10).** A_ovr's coarse token groups are **nominal**: the
  decoder ignores them once the fine groups are present. Randomizing all 20 coarse tokens moves trajectories by about 0.2 px.
  There were no coarse decisions to detect or revise. The "hierarchy" that G-HIER exploits and G-FLAT ignores is not a
  hierarchy of decisions. That makes the case for a **learned** concept hierarchy, and it makes T3/T4 (does a real coarse level
  emerge?) central tests rather than side checks.
- **Recommendation: HRC without revision as the one architecture to test, in a single decisive run.**
  - **Design:** a bidirectional masked model over `[context | z¹ | z² | v]`. Concepts come from a posterior encoder. The
    encoder's only extra gradient is an exact per-level rate to a prior that sees only the context and coarser levels.
  - **Removed:** the revision head (role V, L_rev) and revision at inference. Its row share goes to the realizer.
  - **Kept as a free, descriptive check:** revision on learned levels can be re-measured training-free from the any-subset prior
    rows, and only if T3/T4 show a non-nominal coarse level. It is not part of any decision.
- **Success means beating G-HIER and G-FLAT,** not lowering a training loss.
  - One run per seed at G-FLAT's training budget, compared on the existing baseline scoring files.
  - Collapse and informativeness stop rules at the midpoint.
  - Ablations only after a win.
  - **If HRC fails the primary comparison at both seeds, this line stops.** No loss-weight or schedule follow-ups. I would come
    back with the negative result and a structurally different option.
- **Honest expected value.**
  - To beat G-HIER by the 0.03 margin, HRC's sampled-plan LEGAL must reach about 0.57.
  - The best learned-plan prior so far (SS) reached 0.39–0.44, with posterior plans at 0.65–0.67.
  - So HRC must close roughly 60% of the prior gap measured in PPL-4. Its two mechanisms aimed at that gap, an exact
    context-only rate and a two-level factorization, are new to this line. But nothing so far shows a learned prior closing more
    than a small part of it.
  - My estimate is a **20–30% chance** of passing the primary comparison. Even a failure would decide cleanly whether a learned
    concept hierarchy helps on this data.
- **Novelty is modest at the component level** (§5). The paper case rests on H-arch, a learned concept hierarchy beating the
  no-plan baselines, plus measured emergence or non-emergence of a coarse level (T3/T4).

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
| F9 | G-FLAT's coarse-given-fine PLL does not detect harmful coarse tokens (held-out AUROC 0.47–0.49 under both labels). One revision sweep does not beat best-of-N at matched passes, FLOPs and latency, and equals random-position revision. | Stage 0 | revision removed from the primary design. Any later revision claim needs a non-nominal coarse level first |
| F10 | A_ovr's coarse groups are nominal. Randomizing all of G0 / G1 moves trajectories 0.15 / 0.25 px, while coarse-only decodes are about 11 px off. Single tokens at every level are effect-redundant (median ≤ 0.07 px; re-encoding snaps back 58–80%). Trajectory content sits in G3. | Stage 0-CPU | the designed token hierarchy is not a hierarchy of decisions, which motivates learned concepts. A coarse level must be **shown** to emerge (T3/T4) |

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
| L_rev: CE(sg q(z¹), M) on rows with z¹ partly masked and z², v partly visible | trains the coarse-given-fine conditional for revision | not in any bound. **Removed after the Stage 0 NO-GO** |
| straight-through gradient for z ~ q in E_q[L_MD] | gradient estimator | biased gradient; the objective value is unaffected. Fixed now, following the PPL-4 SS precedent. The rate gradient is exact |

**Rows, one M pass each.** Compute per step matches G-FLAT's one pass per row, plus the encoder. Every row draws z ~ q, then
takes one role. Each role's loss is divided by its share, so its expected weight is exactly the weight written above:

| role | share | visible to M | loss | gradient into E |
|---|---|---|---|---|
| R: realizer, full plan | 0.45 (was 0.35; takes V's share after Stage 0) | c, z¹, z²; v masked at t ~ U(0, 1) | (1/t)-weighted masked CE (part of L_MD) | yes (straight-through) |
| R1: realizer, coarse plan only | 0.10 | c, z¹; z² hidden; v masked at t | (1/t)-weighted masked CE, auxiliary | yes (straight-through) |
| A: rate and prior, coarse | 0.15 | c only (z¹, z², v all masked) | KL¹ with free bits. The same pass gives the t₁ = 1 prior rows | **yes, exact** |
| B: rate and prior, fine | 0.15 | c, z¹ (z², v masked) | KL² with free bits | **yes, exact** |
| P: within-level prior | 0.15 | c; z¹ masked at t₁, z² masked at t₂, independent U(0, 1); coarser level visible when the finer level is the target; v masked | CE(sg q, M) at masked slots | no |
| ~~V: coarse-given-fine~~ | ~~0.10~~ **removed after Stage 0** | — | — | — |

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
2. **Revision: deferred after the Stage 0 NO-GO.** The primary design uses R = 0. The procedure below is kept as a descriptive, training-free check, run only if T3 and T4 pass. It uses the role-P conditional p(z¹ | c, z² partly visible) in place of the removed L_rev head. Original text:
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
2. **H-rev (not supported on G-FLAT by Stage 0; deferred).** The coarse-given-fine conditional flags harmful coarse decisions, and revising them helps at matched compute.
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
| revision | no | no | no | no | removed after Stage 0; descriptive check only if T3/T4 pass |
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

## 6. Implementation plan (revised after Stage 0; each GPU phase needs your approval; budgets are caps)

### Done: Stage 0 and Stage 0-CPU (approved 2026-12-29)
- Results are in `study3/stage0/REPORT_STAGE0.md`. GPU used: 0.62 of 1.5 GPU-h.
- **NO-GO for revision.** Following the preregistered rule, revision is removed from the primary design (§0, §2.3).
- The A_ovr redundancy analysis is done (F10). The corrected branching-intent evaluator `validation_v2.json` passes (§6, Phase D).
- **Superseded, kept for the record:** the earlier Stage 1–3 text, which included revision arms and HRC-SG in the main run, is
  replaced by Phases A–D below. The Stage 0 protocol and decision rules are in `study3/stage0/PROTOCOL_STAGE0.md`.

### Design changes after Stage 0 (fixed before any HRC training)

| item | before | now | reason |
|---|---|---|---|
| role V (coarse-given-fine, L_rev) | share 0.10 | **removed** | Stage 0 NO-GO |
| role R (realizer, full plan) | 0.35 | **0.45** | V's share goes to the term that matters for H-arch |
| revision at inference (§2.4.2) | R ∈ {0, 1, 2} | **R = 0 only.** Training-free revision via role-P conditionals is descriptive and runs only if T3 and T4 pass | Stage 0; no revision claim without a real coarse level |
| main-run arms | HRC, HRC-SG, HRC-noREV | **HRC only** | priority is beating the baselines; ablations only after a win |
| everything else in §2 (λ = 0.5, K1 = 8, K2 = 16, C = 256, nested dropout 0.5 / 0.1, encoder size, L_MD with 1/t weighting, nats per video, β = 1) | — | unchanged | fixed before training; no search |

### Phase A: implementation and correctness tests (CPU only; no GPU; starts on acceptance of this plan)

**Update 2026-12-30.** Phase A is approved and implemented in `rncm/hrc/`. The normative implementation document is
`hrc/PROTOCOL_HRC.md`, which supersedes the details below where they differ:
- roles R0 / R2 added for the hierarchy tests;
- the ARDM form of the bound;
- generator-only parameter matching, with the encoder counted in FLOPs;
- the measured compute ratio is 1.057×;
- revision follow-up per §8 there.

The user's 2026-12-30 interpretation also applies: a failure is diagnosed by mechanism and is not read as evidence
against learned hierarchies or revision in general.

Code goes in a new folder, `rncm/hrc/`. Existing code is imported, never modified.

The tests below must all pass before Phase B is requested:

1. **Bound correctness on a toy problem with an exact likelihood.**
   - Use a 6-token, 3-symbol sequence model, for which −log p(v) is exact by enumeration.
   - Check E[L_MD] ≥ −log p^∞ with Monte Carlo over t and masks, then the full L_bound ≥ −log p(v | c), with z enumerable.
   - Check that the 1/t weighting gives the bound and that the per-token mean does not. This guards against the scale error
     withdrawn in §2.3.
2. **Rate correctness.**
   - The analytic per-slot categorical KL equals a Monte-Carlo estimate within 1%.
   - KL² uses p_fac(z² | z¹, c) with z¹ drawn from q.
   - With free bits, the logged evaluation value uses λ = 0.
3. **Visibility masks.**
   - Attention-mask tests show that in roles A and B no same-level slot and no v token is visible.
   - Perturbing a hidden slot changes no output logit at the target slots, within fp32 tolerance.
4. **Gradient isolation.**
   - E receives gradient only from the R and R1 terms (straight-through) and the A and B terms (exact). It receives none from
     role P.
   - Checked with `autograd.grad` on each term separately.
5. **Collapse and nesting diagnostics.**
   - The T1–T5 measurement code runs end to end on a randomly initialized model.
   - On a constructed toy case, T4 returns "nominal" for a decoder that ignores z¹ and "non-nominal" for one that uses it. This
     uses the review item 3 split-half method, so the test is known to detect the A_ovr pattern.
6. **Parameter and compute match.**
   - M plus E is within ±5% of G-FLAT's 12.635 M parameters.
   - FLOPs per training step are measured with `FlopCounterMode` against G-FLAT's step. Expected about 1.25× (encoder pass plus
     24 slot positions). Training is matched by steps and videos (7,500 × 32, the same 240k-video stream). The FLOP ratio is
     reported, and the scaling check in Phase B prices it.
7. **CPU smoke run.** 50 steps at batch 4 with all roles. The losses are finite, and the rates move away from initialization.
8. **The item-1 finite-difference check, ported to HRC's losses,** so that after training it can be run on the checkpoint (CPU).

### Phase B: the decisive run, HRC vs G-FLAT and G-HIER (GPU, cap 8 GPU-h, needs approval)

- **Arms.** HRC at seeds 40 and 41.
  - 7,500 steps at batch 32, on the same 240k-video data stream as G-FLAT / G-HIER.
  - G-FLAT and G-HIER are the existing checkpoints, with their existing dev3t scoring files and bootstrap draws (as in PPL-3/4).
- **Compute fairness.**
  - HRC costs about 1.25× G-FLAT's training FLOPs. G-FLAT's `gen_120k` checkpoint (half the steps) is scored against `gen.pt`
    on the same pool, so the gain per unit of compute in the baseline is measured, not assumed.
  - If HRC wins by less than G-FLAT's measured gain over the corresponding ~25% of extra compute (interpolated from the
    120k → 240k slope), the win is reported as **not compute-robust**.
  - Inference: HRC uses 8 generator passes (z¹, z², then v) plus no encoder, the same as G-FLAT's 8. FLOPs are measured.
- **Midpoint checkpoint (step 3,750): T1 and T2 at both seeds.**
  - If T1 (collapse) or T2 (ORACLE LEGAL < 0.55, or gain ≤ 0) flags at both seeds, stop and report. This saves the second half
    of the budget.
- **End: primary comparison (H-arch), thresholds as preregistered in the earlier §6.**
  - Sampled-plan HRC − G-HIER ≥ 0.03 in LEGAL, with the 95% CI above 0, at both seeds.
  - Also ≥ 0.03 in VREF at both seeds. VREF is computed for HRC, G-FLAT and G-HIER on dev2 contexts 256–2047 (stored 64
    references; disjoint from the T-test contexts), from 4 samples per context generated with fixed keys. That is about
    0.3 GPU-h for the baselines, included in the cap.
  - The same comparison against G-FLAT is reported.
- **Also at the end.**
  - T1–T7 in full.
  - COV / ceiling, IDN failure, ORACLE.
  - The PPL-3 shortcut measures.
  - Posterior total correlation.
  - Training-free revision on learned levels (descriptive, only if T3 and T4 pass).
- **Budget estimate.**
  - Training: about 1.6–2.0 h per seed on the shared GPU. G-FLAT took 1.25–1.4 h; HRC is ×1.25.
  - Evaluation: about 0.8 h per seed.
  - Baseline VREF scoring and the `gen_120k` check: about 0.5 h.
  - Total about 5–6 GPU-h, with cap 8. The same profile-then-fallback rule as Stage 0 applies.
  - If the profiled projection exceeds 7 h, the evaluation pool is reduced first, never the training steps.
- **Decision.**
  - **GO:** proceed to Phase C and Phase D.
  - **Fail at both seeds:** stop this line, report, and propose a structurally different option. No reweighting, schedule or
    λ follow-ups.
  - **Split seeds:** report as inconclusive and return for a decision. No third seed without approval.

### Phase C: attribution, only after a Phase B GO (GPU, cap 6 GPU-h, needs approval)
- **HRC-SG:** the rate gradient into E is blocked. This attributes the gain to H-rate.
- **HRC-1L:** one level, 24 slots. This attributes the gain to the hierarchy, and is read together with T3/T4.
- Both at seeds 40 and 41 at the same budget. The primary metric is the same as Phase B.

### Phase D: generalization on branching intent, only after a Phase B GO (GPU, cap 6 GPU-h, needs approval)
- HRC vs the G-FLAT-recipe baseline on the branching-intent environment, scored with the **v2 evaluator**
  (`branchintent/bi_validate_v2.py`, `validation_v2.json`, all 14 checks pass).
- The heading readout is validated against dominant intent. Final-intent claims are restricted to identifiable samples, as
  documented in `validation_v2.json`.
- **Descriptive:** whether z¹ encodes the dominant intent (a probe) and whether late fine evidence changes it. This is the NCM
  motivating case. It is measured, not assumed.

### Never, under any phase
- opening confirm3 or confirm2;
- writing the closed ledgers;
- tuning β, free bits, K1/K2, shares or schedules after seeing outcomes;
- any action on other users' processes.

## 7. Decisions needed from you
1. Accept the post-Stage-0 design changes (revision removed, R share 0.45, HRC-only main run) and Phase A (CPU only).
2. Phase B (cap 8 GPU-h) would be requested only after Phase A's tests pass. Its thresholds are those above, carried over
   unchanged from the earlier §6.
3. The stop commitment: if Phase B fails at both seeds, this line ends without incremental loss experiments.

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

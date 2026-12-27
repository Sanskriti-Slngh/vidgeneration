# [SUPERSEDED by ARCHITECTURE_NEXT.md revision 2, 2026-12-27; kept for the record] Next architecture: a predictable, self-ordered plan latent (proposal after Study 3 and follow-up F1)

Date: 2026-12-27. Status: **proposal only**. Nothing here has been trained or run. It needs a new compute approval; the Study 3 tier closed at 11.53 / 12 GPU-h.

Evidence: `REPORT_S3.md` §3–§8; `results/s3/followup/{f1_analysis, prior_hole, explore_arms_fwd2only, s_arm_val, gnoise_grad_check}.json`.

## 0. Goal, and what the evidence allows

**Goal (user, Phase 4):** a video generator that learns its own hierarchical representation of a video's dependencies, coordinates generation through it and refines progressively. It should eventually reconsider earlier decisions, and no level is assigned by hand to motion, objects or texture.

**What Study 3 + F1 support, and what they do not:**

| candidate component | evidence | include now? |
|---|---|---|
| learned abstract (non-decoded) plan tokens | G-LAT coordinates (κ_T 0.26 / 0.33); with the right latent, precision equals G-HIER's (0.53) and the video tracks the true future to 3.3 px; a fixed latent leaves 0.24 of the simulator's spread to realization | **yes**: the representation works as a plan |
| making the plan *predictable* by its prior | prior draws sit off the posterior set (nearest-posterior Hamming 17.6 vs 12.1 between posteriors); a prior draw is about as harmful as another context's latent (precision 0.17–0.19 vs SHUF 0.15); the training step gives the posterior no gradient toward predictability | **yes**: this is the revealed limitation |
| a learned order / hierarchy *inside* the plan | indirect only: G-HIER's plan (4 then 16 nested coarse tokens) is predicted well; G-LAT's flat 20-token plan (1,024 codes, near-uniform use) is not | **yes, as a separately ablated component** |
| hierarchical or learned-order *realization* | F1: coarse-to-fine order and group-aligned commitment change nothing (≤ 0.026, both seeds); G-FLAT ≈ G-HIER | **no** |
| multiple learned groups / content-dependent token allocation | no evidence either way | **no** (later) |
| cross-level revision (reconsidering earlier decisions) | Study 1 H-R not supported (revision moved coarse codes *away* from the oracle); recovery rates here are low (0.16–0.23) | **no**: long-term objective, after a predictable plan exists |
| more realization passes | Study 1: 4 / 8 / 16 passes equal | **no** |

The smallest change that addresses the revealed limitation is to change **how the plan latent is learned**, not how the video is realized.

## 1. Primary recommendation: PPL, the Predictable Plan Latent

Start from G-LAT unchanged (the same generator, posterior encoder, 20 plan tokens, sampler and evaluation) and add two components.

### Component A: prior-predictability of the posterior (rate term)

**Change:**
- Let q(k | x, ctx) be the posterior's soft assignment of plan token j to the 1,024 codes, a softmax over the cosine similarities already computed by the VQ.
- Let p(k | ctx, S_<) be the prior's logits at the S positions (the masked CE that G-LAT already trains).
- Add L_pred = β · max(λ_free, H(q_j, sg[p_j])) to the posterior encoder's loss: the cross-entropy of the posterior's code distribution under the stop-gradient prior, with a free-bits floor λ_free per token.
- The prior keeps its existing CE toward the hard posterior codes.
- Together these form the discrete-VAE rate term, split into a prior-fitting part and a posterior-regularizing part.

**What each element of the case is:**

| element | content |
|---|---|
| motivating result | ORACLE − PRIOR precision +0.36 / +0.34; SHUF ≈ PRIOR; prior draws 17.6 vs 12.1 Hamming from the posterior set |
| failure addressed | prior holes: the posterior uses a high-rate code (≈ 6.84 nats per token, near-uniform over 1,024) whose joint structure the prior cannot reproduce, and nothing in training asks it to |
| why G-LAT cannot | `latent_gen.step_loss` trains the prior on the posterior's *integer* codes, so the posterior receives gradient only from the realization loss and the commitment term; predictability is never optimized |
| closest precedents | VAE rate / KL term and free bits (Kingma et al. 2016); dVAE (DALL·E); the prior-hole literature (Dai & Wipf 2019 two-stage VAE; Aneja et al. 2021 NCP-VAE); **LARP** (video tokenizer trained with a jointly learned autoregressive prior); **CRT** (tokenizer latents trained for next-token predictability, "When Worse is Better") |
| potential novelty | small as a loss. The contribution would be using it for a **plan** latent that coordinates parallel video realization, and showing with the latent-swap diagnostic that it closes prior holes without losing coordination (κ_T) |
| falsifying ablation | PPL with β = 0 (= G-LAT plus component B only). Component A is falsified if precision and the nearest-posterior Hamming gap do not improve over β = 0 at both seeds, or if κ_T falls below G-LAT's (collapse) |

**Expected risk:** posterior collapse. The plan becomes predictable by becoming uninformative. The free-bits floor guards against it. G6 (posterior gain ≥ 0.05 nats) and κ_T detect it.

### Component B: self-ordered plan tokens (nested dropout)

**Change:**
- During posterior training, keep only the first m of the 20 plan tokens visible to the realizer, with m drawn from a truncated geometric distribution, as in nested dropout (Rippel et al. 2014) and FlexTok / Semanticist-style ordered 1-D tokens. The rest are masked.
- The realizer must therefore make the best of any prefix, so early tokens carry the most decisive information. The hierarchy is learned, not assigned.
- The prior samples plan tokens in index order: one token per pass for the first few, more per pass later. That puts the TC-expensive commitments where the information is concentrated.

| element | content |
|---|---|
| motivating result | a coarse, nested plan (G-HIER's 4 + 16) is predicted well; G-LAT's unordered, uniform-rate plan is not; F1 shows ordering helps nowhere in *realization*, so if order matters it must be inside the plan |
| failure addressed | a flat plan whose 20 tokens must be committed jointly in 4 parallel passes, paying the conditional total correlation; the prior reproduced per-token frequencies but not their joint structure |
| why G-LAT cannot | its plan tokens are exchangeable, so no order exists for the prior to exploit |
| closest precedents | nested dropout (Rippel 2014); FlexTok, Semanticist, DetailFlow (ordered coarse-to-fine 1-D tokens); Kaiser et al. 2018 (a short latent generated first); VQ-VAE-2 / Jukebox (a top-level prior before upsamplers) |
| potential novelty | an ordered plan that is learned for coordination of stochastic futures rather than for reconstruction, with its depth usable as an adaptive commitment budget. That is the user's "learned hierarchy", and later the substrate for adaptive depth |
| falsifying ablation | PPL without nested dropout (= G-LAT + A). Component B is falsified if neither precision nor the prior-hole gap differs, or if the prefix curve (precision vs m) is flat, which would mean no learned ordering |

### What stays exactly as in G-LAT

- tokenizer (A_ovr, frozen);
- generator size;
- realization masks and sampler: C1, 8 calls in total;
- training videos (240k);
- evaluation (eval3 std + dev3t trajectories + the F1 latent-swap diagnostic).

**One recipe correction is applied to every new arm alike:** the prior's row share goes from 25% to 40%. Its CE (loss_s 5.30 / 3.95 nats vs ln 1,024 = 6.93) suggests under-training. This is a recipe change, not architecture, and it is reported as such.

## 2. Ordering of work, with a training-free step first

**Step 0 (≈ 0.2 GPU-h, no training; can falsify the need for A / B).** Resample G-LAT's plan with sequential S decoding (20 passes, one token each) and at temperatures 1.0 / 0.85 / 0.7. Realization stays C1.
- **If precision rises to within 0.05 of ORACLE:** the hole is a *sampling* (TC) problem. The recommendation shrinks to "a sequential plan prior" (component B's sampler alone), and training PPL becomes optional.
- **If precision stays near 0.18:** the prior *model* is the limit. Proceed with steps 1–2.

**Step 1 (fallback, ≈ 2 GPU-h): a two-stage dedicated prior.** Freeze the G-LAT posterior and realizer, and train a separate small prior network on the posterior codes (VQ-VAE-2 style).
- This tests whether a better-fitted prior suffices *without* changing the latent.
- If it reaches ORACLE − 0.05, it is the cheapest working system, and PPL's claim narrows to "learned order".

**Step 2: PPL and its ablations (primary).** Matched-compute design in §3.

## 3. Matched-compute design (primary)

| arm | components | seeds | status |
|---|---|---|---|
| G-HIER | coarse visual plan | 40, 41 | exists |
| G-LAT | flat learned plan | 40, 41 | exists |
| PPL | A + B (+ prior share 40%) | 40, 41 | new |
| PPL − A | B only (β = 0) | 40, 41 | new |
| PPL − B | A only (no nested dropout) | 40, 41 | new |

**Matching:**
- the same training videos (240k) and batch;
- compute is matched in forward-equivalents. A and B add < 3%: one cross-entropy over 20 tokens and a mask.

**Measures:**
- **Primary:** precision and COV / ceiling (margin 0.05). PPL must be ≥ G-LAT + 0.05 on precision at both seeds, and coverage must not fall by more than 0.05.
- **Coordination:** κ_T (dev3t), which must not fall below G-LAT − 0.05.
- **Mechanism:**
  - the ORACLE / PRIOR / SHUF latent swap;
  - the nearest-posterior Hamming gap;
  - posterior rate (nats per token);
  - the prefix curve (precision vs number of visible plan tokens).
- **Two-seed rule:** min over seeds, as in Study 3.

**Prespecified readings:**
- **PPL ≥ G-HIER − 0.05 on precision and coverage at both seeds:** a learned, self-ordered plan replaces hand-designed coarse scales. This is the architectural claim.
- **PPL > G-LAT but < G-HIER:** a partial fix; report which ablation carries it.
- **PPL ≈ G-LAT:** prior holes are not fixed by these components; the fallback (Step 1) result decides.

A protocol must be committed before outcomes, as for F1.

## 4. Implementation and compute estimate

**Implementation:**
- **Component A:** about 40 lines in `latent_gen.py`. Expose the VQ's soft assignment; add L_pred with β, λ_free and the stop-gradient prior.
- **Component B:** about 30 lines. Nested-dropout masking of the S input during posterior rows; an ordered S sampler in `s3sampler`.
- **Tests:** gradient reaches the posterior from L_pred; that every weight gets a gradient (the check G-NOISE lacked); that the prior's ordered sampler is batch-invariant.
- **Estimate:** about 1.5–2 days with tests.

**Compute (union GPU-h, from Study 3's measured wall-hours on the shared TITAN RTX):**

| item | estimate |
|---|---|
| Step 0 (sequential / temperature S sampling, 2 seeds) | 0.2 |
| Step 1 fallback prior (2 seeds, ≈ 0.4 h each + evaluation) | 1.5–2 |
| Step 2: 6 trainings (PPL, PPL − A, PPL − B × 2 seeds; ≈ 1.5 h each, G-LAT measured 1.46–1.48) | ≈ 9 (fewer if run 3-concurrently) |
| Step 2 evaluations (6 × std + dev3t + latent swap; 0.6 h each uncontended, up to 2× under contention) | 3.6–7 |
| **total** | **≈ 14–18** |

**Calendar:**
- implementation and tests: December 29–30;
- Steps 0–1: December 30;
- PPL trainings: December 31 – January 2;
- evaluations: January 2–4 (contention-dependent; tonight evaluations ran up to 20× slower than profiled);
- analysis: January 5–6.

That leaves margin before the January 12 abstract.

## 5. Contributions, kept apart

**Empirical-analysis contribution (in hand, two seeds):**
- In parallel discrete video generation, *coordinating* a future, *selecting* a lawful one and *realizing* it are separable, with separate instruments.
- A learned plan latent coordinates as much as coarse visual codes, yet loses about 0.35 precision.
- A causal latent-swap diagnostic attributes that loss to prior holes, not to realization order or the representation.
- Realization order and commitment schedule have no measurable effect.
- All working arms share a realization ceiling far below reconstruction.

This stands regardless of what PPL does.

**Architectural contribution (potential):**
- A plan latent whose hierarchy (order) and predictability are both learned, so that coarse-to-fine structure emerges instead of being assigned.
- It is a contribution only if PPL reaches G-HIER's quality without designed scales and both ablations matter.
- Novelty over LARP / CRT / FlexTok is in the combination and the target (coordination of stochastic futures, measured against simulator laws), not in either loss.

## 6. Longer-term objectives (not in this proposal)

**Cross-level revision:** revisit once a predictable plan exists. The revision would target the *plan* (resample a plan token given a realized draft), not visual codes. Study 1 found that coarse visual revision moved codes away from the oracle.

**Adaptive depth:** component B's ordered plan gives a natural knob, the number of committed plan tokens per context. A content-dependent stopping rule could be tested later.

**Shared ceiling:** the common realization ceiling (precision ≈ 0.53 vs 0.97 reconstructed) is the largest headroom for *every* arm. Before attributing it to architecture, test training length: Study 1's generators were still improving at 480k videos.

**Shared noise:** if trained shared noise is revisited, G-NOISE's one-line fix (candidate scoring outside the autocast region) comes first.

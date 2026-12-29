# Next architecture, revision 2: a context-predictable plan latent (PPL-2)

**Date:** 2026-12-27. **Status:** **run as PPL-2, 2026-12-28.** The results are in `ppl2/REPORT_PPL2.md` and the protocol in `ppl2/PROTOCOL_PPL2.md`. The text below is the proposal as approved; it is kept unchanged.

**Outcome in one line:** the categorical posterior (not the rate objective) makes the plan sampleable (precision 0.17 → 0.44–0.49). Nested dropout gives ~~a coarse-to-fine first slot~~ single slots carrying a large share of a smaller plan (first-slot advantage clear only under ORACLE; PPL-3 E2) and +0.04. PPL-2 does not reach G-FLAT or G-HIER in precision.

**History:** revision 1 is kept as `ARCHITECTURE_NEXT_r1.md`. This revision answers the user's review of 2026-12-27 (points A–E) and the training-free follow-up F2 (`f2/REPORT_F2.md`).

**Evidence:**
- `REPORT_S3.md` (with the §11 audit);
- `f2/REPORT_F2.md`;
- `results/s3/f2/f2_analysis.json`;
- `results/s3/followup/f1_analysis.json`.

## 0. What F2 changed

| revision 1 assumed | F2 found (both seeds) | consequence |
|---|---|---|
| the prior reproduces marginals but not joint structure | the prior **barely uses the context**: conditioning gap 1–3% of valid plans', per-position hit rate 5–8% of valid plans'. It has no joint structure either | the objective must make the plan predictable **from the observed frames**; plan ordering or a dependency-aware sampler cannot supply that |
| a sequential plan sampler might close the gap (Step 0) | 20 passes instead of 4: +0.002 / +0.009 precision at 3× the calls | dependency-aware plan *sampling* is not the fix (R1 rejected) |
| (untested) | valid posterior plans of other futures: precision 0.49 / 0.50, COV / ceiling 0.81 (G-HIER 0.76–0.78) | the plan space and its realization work; the gap is in the prior (R2, not R3) |
| (untested) | right per-context tokens without joint structure recover 74–85% of the precision gap, but lose a third of the coverage | conditional marginals first, dependencies second (coverage) |
| the 0.53 plateau is "the realization ceiling" | 16 realization passes: no gain; realization T 0.7: +0.03–0.04 precision, −0.09 to −0.12 identity failure | the plateau is mostly in the learned conditionals (capacity / duration / code prediction), not parallel sampling (§E) |
| CE H(q, sg p) as the predictability term | CE = KL + H(q); alone it collapses q onto the prior's top code (§B) | replaced by a KL-balanced rate on a categorical posterior, with free bits |

## 1. The claim to test, and what it is not

**Architectural claim** (falsifiable, both seeds). A learned plan latent trained with a context-predictability (rate) objective:
1. closes most of G-LAT's prior gap: ≥ 50% of the ORACLE − PRIOR precision gap, measured within each new model by its own latent swap;
2. reaches the **no-plan baseline G-FLAT** and the **designed-plan baseline G-HIER** within 0.05 on precision and COV / ceiling;
3. keeps its coordination: κ_T ≥ G-LAT's − 0.05.

The F2 instruments (conditioning gap, hit rate, dependency gain) must show the mechanism: the plan has become predictable from the frames.

**Not claimed:**
- exceeding the 0.53 plateau (§E: a perfect plan only ties G-HIER);
- novelty of the loss (§B: KL balancing with a learned prior is DreamerV2/V3's recipe).

**The contribution would be:**
- the *diagnosis chain*: coordination ≠ selection ≠ realization; the latent swap; the conditional plan diagnostic;
- the demonstration that a learned, never-decoded plan becomes usable once it is made context-predictable. A learned order inside it (component B) is a secondary, separately ablated question.

## 2. Components

### A. Context-predictability of the plan (rate objective)

**Change:**
- The posterior's 20 plan tokens become **categorical** (logits over 1,024 codes; straight-through one-hot sample in the forward pass, 1% uniform mix as in DreamerV3), replacing the hard cosine-VQ.
- Add a **KL-balanced rate**, with free bits per token averaged over the batch, λ ≈ 1 nat as in DreamerV3:

  L_rate = β · [α · KL(sg q ‖ p) + (1 − α) · max(λ, KL(q ‖ sg p))], α = 0.8.
- The prior p(· | context, plan tokens already committed) keeps its masked-CE role. α makes the prior move toward the posterior faster than the reverse.

The derivation and justification are in §B.

| element | content |
|---|---|
| motivating result | F2: r_ctx 0.01 / 0.03, hit-rate ratio 0.05 / 0.08, dependency gain 0; valid plans of other futures work (0.49 / 0.50) |
| failure addressed | the posterior encodes each future with a very high-rate code (valid plans of one context differ in 16 of 20 tokens; per-position entropy 6.8 of 6.93 nats) that the prior cannot predict from the frames |
| why the existing model cannot | `latent_gen.step_loss` gives the posterior no gradient toward predictability. Its only pressures are realization and commitment, so nothing limits the code's rate |
| precedent | VAE rate / free bits (Kingma 2016); KL balancing with categorical latents and a learned prior (DreamerV2 / V3); prior holes (Dai & Wipf 2019; Aneja 2021); LARP, CRT (tokenizers trained for prior predictability) |
| novelty | small as an objective. New is applying it to a *plan* latent that coordinates parallel video realization, judged by the latent swap and the conditional plan diagnostic |
| falsifying ablation | the 2 × 2 (§3). A is falsified if (A on) − (A off) gives < 0.05 precision at either seed, or if r_ctx does not rise. It counts as collapse if κ_T or the posterior gain falls (§B.7) |

### B. Learned slot order (nested dropout): a secondary factor

**Change:** during posterior rows, the realizer sees only the first m of the 20 plan slots, m ~ truncated geometric (mean ≈ 8); the rest are masked. Everything else is unchanged.

| element | content |
|---|---|
| motivating result | weaker after F2: plan *ordering* or dependency-aware *sampling* did not help a context-blind prior. Its remaining case: concentrating the context-predictable part of the plan in early slots could make those slots predictable, as G-HIER's 4 coarse codes are |
| failure addressed | exchangeable plan slots: nothing tells the prior which tokens to commit first |
| precedent | nested dropout (Rippel 2014); FlexTok, Semanticist, DetailFlow (ordered 1-D tokens) |
| novelty | a learned order inside a coordination plan; small |
| falsifying ablation | (B on) − (B off) on precision, with r_ctx restricted to the early slots, and the prefix curve (§C). B is falsified if the prefix curve is flat or B gives < 0.05 |

**Expectation stated before outcomes:** B's effect is likely small unless A is on. The A × B interaction is a named contrast.

### Unchanged from G-LAT

- tokenizer A_ovr (frozen);
- generator size;
- 20 plan tokens, 1,024 codes;
- realization masks and the C1 sampler (8 calls);
- 240k training videos, batch 32;
- evaluation: eval3 std + dev3t trajectories + latent swap + F2 Phase 3 conditional diagnostic.

## 3. Design (user point A): 2 × 2 at a fixed recipe, plus baselines

**Every new arm uses the same recipe:**
- prior row share **40%**, up from 25%;
- 240k videos;
- batch 32;
- the same mask mix for posterior rows;
- the same seeds (40, 41).

| arm | posterior | A (rate) | B (nested dropout) | seeds | status | purpose |
|---|---|---|---|---|---|---|
| **G-LAT-40** | VQ (unchanged G-LAT) | — | — | 40, 41 | new | recipe baseline (user A): isolates 25% → 40% |
| **C0** | categorical | β = 0 | off | 40, 41 | new | 2 × 2 cell "neither"; with G-LAT-40 it isolates the posterior type |
| **CA** | categorical | on | off | 40, 41 | new | A only |
| **CB** | categorical | β = 0 | on | 40, 41 | new | B only |
| **CAB (PPL-2)** | categorical | on | on | 40, 41 | new | both |
| **G-FLAT** | none (any-order, no plan) | — | — | 40 (exists), **41 new** | baseline | no-plan baseline (user D) |
| G-HIER | coarse visual codes | — | — | 40, 41 | exists | designed plan |
| G-LAT (25%) | VQ | — | — | 40, 41 | exists | Study 3 reference |

**Contrasts** (paired over contexts, per seed, margin 0.05, both seeds required):
- **main effects:** A = ½[(CA − C0) + (CAB − CB)]; B = ½[(CB − C0) + (CAB − CA)];
- **interaction:** (CAB − CB) − (CA − C0);
- **recipe:** G-LAT-40 − G-LAT;
- **posterior type:** C0 − G-LAT-40.

**Compute is matched across the 2 × 2:**
- the same videos, batch, mask mix and prior share;
- the rate term adds one KL over 20 tokens and nested dropout adds a mask, both under 1% of a step;
- forward-equivalents are logged.

**Measures:**
- **Primary:** precision and COV / ceiling (dev2), κ_T (dev3t).
- **Plan temperature:** T 1.0 is primary for every plan arm. T 0.7 is secondary and declared now (F2 showed +0.07–0.08 for G-LAT at T 0.7).
- **Mechanism:**
  - the latent swap (ORACLE / PRIOR / SHUF);
  - the conditional plan diagnostic (r_ctx, hit-rate ratio, D, VALID / RECOMB decoded quality);
  - per-token rate (nats);
  - aggregate perplexity and live codes;
  - posterior gain (G6).
- **For B:** the prefix curve (§C); slot-order vs random-order plan sampling (§C).

**Prespecified readings:**

| outcome | reading |
|---|---|
| CA or CAB ≥ G-FLAT − 0.05 and ≥ G-HIER − 0.05 on precision and COV, with A ≥ 0.05 and κ_T kept | **the architectural claim holds** |
| A ≥ 0.05 but below G-FLAT − 0.05 | partial; report how much of the gap the rate closes and at what rate (nats) |
| A < 0.05, and C0 or G-LAT-40 already closes the gap | the recipe or posterior type was the issue, not predictability (also cross-checked by the dedicated prior, §4) |
| A < 0.05 and nothing closes the gap | predictability through a rate is not sufficient; the dedicated-prior result decides between "prior too weak" and "plan too high-rate even when penalized" |

A protocol with these rules is committed before any outcome, as for F1 / F2.

## B. The predictability objective: cross-entropy vs KL, and what is justified

**Notation:**
- For plan token j of a training video x with context c, the posterior gives q_j(k | x, c) over the 1,024 codes. In G-LAT it is *hard*: VQ argmin, straight-through.
- Revision 1 proposed a soft surrogate: a softmax over the VQ's cosine similarities at some temperature τ.
- The prior gives p_j(k | c, S_<). sg[·] is stop-gradient.

**Revision 1 proposed** L_pred = β · max(λ, H(q_j, sg[p_j])).

1. **CE is KL plus posterior entropy:** H(q, p) = −Σ_k q(k) log p(k) = KL(q ‖ p) + H(q).

2. **Gradients,** with q = softmax(a) and ℓ_k = −log p_k:
   - ∂H(q, p)/∂a_k = q_k (ℓ_k − E_q[ℓ]);
   - ∂KL(q ‖ p)/∂a_k = q_k ((ℓ_k + log q_k) − E_q[ℓ + log q]).

   CE moves mass toward codes the prior already finds likely, and nothing opposes concentration. KL's extra log q_k term opposes it: it penalizes q for being sharper than p.

3. **Minimizers with the prior fixed** (verified numerically, 16 codes, gradient descent; the formula matches autograd to 6e-8):

   | objective | minimizer | consequence |
   |---|---|---|
   | CE H(q, p) | one-hot at argmax p (max q 1.000; H(q) 0.003 nats) | **mode collapse onto the prior's top code:** every video's token is pushed to one code; code utilization and information collapse |
   | KL(q ‖ p) | q = p (TV 0.000) | **posterior = prior:** uninformative, but code use stays as broad as the prior's |

   Neither is acceptable alone. Each is meaningful only as a *rate* term balanced against the realization loss.

4. **For hard posteriors the two coincide** (H(q) = 0): both equal −log p(k*), the code length under the prior. The difference exists only for the soft surrogate, and there it depends on the arbitrary τ. That makes revision 1's soft-CE term ill-posed, and it is withdrawn.

5. **What the rate penalizes** ("ELBO surgery", Hoffman & Johnson 2016, conditioned on c):

   E_{x|c} KL(q(z | x, c) ‖ p(z | c)) = I_q(X; Z | C) + KL(q̄(z | c) ‖ p(z | c)), where q̄(z | c) = E_{x|c} q(z | x, c).

   - **The second term is the prior hole:** F2 measures it as the conditioning, hit-rate and dependency gaps.
   - **The first is the information the plan carries about the future,** which must be kept: it is why ORACLE and VALID work.

   An encoder-side rate lowers both. That is the predictability–information tradeoff, and β sets the operating point. For a hard encoder, the expected code length is H(q̄ | c) + KL(q̄ ‖ p), with H(q̄ | c) = I(X; Z | C). F2 shows G-LAT sitting at an extreme: valid plans of one context differ in 16 of 20 tokens, so H(q̄ | c) is close to its maximum.

6. **Which objective is justified:**
   - **Prior side:** fitting p to q̄ (the existing masked CE) shrinks only the hole and costs no information. It is improved by the 40% recipe and tested on its own by the dedicated prior (§4).
   - **Encoder side:** an explicit, well-defined rate on a **categorical** posterior, so that KL(q ‖ p) is the real rate, not a τ-dependent surrogate.
     - **KL balancing** (α = 0.8) lets the prior chase the posterior faster than the posterior is pulled toward the prior.
     - **Free bits** per token (batch average) stop any token from being driven to zero information.
   - **Not CE on a soft surrogate:** it adds a −H(q) sharpening pressure toward the prior's mode, and its value depends on τ.

7. **Collapse, utilization and information retention.** These are measured, not assumed. Logged in training and at evaluation:
   - per-token rate (nats) and the share of tokens at the free-bits floor;
   - aggregate-posterior perplexity and live codes per slot;
   - the posterior gain (G6);
   - realization CE with posterior vs prior plans;
   - κ_T;
   - the F2 conditional diagnostic.

   **Collapse rule (prespecified):** G6 posterior gain < 0.05 nats per token, or κ_T < G-LAT − 0.05, at either seed.

   **β:** one value for the 2 × 2, chosen *before* the main runs by a short pilot (3 values, 60k videos, dev2 *validation* plan statistics only: largest r_ctx subject to rate ≥ 2 nats per token). The pilot is reported.

## C. Nested dropout: what is learned, what is predetermined, and inference order

**Predetermined:**
- the number of slots (20);
- the **slot order** (slot i is never dropped before slot i + 1);
- the truncation distribution, which sets how much training pressure each prefix gets;
- the codebook size.

The ordering is **positional and the same for every video.**

**Learned:**
- *what* each slot encodes, i.e. which aspects of the future go first;
- how much each slot carries.

In the linear case nested dropout recovers ordered principal components (Rippel 2014). Here it ranks information by its average usefulness to the realization loss over truncations. The hierarchy's **content** is learned; its **shape** (a prefix order over fixed slots) is imposed.

**Content-dependent ordering** (per-video permutation or adaptive length) is **not warranted by the evidence:**
- realization order and schedule had no effect (F1, ≤ 0.026);
- coarse-first generation over a multiscale representation was no better than any order (G-FLAT, one seed);
- plan-token order and dependency-aware plan sampling gave nothing (F2, ≤ +0.009).

It is deferred until a fixed learned order shows an effect.

**Separating nested-dropout training from ordered inference** (revision 1 conflated them):
1. **Training factor:** B on or off (the 2 × 2).
2. **Inference factor, crossed at evaluation** (no training):
   - plan sampled in **slot order** (slot 1 committed first; the four-pass counts 1 / 3 / 5 / 11);
   - plan sampled in the existing **random S-keyed order**;
   - the same calls.

   For arms trained without B, slot order is arbitrary, and slot ≈ random is the expected control.

**Readings:**
- effect of ordered inference = (B, slot) − (B, random);
- effect of B training = (B, random) − (no B, random);
- **prefix curve:** precision, κ_T and r_ctx with only the first m slots visible (m = 1, 2, 4, 8, 20). A steep early rise means an order was learned; a flat or linear curve means it was not.

## D. Baselines

- **G-FLAT** (no plan, no coarse-first generation order, the same hierarchical tokenizer) is the **main no-plan baseline.** G-HIER alone is not enough: G-FLAT ≈ G-HIER on precision and COV (s40, exploratory).
  - At this plateau a learned plan cannot be justified by precision alone; ORACLE only ties.
  - Its case rests on matching G-FLAT's quality **while** coordinating (κ_T) through a predictable, inspectable plan.
- G-FLAT needs **seed 41** (one new 240k training) and **complete evaluations** for both seeds (std + dev3t trajectories + G6). Its s40 trajectory evaluation was wall-limited.
- G-NAIVE (s40) is reported as a secondary "slots without information" control.

## E. The 0.53 plateau: what could exceed it

**Evidence so far** (both seeds unless noted):

| candidate cause | test | result |
|---|---|---|
| plan / prior | ORACLE and VALID plans | a perfect or valid plan reaches **0.49–0.53**, the same as G-HIER. **A better plan does not lift the plateau**; it lets G-LAT reach it |
| parallel realization | 16 vs 4 realization passes (F2 §4); Study 1: 1 / 2 / 4 passes equal | no effect |
| per-token sampling of low-probability codes | realization T 0.7 (F2 §4) | +0.03 to +0.04 precision (below the margin); identity failure −0.09 to −0.12; coverage unchanged. A real but **small** part |
| training duration | Study 1: ILL 0.83 → 0.66 and 0.48 → 0.36 from 240k to 480k videos, no flattening; Study 2 A_ovr at 240k: precision 0.56 | **likely a large part:** every Study 3 arm stopped at 240k |
| capacity / code-prediction error | no Study 3 test; Study 2's capacity controls concerned the tokenizer | untested |
| tokenizer | reconstruction precision 0.97 | not the limit |

**Mechanisms that could exceed the plateau,** in order of evidence:
1. **Training length.** Unglamorous, and it lifts every arm. A matched-schedule check is a single 480k-video G-FLAT run (one seed, ≈ 3 GPU-h; a schedule that *ends* at 480k). It is optional in this tier, but it is the first thing a reviewer will ask. A mid-schedule G-LAT checkpoint at 120k exists (`gen_GLAT_s4x/gen_120k.pt`); it is not a clean duration test, because its learning rate has not annealed.
2. **Realization that reconsiders its own low-confidence tokens** (a learned token critic or confidence-based remasking; Lezama et al. 2022 Token-Critic; discrete predictor–corrector). The T 0.7 probe shows tail-token errors cost identity most. A critic targets them directly, instead of sharpening every token. It is also the first concrete step toward the user's long-term goal of representations that **revise one another**: the plan fixes *which* future, and realization revision fixes *how well* it is rendered.
3. **Capacity:** only if (1) flattens below the reconstruction ceiling.

PPL-2 itself is not expected to exceed 0.53, because the oracle bound is the plateau. It is the prerequisite: a plan that *can* be sampled is needed before revision across plan and realization makes sense.

## 4. Order of work, compute, calendar

**Stage I (decision support; runs alongside wave 1):**
- **dedicated prior on the frozen G-LAT posterior** (two-stage, VQ-VAE-2 style; a small transformer over context + 20 plan tokens), both seeds. ≈ 1.5 GPU-h including the latent swap and the conditional diagnostic.
- It distinguishes "the prior was under-trained" from "the plan is too high-rate to predict" (`f2/REPORT_F2.md` §6).

**Stage II:**
- the 2 × 2 + G-LAT-40 (10 trainings);
- G-FLAT s41 (1 training);
- the β pilot (3 short runs).

**Estimate** (union GPU-h, from measured Study 3 / F2 behaviour on the shared TITAN RTX):

| item | estimate |
|---|---|
| β pilot (3 × 60k videos, concurrent) | 0.4 |
| 11 generator trainings at 240k (three concurrent ≈ 1.4–1.5 h union per wave, measured for G-NAIVE / G-MASK / G-FLAT; 4 waves) | 5.5–6 |
| Stage I dedicated prior × 2 + its evaluation | 1.5 |
| evaluations: 11 arms + G-FLAT s40 re-run (std + dev3t + G6), latent swap, conditional diagnostic, ordered-inference factor and prefix curve for the B arms (≈ 0.5 h each uncontended, 2–3 concurrent) | 3.5–5 |
| contingency for GPU contention (F1 evaluations ran up to 20× slower) | +2 |
| **total** | **≈ 13–15** (optional 480k G-FLAT check: +3) |

**Calendar** (from approval):

| dates | work |
|---|---|
| Dec 28–29 | implementation + tests (below); protocol committed before any run |
| Dec 29 | β pilot; Stage I starts |
| Dec 30 – Jan 1 | trainings (4 waves) |
| Jan 1–4 | evaluations |
| Jan 5–6 | analysis |
| Jan 7–10 | abstract draft |
| Jan 12 | **abstract** (2 days of margin) |

**Implementation and tests before any training:**
- categorical posterior with straight-through and unimix (≈ 40 lines in `latent_gen.py`, a new kind; the existing kinds unchanged);
- KL-balanced rate with free bits (≈ 25 lines);
- nested-dropout slot masking (≈ 20 lines);
- slot-order plan sampler in `s3sampler` (≈ 20 lines);
- dedicated-prior model (≈ 120 lines);
- **gradient-flow cases in `tests/test_grad_flow.py` for every new arm**, which must pass: the rate reaches the posterior; the prior receives no encoder-side gradient through sg; every weight trains;
- a toy two-mode test (posterior gain ≥ 0.05 at the chosen β; no collapse);
- sampler reproduction and batch invariance.

## 5. Contributions, kept apart

**Empirical-analysis contribution (in hand; two seeds):**
- In parallel discrete video generation, coordinating a future, selecting a lawful one and realizing it are separable, with separate instruments.
- A learned plan coordinates as much as coarse visual codes, yet loses 0.34–0.36 precision.
- A latent swap plus a conditional plan diagnostic attribute the loss to a prior that barely conditions on the observed frames: not to the plan space (valid plans work), not to realization order, and not to dependency-aware sampling (no gain).
- All working arms plateau at ≈ 0.53 at 240k videos. The plateau is not parallel realization, and is only slightly per-token sampling.

**Architectural contribution (potential; needs Stage II):**
- A never-decoded plan, made context-predictable by a rate objective, that matches no-plan and designed-plan quality while coordinating.
- A learned slot order as a secondary, separately ablated factor.
- Novelty: modest in the loss (DreamerV3, LARP, CRT). It lies in the target (a coordination plan for parallel video realization) and in the evidence chain.

**Longer-term (not in this proposal):**
- realization that reconsiders its low-confidence tokens (§E.2);
- then revision across plan and realization;
- adaptive plan depth (from B's prefix curve, if it shows a learned order).

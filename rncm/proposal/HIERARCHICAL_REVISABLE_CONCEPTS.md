# Proposal: Hierarchical Revisable Concepts (HRC), a rate-canonicalized concept hierarchy with any-level revision

**Status:** proposal for review. Nothing in it has been trained or run on a GPU. Every stage in §6 needs your approval.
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

### 2.3 Training step (one observed future per context)
Each batch element has one context c and its one observed future v. Draw z ~ q(· | c, v) by categorical sampling with a
straight-through gradient (the PPL-4 SS selection). Then compute:

| term | M's input visibility | target | gradient into E? |
|---|---|---|---|
| L_real: realizer | c; z¹ visible (dropped w.p. 0.1); z² visible (dropped w.p. 0.5); v masked at rate t_v ~ cosine | v tokens | yes, straight-through |
| L_rate¹: rate, coarse | c only; all of z¹ masked | analytic Σᵢ KL(q(z¹ᵢ \| c, v) ‖ M(z¹ᵢ \| c)) | **yes, exact (no straight-through)** |
| L_rate²: rate, fine | c, sampled z¹; all of z² masked | analytic Σⱼ KL(q(z²ⱼ \| c, v, z¹) ‖ M(z²ⱼ \| c, z¹)) | **yes, exact** |
| L_prior: within-level sampling prior | c; z¹ masked at rate t₁; z² masked at rate t₂ (independent cosine draws); coarser levels visible | soft sg(q) at masked slots | **no** (stop-gradient: F2) |
| L_rev: coarse-given-fine | c, z², and v visible at rate 1 − t_v; z¹ masked at rate t₁ | soft sg(q(z¹)) | **no** |

- Loss: L_real + β · (L_rate¹ + L_rate²) + L_prior + L_rev.
- **β and free bits are fixed before training, with no search.** β = 1, so the realizer and rate terms together form the
  variational bound for this factorization. Free bits are 0.5 nats per slot, a standard value fixed now.
- **Why the rate uses a factorized, context-only prior.**
  - With every same-level slot hidden, the prior cannot use other slots of its level. The encoder therefore cannot lower its rate
    by making slots mutually predictable, which was the PPL-3 shortcut (F2).
  - Because Πᵢ M(z¹ᵢ | c) upper-bounds the cost of the joint, redundancy between slots is paid for twice. This drives slots toward
    **conditional independence given (c, coarser levels)**, the condition under which sampling slots in parallel produces
    combinations the posterior actually uses (the prior hole, F1).
  - The masked within-level prior (L_prior) still models whatever dependence remains, but it never shapes the encoder.
- **Effect-equivalent codes.** If codes a and b have the same effect on v, L_real is indifferent between them. The rate then
  moves q's mass toward whichever of them the prior already predicts, or spreads it in line with the prior. The prior's soft target
  sg(q) covers both, so predicting either is not penalized.
  - This is canonicalization by rate instead of by an explicit equivalence model. The review's item 3 says the code equivalence that
    actually occurs is metric-local (F5), and this handles that case.
- **One future per context.**
  - The objective is an ordinary variational bound. Its expectation over the data distribution is the expectation over valid
    futures, so no multi-future data are needed.
  - What one future cannot provide is the *expected gradient for that context*: a single sample has noise. Review item 1
    measured this for the existing losses.
    - Single-reference and expected gradients have cosine 0.25–0.55.
    - Yet even the expected gradient is only weakly aligned with usefulness (ρ ≤ 0.29) and lowers 39–50% of useful plans.
    - So one future per context is not the binding limitation; the objective's target is.
  - HRC therefore does not try to recover a better per-plan credit from more futures. It changes what the prior must predict:
    a rate-canonicalized, conditionally independent plan.
  - Whether that works is exactly H-rate, and it is not assumed. Stage 2 measures it, and Stage 2 includes the same
    finite-difference check as review item 1, applied to HRC's own losses (CPU, no extra GPU).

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

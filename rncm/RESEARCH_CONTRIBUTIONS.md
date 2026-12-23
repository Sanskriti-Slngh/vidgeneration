# R-NCM v2: possible research contributions, and what each needs

None of these is established. Each line says what evidence would justify the claim and which prior work it must be set against (LITERATURE.md).

## Candidate contributions, from most to least novel

### C1. Interventional factorization for parallel discrete video generation (H1)

**Claim.** Tokens trained for single-intervention swap consistency have lower within-level conditional dependence (D_g). Parallel next-concept decoding over them is therefore closer to exact, and generation validity improves. The gain is largest when decoding is most parallel.

**Evidence needed.**
- E2 shows a gap (H_big or H_small).
- E3 lowers D_g against Q-unpaired.
- E4 shows a gain *with the step-curve signature*.
- E7 replicates it with interactions.

**Prior work to beat or distinguish.**
- Locatello 2020 and IIT: these give identifiability and abstraction, not generation.
- C-JEPA: latents only, no generation.
- MaskGIT and MaskViT: they fix the parallel gap with more steps, not with better tokens.

**Novelty risk:** medium. I found no paper that links interventional token training to the factorization error of parallel decoding.

### C2. Distribution-preserving fine-to-coarse revision in multiscale video generation (H2)

**Claim.** Gibbs re-sampling of coarse concepts, conditioned on finer ones, beats both more forward steps and blind regeneration at matched compute, without loss of coverage.

**Evidence needed.** E5 with H2a and H2b, then E7, then E8a.

**Prior work.**
- ReMDM, Token-Critic and MaskGIT (remasking);
- Infinity BSC and SAR (training-time robustness);
- TensorAR (local, single-resolution);
- HDLM (coarse noise).

**Novelty risk.**
- If H2b fails, there is nothing new left: it is re-masking.
- Our own earlier G4 (full ≈ blind) makes failure likely.

### C3. Validity-aware, noise-coupled evaluation of stochastic and counterfactual video generation

**Claim.** Coverage and precision over *sets* of valid futures, together with exact noise-coupled locality metrics, measure generation and edits without counting valid alternatives as errors.
- This fixes a known weakness of single-reference protocols (CausalCascade's one rollout per variant).
- It is also the empirical version of what Twin Rollouts only formalizes.

**Evidence needed.**
- The E0 metric validation;
- a demonstration that single-reference scores rank models differently from validity-aware scores, using the E2 and E4 arms.

**Prior work.** Twin Rollouts (formal, no experiments), CausalCascade, FORCE's D_fixed, SVG's best-of-N.

**Novelty risk:** low–medium, but the claim is narrow. It is the most likely contribution to survive.

### C4. A fair comparison of residual and learned-query discrete tokens for next-concept video generation

**Claim.** At equal bits and FLOPs, with stochastic depth and nested dropout on the two sides, one structure gives more localized and more generatable concepts.

**Evidence needed.** E1 and E4 (Q vs A*), then E8a.

**Prior work.** FlexTok, VideoFlexTok, InfinityStar and LARP. **Novelty risk:** high. It is a useful measurement, not a headline.

## Paper options by outcome

| outcome | paper | venue type |
|---|---|---|
| C1 and C2 supported through E8a | "Factorized concepts and distribution-preserving revision for discrete video generation", with stages S, I and R | main conference, if BAIR is at least non-inferior and the mechanism signatures are clean |
| C1 only | the tokenizer-side mechanism paper. Revision is reported as a negative result | main conference or strong workshop |
| Controllability only (E4 D4c) | "Interventionally trained concept tokens for counterfactual video editing" plus C3 | workshop, or main conference with a strong evaluation |
| Only C3 | evaluation paper. Our NCM and MaskGIT results plus negative results as case studies | datasets and benchmarks track, or a workshop |

## What a strong conference submission would still need, even in the best case

1. **A real-video result with matched baselines and seeds** (E8a, ideally E8c too).
   - Our models (10–20M parameters) will not reach MAGVIT's BAIR FVD (62 at 464M).
   - Reviewers will accept matched-compute claims only if the baselines are clearly well-tuned. We would use their published recipes at our scale, with no extra tuning for our own arm.
2. **The mechanism shown, not only the outcome:** the step-curve signature, D_g, upward-feedback ablations.
3. **Counterfactual evaluation beyond our own simulators.** CausalCascade's metric family applied to stage I, and possibly to CLEVRER-style rendered pairs.
4. **A scaling point.** At least one larger model (about 50M) on BAIR, to show the effect does not vanish with size. That is outside the current budget.

## Limitations that would remain

- Intervention training needs simulator pairs. On real video only weak substitutes exist (E8b, exploratory).
- Small resolution (64×64), short clips, small models.
- No text conditioning, no long-horizon generation.
- Validity metrics exist only where a state oracle or a reliable tracker exists (stages S and I, CLEVRER). BAIR relies on FVD.

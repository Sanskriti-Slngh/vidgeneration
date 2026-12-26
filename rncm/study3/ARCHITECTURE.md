# Study 3, Phase 4: candidate architecture, the Decision–Realization Pyramid (DRP)

**Status: a proposal, not assumed correct.** It is built on the strongest Study 2 mechanism, full-latent multiscale codes
with learned fusion (A_ovr). It is explicitly conditional on Phases 2 and 3 (ROADMAP.md decision tree). If Phase 3 finds
that trained shared noise coordinates as well as coarse codes, or that a learned latent does better, the proposal changes
as specified in §7. Lineage of every part is stated, per LITERATURE.md.

---------------------------------------------------------------------------------------------------------------------
## 1. Idea in one paragraph
- A parallel token sampler pays, at every step, the conditional total correlation (TC) of the tokens it draws together.
- DRP splits the code into a small **decision** set D (G0 ∪ G1, 20 tokens), sampled almost exactly (sequentially), and a
  large **realization** set R (G2 ∪ G3, 320 tokens), sampled in very few parallel passes.
- It trains the *tokenizer* so that R is nearly conditionally independent and low-entropy given (context, D). The future's
  stochastic choice is thereby pushed into D, where sampling is exact, and out of R, where sampling is factorized.
- Each level independently describes the full latent (no residual), and a learned gated fusion lets finer levels correct
  coarser ones in the decoder. An imperfect decision therefore does not leave the finer codes inconsistent.
- The generator is trained to realize details faithfully under imperfect but decision-consistent coarse codes. It must
  not learn to ignore them.

## 2. Tokenizer (DRP-Tok)
Notation:
- z = E(x_{5:14}) ∈ R^{64×10×8×8}; c = E_ctx(x_{0:4}), the context latent (as Study 1 / 2).
- Levels g = 0..3 on A's grids.

**Quantization (full latent, independent per level; as A_ovr):**
- u_g = Down_g(z), with gradient;
- q_g = argmin_v ‖u_g − C_g[v]‖² (EMA codebook);
- ũ_g = u_g + sg(C_g[q_g] − u_g) (straight-through per level);
- e_g = Φ_g(Up(ũ_g)).

**Decoder input (gated override fusion; new relative to A_ovr's fixed 1×1×1 conv):**
- a = softmax_g(ψ([e_0; e_1; e_2; e_3])) ∈ Δ⁴ per voxel and per channel group (8 groups), with ψ a 1×1×1 conv
  initialized to 0, so a = 1/4 and the decoder input starts as A_ovr's mean.
- h = Σ_g a_g ⊙ e_g.
- Nested dropout as A_ovr (levels > k → learned [DROP]_g, per sample, p = 0.5). The gate then learns to rely on
  whatever is present.
- x̂ = D(h).

**Objective:**

  L_tok = λ_r · BCE(x, x̂) + (1/4) Σ_g [ β‖u_g − sg C_g[q_g]‖² + ‖e_g − sg z‖² ] + λ_F · L_fact

**Factorization regularizer (an adaptation of CRT, Ramanujan et al. 2025):**
- A realization predictor π_φ (2-layer non-causal transformer, width 192, about 0.6M parameters, used in tokenizer
  training only) sees the context latent sg(c) and the decision codes' straight-through embeddings ũ_D (as 20 tokens).
- In **one parallel pass**, it predicts every realization latent u_i, i ∈ R (320 positions):

  L_fact = (1/|R|) Σ_{i∈R} ‖π_φ(sg c, ũ_D)_i − u_i‖² / Var_batch(u_R)

**Why this targets the sampler's error.**
1. For the factorized realization sampler q(R | c, D) = Π_i q(R_i | c, D):
   KL(p(R | c, D) ‖ q) = TC(R | c, D) + Σ_i KL(p(R_i | c, D) ‖ q(R_i | c, D)),
   and TC(R | c, D) ≤ Σ_i H(R_i | c, D).
2. With R_i = Q(u_i), H(R_i | c, D) is bounded by the residual uncertainty of u_i given (c, D) relative to the code
   spacing. The Gaussian bound is h(u_i | c, D) ≤ ½ log(2πe · E‖u_i − E[u_i | c, D]‖²).
3. L_fact is that residual for the best one-pass predictor. Minimizing it lowers an **upper bound** on the TC the
   realization sampler can incur, and the per-position conditional entropy the generator must model.
4. The information the future needs is pushed into D, whose capacity is fixed: 20 tokens × 10 bits.

**Limits of the bound:**
- It is an upper bound through a Gaussian surrogate. Phase 4 therefore *measures* TC directly (M6 sampler gap, and the
  realization pass curve, §5) rather than inferring it.
- The same pressure also lowers R's information content, which trades reconstruction against predictability. This is
  CRT's "worse is better" trade-off. It is a named alternative explanation, controlled in §6.

**Gradient flow:**
- φ ← L_fact.
- Encoder E ← BCE (through every ũ_g and the gate); ← commitment; ← L_fact through u_R (realization latents made
  predictable) **and** through ũ_D (decision codes made informative about the realization).
- The context encoder is **detached** in L_fact (sg c) in the primary version, so the regularizer cannot be satisfied by
  moving future information into the context latent. An ablation lets the gradient through.
- Codebooks ← EMA only.
- λ_F is warmed up linearly from 0 over steps 2k–5k (after codebook initialization). Two pre-specified values,
  λ_F ∈ {0.03, 0.1}, are trained. The value is selected on dev2 by the primary generation metric, and the selection is
  frozen before confirm3.

## 3. Generator (DRP-Gen)
AOGen (12.63M), Study 2's recipe, with two additions.

1. **Upward pattern (H/H/v/v: D given R and context)** is added to the training masks at 5%. It is needed for (2) and for
   Phase 3's consistent-prefix control.
2. **Decision-consistent conditioning augmentation (cascaded-diffusion lineage).**
   - With probability p_aug = 0.25 per training example, the true decision codes are replaced by a resample
     c̃_D ~ p_θ(D | c, R_true), drawn in one no-grad pass of the same generator with D hidden and R visible.
   - The realization loss is then computed with R's usual mask, given c̃_D:

     L_gen = CE_trainmasks(θ) + λ_aug · E_{c̃_D ~ p_θ(D | c, R)} [ CE(R_masked | c, c̃_D, R_visible; θ) ]

   - **Rationale.**
     - At inference, D is the model's own draw: plausible but not the ground truth of any particular video.
     - Training on c̃_D from the posterior given the *true* realization exposes the realization model to imperfect
       decisions that are still **consistent with the target future**. It learns to realize details faithfully under
       them (compensation), because the target remains valid.
     - It does not learn to ignore D. Conditioning augmentation with *arbitrary* corruption would make the target
       inconsistent with the decision and reward ignoring it, which is Study 2's IGNORE label.
   - **Cost:** +1 forward pass on 25% of examples, about +8% training FLOPs. This is matched in the controls by extra
     steps (§6).

## 4. Sampling algorithm (DRP-Sample)

```
input: context c; S_D decision rounds (default 20, i.e. one token per pass), S_R realization rounds (1, 2 or 4);
       temperatures tau_D, tau_R; keyed Gumbel noise (csampler) so decision and realization noise are separable
D <- all hidden; R <- all hidden
for r in 1..S_D:  draw the next ceil(20 / S_D) decision tokens (keyed order) from p_theta(. | c, D_visible), R hidden
for r in 1..S_R:  draw a cosine share of R (G2 before G3 within each round) from p_theta(. | c, D, R_visible)
x_hat = Decoder(gated fusion of e_0..e_3)
```

- Generator passes: S_D + S_R. At S_D = 20 and S_R = 2 that is 22 passes. The Study 2 fwd2 sampler used 8.
- Efficiency is evaluated as quality against **total passes and wall-clock**, against A_ovr + fwd-s at the same
  pass count.
- τ_D is chosen on dev2 by excess TV (calibration) from {0.8, 0.9, 1.0}, then frozen.

## 5. Claims kept apart (each with its own measurement)

| kind | measurement | what would count as an improvement |
|---|---|---|
| compression | PSNR / LPIPS-free pixel metrics at the fixed rate (340 × 10 bits) | none claimed; a loss up to 1.5 dB is accepted by design (G2) and reported |
| representation | probe information about bounce outcomes per level (MECHANISM.md §3.4.2); between-D share of event entropy on real codes | more of the event in D, less in R |
| generation | COV / ceiling, precision (1 − ILL), excess TV (calibration), DET, IDN, FVD, each separately | ≥ MES on a primary metric vs A_ovr with no primary metric worse beyond MES |
| robustness | M2 / M3 cross-level propagation; teacher-forcing gap = quality(own D) − quality(oracle D); D1's crand / cnat slopes | smaller propagation and gap |
| inference efficiency | quality vs S_R ∈ {1, 2, 4} and vs total passes; TC proxy = quality(S_R = 1) − quality(S_R = 4) | flatter curve: R needs fewer passes |

## 6. Strongest alternative explanations and their controls

| alternative | control |
|---|---|
| L_fact only lowers code entropy (compression–generation trade-off), not conditional factorization | **CRT-like control:** π without D (predicts u_R from sg c only, same λ_F) gives the same entropy pressure without "given the decision". Plus a report of code entropy per level |
| gated fusion alone gives the gain | ablation: DRP without L_fact (= A_ovr + gated fusion) |
| augmentation alone, or more generator compute | ablation: no augmentation, with +8% steps to match FLOPs |
| sequential decision sampling alone (more passes) | A_ovr + DRP-Sample (S_D = 20) without any DRP training; and DRP with S_D = 4 |
| reconstruction differences | PSNR covariate as Phase 2; recon reported |
| temperature tuning | τ_D also tuned for A_ovr on the same grid |
| simulator specificity | harder interacting-object simulator stage; real-video stage (approval required) |
| seed luck | 3 seeds for DRP, 2 for each ablation; confirm3 for the final claim |

## 7. If the evidence points elsewhere
- **Phase 3 says B (trained noise ≈ coarse codes):** D becomes a *noise-first* latent trained with min-of-K. The
  decoded-hierarchy claim is dropped, and L_fact conditions on the noise latent instead.
- **Phase 3 says a learned latent beats coarse codes:** D becomes G-LAT's learned latent (not decoded). The tokenizer
  keeps full-latent levels for realization only.
- **Phase 2 says composition does not matter (F1 null):** DRP-Tok keeps the factors Phase 2 found important. The
  "independent levels prevent accumulation" rationale is withdrawn.

## 8. Novelty statement (honest)
- Prior art for every component:
  - full-latent pyramid: FlexVAR, Jukebox;
  - per-level loss: FlexVAR;
  - nested dropout: FlexTok;
  - fusion: VQ-VAE-2;
  - predictability regularizer: CRT;
  - conditioning augmentation: cascaded diffusion;
  - latent-first parallel decoding: NAT, Kaiser et al.;
  - posterior-resampled decisions: closest are SAR's student forcing and xAR's noisy context.
- Not found as such in the review:
  1. a tokenizer regularizer conditioned on the decision levels and targeting the realization sampler's TC bound;
  2. decision-consistent (posterior-resampled) conditioning augmentation.
- Even these are modest adaptations. A contribution would rest on demonstrating, with seeds and controls, that they
  produce the claimed mechanism: lower measured TC, decisions carried in D, and better calibration at fewer passes. It
  would not rest on the components.

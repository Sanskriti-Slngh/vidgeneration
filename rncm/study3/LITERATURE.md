# Study 3, Phase 1: adversarial literature and novelty review

Date: 2026-12-26. Thirty web searches, 2026-12-26, covering every topic the reviewer listed. Two papers were read
section by section: FlexVAR §3–4 and Tables 1–7, and XQ-GAN §1–6 and Tables 1–3. Every other entry rests on its abstract
and search snippets and is marked **(abstract)**. A claim marked (abstract) must be checked against the full text before
it is cited in a paper. Absence of a match in a search is **not** evidence of absence; the novelty verdicts below are
therefore stated as "not found", never as "new".

**Bottom line**
- **A_ovr's architecture is not novel.** Each component exists, and the closest single method, FlexVAR (2025), shares
  the defining choice: every scale quantizes a downsampled copy of the *full* latent rather than a residual. The exact
  combination (independent per-level codebooks + standalone per-level loss + learned fusion into one decoder + nested
  level dropout) was not found. Per the reviewer's rule, a new combination of existing parts is not claimed as novelty.
- **The uncertainty-coordination idea is established in general.** Theory: parallel factorized sampling costs the
  conditional total correlation of the tokens drawn together. Practice: latent variables sampled first remove the
  "multimodality problem" in non-autoregressive translation. Images: early scales carry the diversity in VAR-type
  models. Study 2's masked-prefix result is an instance of this, not a discovery.
- **Robustness to imperfect earlier predictions is established.** Examples: cascaded-diffusion conditioning augmentation,
  noisy-context training, scale-wise student forcing, tokenizer post-training on generated tokens.
- **What was not found, and is therefore a candidate contribution if established rigorously:**
  1. A **controlled** attribution of residual vs full-latent multiscale quantization **for generation**, separating
     the bundled factors, with seeds. FlexVAR's ablation is confounded by a tokenizer change. XQ-GAN reports no
     non-residual multiscale generation result. Reyhanian & Wiskott (2026) compare hierarchy vs no hierarchy for
     reconstruction only.
  2. A test of whether **reconstruction-trained coarse visual codes** coordinate stochastic futures **better than** a
     matched learned non-hierarchical latent and than trained shared randomness, scored against **simulator event
     variables** (between- vs within-prefix decomposition, calibration to the known outcome law).
  3. Whether residual vs full-latent composition changes **cross-level error propagation**: how a wrong coarse code
     damages the decoded future. This is the "accumulation across representational levels" in the Study 3 question.

These are claims about *what can be learned*, not about a new architecture. Phase 4's architecture is proposed with that
caveat attached.

---------------------------------------------------------------------------------------------------------------------
## 1. Non-residual and independently quantized multiscale representations

| method | what each level quantizes | codebooks | decoder input | tokenizer objective | generator / inference | relation to A_ovr |
|---|---|---|---|---|---|---|
| **A** (Study 1; ≈ VAR's tokenizer) | residual: r_0 = sg z; q_k = Q_k(Down_k(r_{k−1})); r_k = r_{k−1} − Φ_k(Up(e_k)) | one per level (EMA) | ẑ = Σ_k Φ_k(Up(e_k)); STE z + sg(ẑ − z) | BCE + (1/K) Σ_k [β‖sg ẑ_≤k − z‖² + ‖ẑ_≤k − sg z‖²] (cumulative); prefix truncation p = 0.5 once per batch | AOGen, coarse-to-fine masked | parent |
| **A_ovr** (Study 2) | full latent: q_g = Q_g(AreaPool_g(z)) | one per level (EMA) | h = W·[ẽ_0; …; ẽ_3], ẽ_g = Φ_g(Up(e_g)) or learned [DROP]_g; W 1×1×1, initialized to the mean | BCE + (1/4) Σ_g [β‖u_g − sg q_g‖² + ‖ẽ_g − sg z‖²], u_g with gradient (STE per level); per-sample nested dropout | AOGen, coarse-to-fine masked | — |
| **VAR** (Tian et al., NeurIPS 2024) | residual on the detached latent, as A | **one shared** across scales | Σ of upsampled, Φ-blended levels (γ = 0.5 conv blend) | as A, plus VQGAN losses | next-scale AR predicts residual token maps | A ≈ VAR with per-level EMA codebooks |
| **FlexVAR** (Jiao et al., 2025; read) | **downsampled full latent** f_k = Down_k(f) at K random scales (Eq. 3–4) | one shared | **one scale at a time**: each scale decoded to its own image; no fusion | L = Σ_k L_vae((I_k, Î_k), (f_k, q_k)) (Eq. 5): per-scale standalone reconstruction | AR predicts the **ground-truth** token map of each scale (not the residual); 5% scale dropping in training | **closest match**: same full-latent choice and per-level standalone objective. Differs: shared codebook, no fusion, no nested dropout of a single fused decoder, AR rather than masked |
| FlowAR (Ren et al., ICML 2025) | downsampled continuous VAE latent per scale (no quantization) | — | the finest scale | off-the-shelf VAE | AR transformer conditions a per-scale flow-matching head | continuous analogue of the full-latent pyramid |
| Pyramidal Flow Matching (Jin et al., ICLR 2025) (abstract) | downsampled latents as pyramid stages of one flow | — | final stage | flow matching across stages | one DiT, stage-wise; temporal pyramid for history | continuous, video; same non-residual pyramid idea |
| Jukebox (Dhariwal et al., 2020) | **independent** VQ-VAEs at 3 hop lengths on the raw audio | one per level | **separate decoder per level** | each level reconstructs the input on its own, chosen explicitly to avoid hierarchy collapse | top prior, then upsampler priors p(q_l \| q_{l+1}) | independent levels plus standalone reconstruction; no fusion |
| VQ-VAE-2 (Razavi et al., 2019) | top: Q(E_top(·)); bottom: Q(E_bot(·, D_top(e_top))), conditioned on top | one per level | D(e_top, e_bottom), both levels in one decoder | VQ-VAE loss | PixelCNN prior top, then bottom given top | non-residual, fused decoder; bottom *conditioned* on top (A_ovr's levels are independent) |
| HQ-VAE (Takida et al., TMLR 2024) (abstract) | Bayesian generalization of VQ-VAE-2 (SQ-VAE-2) and RQ-VAE (RSQ-VAE) | per layer | as parents | variational Bayes, self-annealing | — | formal framework containing both compositions; addresses layer collapse |
| Hierarchical Quantized Autoencoders (Williams et al., NeurIPS 2020) (abstract) | Markov chain of VQ-VAEs, each level encoding the level below | per level | each level reconstructs the level below | — | — | non-residual, Markov rather than independent |
| HieraTok (2025) (abstract) | multi-scale downsampling of a ViT token map; **scale-causal attention** (fine attends coarse) | — | — | — | +18.9% gFID, faster convergence; scale-causal beats full and scale-independent attention for generation | evidence that scale structure helps generation; closer to B than to A_ovr |
| DetailFlow (2025) (abstract) | 1-D tokens; a prefix of length k decodes a **downsampled image** | — | prefix | prefix-length-dependent degraded targets | AR "next-detail"; parallel inference with self-correction | standalone per-prefix objective, as A_ovr's per-level loss |
| FlexTok (Bachmann et al., ICML 2025) (abstract) | 1-D registers with nested dropout and causal masks | — | rectified-flow decoder from any prefix | end to end, REPA | AR over registers | nested dropout, ordered coarse-to-fine; no grids |
| XQ-GAN (2024; read) | VQ / RQ / PQ / LFQ / BSQ; multi-scale **residual** only (MSRQ, shared codebook) | — | — | — | VAR-style | no non-residual multi-scale variant; no non-residual gFID |
| Spectral Image Tokenizer (ICCV 2025) (abstract) | wavelet coefficients, coarse to fine, scale-causal encoder | — | — | — | AR | a fixed-transform route to coarse-to-fine |
| Is Hierarchical Quantization Essential? (Reyhanian & Wiskott, 2026) (abstract) | 2-level vs 1-level, capacity-matched | — | — | — | not tested | with collapse mitigated, single-level matches hierarchy on **reconstruction**; generation untested |

**Verdict on A_ovr.**
- Every component has prior art:
  - full-latent Gaussian-pyramid quantization: FlexVAR, FlowAR, Pyramidal Flow;
  - independent per-level description: Jukebox;
  - per-level standalone reconstruction: FlexVAR, Jukebox, DetailFlow;
  - learned fusion into one decoder: VQ-VAE-2;
  - nested level dropout: FlexTok, nested dropout (Rippel et al., 2014), quantizer dropout in SoundStream / RQ;
  - per-level straight-through: standard.
- The exact combination was not found, but it is not claimed as a contribution.
- **What is open:** the *causal* account of why this switch turned a poor generator (A_ref240, ILL 0.87) into the best one
  (A_ovr, 0.44) in Study 2.
  - FlexVAR's ablation (Table 4) compares residual prediction with the VAR tokenizer against GT prediction with its own
    tokenizer, so tokenizer and prediction target change together.
  - Its residual-target/FlexVAR-tokenizer cell is absent, and GT prediction with the VAR tokenizer "does not converge".
    That cell is itself an observation about how a residual tokenizer interacts with the generator.
  - Phase 2 is designed to fill this gap.

---------------------------------------------------------------------------------------------------------------------
## 2. Coordination of stochastic futures: shared latent variables, conditional dependence, parallel prediction

**The general mechanism is established.**
1. **Theory.**
   - Committing several tokens in one parallel step replaces their joint conditional by the product of marginals. The KL
     cost is their conditional total correlation (TC).
   - Recent analyses of masked diffusion bound the sampler's error by the marginal errors plus a sum of conditional TC
     terms over reveal steps, and relate accumulated error to mutual information between tokens. Sources: "Walk fast but
     be careful" (2026); "Generation Order and Parallel Decoding in MDMs" (2026); "How Much Dependency Can a Marginal
     Rule See?" (2026); "Masked diffusion as random sequential adsorption" (2026). All (abstract); preprints.
   - Corollary: any variable Z sampled *before* a parallel group such that the group is nearly independent given Z
     removes that group's TC cost. Z can be a coarse code, a learned latent or, if the model is trained to use it, a noise
     vector.
2. **Non-autoregressive translation.**
   - Gu et al. (ICLR 2018) name the "multimodality problem" (conditional independence cannot represent multimodal
     targets) and solve it with a latent sampled first (fertilities), shared by all parallel positions.
   - Kaiser et al. (ICML 2018) generate a short discrete latent autoregressively, then decode the sequence in parallel.
   - FlowSeq and latent alignment models follow. Knowledge distillation is the other remedy, reducing target
     multimodality instead.
3. **Repairing missing dependence at inference:** Discrete Copula Diffusion (ICLR 2025), CoDD (2026),
   dependency-guided and correlation-aware parallel decoding (2026), and Hierarchical Continuous Diffusion LMs (2026),
   whose shared continuous latent makes parallel tokens depend on a common variable. All (abstract).
4. **Images.**
   - In VAR / Infinity, structure forms at early scales and diversity is governed by an early-scale component; later
     scales refine ("Diversity Has Always Been There…", 2025; DiverseVAR, 2025) (abstract).
   - MaskGIT notes a diversity cost of many confident iterations.
5. **Video world models' outcome calibration:** CaliBench (TMLR, 2026) (abstract) tests image-to-video models on scenes
   with analytically known outcome laws (dice, binomial boards). It finds systematic over-concentration and mode collapse.
   This is the closest *evaluation* precedent for Phase 3's calibration test.

**Learned latents in stochastic video prediction (continuous, ELBO-trained).**
- SVG-FP / SVG-LP (Denton & Fergus, 2018): per-frame latents with a learned prior.
- SAVP (Lee et al., 2018).
- Improved conditional VRNNs with a latent hierarchy (Castrejón et al., ICCV 2019).
- Clockwork VAE (Saxena et al., NeurIPS 2021): slower-ticking higher levels.
- Greedy hierarchical VAEs (Wu et al., CVPR 2021).
- Compositional video prediction with a trajectory-level latent (Ye et al., ICCV 2019).
- VAE²'s analysis of posterior collapse in video prediction (2021).

The documented failure is that a strongly conditioned decoder ignores the latent (posterior collapse). Free bits / KL
budgets are the standard remedy. This is why Phase 3's latent baselines must be *trained to use* their latent (gate G6).

**What was not found.**
- A controlled comparison, on one code space, of
  1. coarse visual codes that are decoded and trained for reconstruction,
  2. a learned non-hierarchical latent of matched capacity,
  3. trained unstructured shared randomness (min-of-K / IMLE-style),
  as the coordinating variable for parallel video-token generation.
- In particular, none was scored against ground-truth event variables of a simulator with:
  - a between- vs within-prefix decomposition of trajectories, events, identity and appearance;
  - calibration to the known outcome law.
- Whether "coarse = decision, fine = realization" emerges is therefore an open empirical question here. That
  coordination *can* work is not.

---------------------------------------------------------------------------------------------------------------------
## 3. Error accumulation and robustness to imperfect earlier predictions

| line of work | mechanism | relation |
|---|---|---|
| Cascaded Diffusion (Ho et al., JMLR 2022) | **conditioning augmentation**: corrupt the low-resolution conditioning in training; prevents compounding error across resolution stages ("exposure bias") | the direct precedent for cross-*level* robustness |
| Scheduled sampling (Bengio et al., 2015) | condition on own samples during training | classic |
| xAR (Ren et al., 2025) (abstract) | "noisy context learning": train on noisy entities instead of ground truth | next-X / next-scale |
| SAR (2025, arXiv 2512.06421) (abstract) | scale-wise exposure bias: stagger-scale rollout + contrastive student forcing | next-scale specific |
| Diffusion Forcing (Chen et al., 2024), Self Forcing (2025), Rolling / Resampling Forcing (2025) (abstract) | noisy or self-generated temporal context in AR video diffusion | temporal, not cross-level |
| VideoAR (2026) (abstract) | cross-frame error correction, random frame masks; 3-D multi-scale tokenizer | temporal |
| Robust Latent / RobusTok (2025) (abstract) | tokenizer trained with latent perturbation (nearest-neighbour code swaps); pFID | decoder robustness to wrong tokens |
| Image Tokenizer Needs Post-Training (2025) (abstract) | decoder post-trained on the generator's actual tokens | decoder robustness to *systematic* errors |
| Study 1 / 2 recipe | 10% uniform corruption of visible codes in generator training | weak conditioning augmentation, already present |

**Verdict.** Generic robustness to earlier errors is established. Two things were not found:
- an analysis of how the **composition rule** (residual vs full-latent) determines whether a wrong coarse code makes the
  finer codes *inconsistent*. In a residual tokenizer, fine codes encode corrections relative to the coarse code; in a
  full-latent one, each level describes z independently and the fusion can let finer levels dominate;
- a measurement of this as an explanation for Study 2's A_ovr / A gap.

This is Phase 2's mechanistic outcome (cross-level error propagation).

---------------------------------------------------------------------------------------------------------------------
## 4. Generation-aware tokenizer training

| method | objective added to reconstruction | lesson |
|---|---|---|
| CRT, "When Worse is Better" (Ramanujan et al., NeurIPS 2025) (abstract) | a 2-layer **causal** transformer's L2 next-token prediction on **pre-quantized latents**, back-propagated into the encoder | reconstruction worse, generation better, 2–3× compute efficiency; **the direct precedent for Phase 4's factorization regularizer** |
| VA-VAE (Yao et al., CVPR 2025) | align latents with foundation-model features | reconstruction–generation dilemma |
| GigaTok (ICCV 2025) | semantic regularization when scaling | larger tokenizers can hurt AR generation |
| VTP (2025) (abstract) | joint reconstruction + representation pre-training | lower reconstruction weight helped generation |
| MAETok, l-DeTok, REPA-E (2025) | masked / denoising / end-to-end diffusion objectives | latent "diffusability" |
| ImageFolder (2024) (abstract) | product quantization so branches are less dependent; parallel sampling | **reduce inter-token dependence by tokenizer design**, close in spirit to Phase 4 |
| Semanticist / "Principal Components" tokens (2025) (abstract) | ordered 1-D tokens, PCA-like | ordering by importance |

**Verdict.** "Tokenizer trained for its generator" is established.
- A regularizer that targets **conditional factorizability of finer levels given coarser levels and context** (the TC
  term a parallel sampler pays) was not found as such.
- It is a small, direct adaptation of CRT (causal next-token → parallel conditional on the coarse levels).
- It is proposed in Phase 4 with that lineage stated. Novelty, if any, would come from showing that it reduces the
  measured TC and the number of realization passes needed. It would not come from the loss itself.

---------------------------------------------------------------------------------------------------------------------
## 5. Hierarchical predictive coding and iterative refinement
- Rao & Ballard (1999): higher levels predict lower ones, errors propagate up.
- PredNet (Lotter et al., 2017); PreCNet; pyramidal predictive networks.
- Dynamic predictive coding (Jiang & Rao, PLOS CB 2024) (abstract).
- Ladder / NVAE / VDVAE-type hierarchical VAEs.
- Iterative amortized inference (Marino et al., 2018).
- Upward revision (H9) is deprioritized by the reviewer.
- Study 2 kept two distinctions, and they stand:
  - frozen-model resampling (tested; not supported, not rejected);
  - explicitly trained bidirectional generation (untested).
- No Study 3 stage depends on this literature.

---------------------------------------------------------------------------------------------------------------------
## 6. Video next-scale and multiscale discrete generation (context for the real-video stage)
- InfinityStar (2025): bitwise multi-scale **residual** quantizer for video; "stochastic quantizer depth" (= nested
  dropout of residual levels).
- VideoAR (2026): next-frame × next-scale, 3-D multi-scale tokenizer.
- PyraTok (2026): language-aligned pyramidal video tokenizer with a shared binary codebook.
- Pyramidal Flow Matching (2025).
- WALL-SS (2026): next-scale world models.

All (abstract). The industrial systems use **residual** composition. A controlled full-latent result would therefore be
relevant to them, provided it survives the real-video stage.

---------------------------------------------------------------------------------------------------------------------
## 7. Closest-method comparison for the Study 3 question, equations

Notation: z = E(x) the future latent; levels g = 0..L−1; Down_g, Up area / linear resampling; Q_g nearest-code
quantization; e_g = C_g[q_g]; sg stop-gradient.

| | level content | decoding | what a wrong coarse code does to the decoded video | coordination of samples |
|---|---|---|---|---|
| residual (A / VAR / InfinityStar) | q_g = Q_g(Down_g(z − Σ_{h<g} Φ_h Up e_h)) | Σ_g Φ_g Up e_g | finer codes were chosen to correct *the true* coarse code; with a wrong coarse code, their corrections are applied to the wrong base. Error persists in the sum unless the generator regenerates every finer level consistently | early levels sampled first; finer levels conditioned on them |
| full-latent, separate decoders (FlexVAR, Jukebox) | q_g = Q_g(Down_g(z)) | finest level only (FlexVAR) or per level (Jukebox) | a wrong coarse code affects the output only through the generator's conditioning of finer levels | as above |
| full-latent, fused (A_ovr) | q_g = Q_g(Down_g(z)) | W·[Φ_g Up e_g]_g with nested dropout | each level independently approximates z; the learned W can down-weight coarse where finer levels disagree | as above |
| learned latent (SVG-LP, Kaiser 2018, LaNMT) | z_lat ~ q(· \| x, ctx), prior p(z_lat \| ctx) | decoder p(x \| ctx, z_lat) | — | z_lat sampled first, shared by all positions |
| conditioning augmentation (cascaded diffusion) | — | — | trained to be robust to a *corrupted* coarse input | — |

**Inference procedures compared in Study 3:**
- fwd: coarse groups first, s passes per group;
- flat: random order over all tokens, same passes;
- latent-first: the latent, then the tokens in parallel rounds;
- decision-first (Phase 4): small decision group sampled near-exactly, realization in few parallel passes.

---------------------------------------------------------------------------------------------------------------------
## 8. Sources
Read section by section:
- FlexVAR: https://arxiv.org/abs/2502.20313
- XQ-GAN: https://arxiv.org/abs/2412.01762

Abstract or search snippets only:

**Image tokenizers and multiscale generation**
- VAR: https://arxiv.org/abs/2404.02905
- FlowAR: https://arxiv.org/abs/2412.15205
- Pyramidal Flow Matching: https://arxiv.org/abs/2410.05954
- VQ-VAE-2: https://arxiv.org/abs/1906.00446
- HQ-VAE: https://arxiv.org/abs/2401.00365
- Hierarchical Quantized Autoencoders: https://arxiv.org/abs/2002.08111
- HieraTok: https://arxiv.org/abs/2509.23736
- DetailFlow: https://arxiv.org/abs/2505.21473
- FlexTok: https://arxiv.org/abs/2502.13967
- Is Hierarchical Quantization Essential?: https://arxiv.org/abs/2601.22244
- Spectral Image Tokenizer: https://arxiv.org/abs/2412.09607
- ImageFolder: https://arxiv.org/abs/2410.01756
- Semanticist: https://arxiv.org/abs/2503.08685
- MS-VQ-VAE (video): https://arxiv.org/abs/2512.24547
- PyraTok: https://arxiv.org/abs/2601.16210

**Audio**
- Jukebox: https://arxiv.org/abs/2005.00341

**Parallel decoding, shared latents and total correlation**
- NAT, Gu et al.: https://arxiv.org/abs/1711.02281
- Kaiser et al.: https://arxiv.org/abs/1803.03382
- FlowSeq: https://arxiv.org/abs/1909.02480
- Discrete Copula Diffusion: https://arxiv.org/abs/2410.01949
- CoDD: https://arxiv.org/abs/2603.00045
- Total correlation in DLM parallel decoding: https://arxiv.org/abs/2611.31990
- Generation order and parallel decoding in MDMs: https://arxiv.org/abs/2602.00286
- Walk fast but be careful: https://arxiv.org/abs/2606.22976
- Random sequential adsorption: https://arxiv.org/abs/2611.07845
- Hierarchical Continuous Diffusion LMs: https://arxiv.org/abs/2610.02193
- MaskGIT: https://arxiv.org/abs/2202.04200
- Diversity in VAR: https://arxiv.org/abs/2511.17074
- DiverseVAR: https://arxiv.org/abs/2511.21415

**Evaluation and stochastic video prediction**
- CaliBench: https://arxiv.org/abs/2608.16829
- SVG: https://arxiv.org/abs/1802.07687
- SAVP: https://arxiv.org/abs/1804.01523
- Improved conditional VRNNs: https://arxiv.org/abs/1904.12165
- Clockwork VAE: https://arxiv.org/abs/2102.09532
- Greedy hierarchical VAEs: https://arxiv.org/abs/2103.04174
- VAE²: https://arxiv.org/abs/2101.12050

**Error accumulation and robustness**
- Cascaded Diffusion: https://arxiv.org/abs/2106.15282
- xAR: https://arxiv.org/abs/2502.20388
- SAR: https://arxiv.org/abs/2512.06421
- Resampling Forcing: https://arxiv.org/abs/2512.15702
- Robust Latent: https://arxiv.org/abs/2503.08354
- Image Tokenizer Needs Post-Training: https://arxiv.org/abs/2509.12474

**Generation-aware tokenizer training**
- CRT ("When Worse is Better"): https://arxiv.org/abs/2412.16326
- VTP: https://arxiv.org/abs/2512.13687
- GigaTok: https://arxiv.org/abs/2504.08736

**Video generation**
- InfinityStar: https://arxiv.org/abs/2511.04675
- VideoAR: https://arxiv.org/abs/2601.05966

**Predictive coding**
- Dynamic predictive coding: Jiang & Rao, PLOS Computational Biology, 2024
- Hierarchical predictive coding models in a deep-learning framework: https://arxiv.org/abs/2005.03230

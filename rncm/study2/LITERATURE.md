# Study 2 literature review (2026-12-25)

This review was written for Study 2 of R-NCM. It covers the work closest to what Study 1 found and to what Study 2 might claim. The earlier review (`rncm/LITERATURE.md`) is not repeated; this one cites it where it already covered a topic (parallel-decoding theory, pseudo-Gibbs revision, GAZER, RMDM).

## 0. How each paper was read

The papers were read through a fetch tool. Most fetches returned about the first 40k characters of the paper verbatim; the rest of the paper came back as a model-written summary. Every claim below is tagged with how it was obtained:

| tag | meaning |
|---|---|
| **[V]** | read verbatim, in the part of the paper the fetch returned |
| **[S]** | from the model-written summary of the part that was not returned verbatim; treat as unverified, especially table numbers |
| **[A]** | abstract or search snippet only |
| **[I]** | my own inference, not a statement of the paper |

No paper below was read completely. Before any claim rests on a number marked [S], that number should be checked against the paper's PDF tables. One paper could not be read at all (Chalcroft, "Tokenizer–Generator Coupling in Medical Image Generation", 2608.07713: the PDF fetch returned compressed bytes); it is cited only from its search snippet.

## 1. The starting point: Next-Concept Modeling (NCM, arXiv 2610.14162; text)

**Architecture and objectives.**
- The tokenizer is a multiscale residual VQ-VAE over text embeddings. Level k quantizes the downsampled residual, u_k = Down_k(z^(k−1)) (Eq. 7), and the reconstruction is z^(k) = z^(k−1) + R_k(e_k(r_k)) (Eq. 8). The level lengths grow, ℓ1 < … < ℓK = L. [V]
- Tokenizer loss (Eq. 9): cross-entropy reconstruction plus β·MSE(z, sg[ẑ]) + MSE(sg[z], ẑ), with nested dropout over k and a straight-through estimator. [V]
- The generator predicts all codes of one level in parallel in one forward pass, so generation takes K passes (Algorithm 2). Its loss is level-weighted cross-entropy, w_k ∝ ℓ_k^(−α) (Eq. 10). [V]
- The tokenizer is trained first and then frozen; the generator has no influence on it. [V]

**What the levels represent.**
- The paper's claim is qualitative: "coarse levels capture global structure while finer levels add detail". [V]
- WMT14 BLEU by decoding depth is not monotonic (6.0 at level 1, 17.7 at level 6, 51.7 at level 8, 77.8 at level 11). [V]

**Revision and robustness.**
- There is no revision step: each level is generated once (Algorithm 2). [V]
- "Conditioning corruption": during training, a fraction of the conditioning codes is replaced by other codes of the same level's codebook, with the ground truth kept as the label. [V]; the ablation is [S].

**Variable length.** Lengths and depth are fixed per dataset. [S]

**Results.** 10–31× fewer function evaluations than diffusion LMs at similar quality on LM1B, OWT and XSum. [V, abstract]

**Relevance.** Study 1's arm A and its level-parallel generator are the video version of this design. Two NCM ideas matter for Study 2:
- NCM generates each level in a single pass, which Study 1 reproduced (fwd1 = fwd4).
- Its conditioning corruption is the same idea as Study 1's 10% corruption of visible codes.

NCM does not touch generation-aware tokenizer training, learned-query tokens, fine-to-coarse revision or adaptive depth.

## 2. Learned-query and register tokenizers, coarse-to-fine and variable length

### FlexTok (Bachmann et al., arXiv 2502.13967; images)

**Architecture.** [V]
- A ViT with up to 256 register tokens reads 2D VAE latents (16 channels, 8× downsampling, 2×2 patches).
- Masks: register i attends to register j only if i ≥ j; registers attend to all patches; patches do not attend to registers.
- Quantizer: FSQ with levels [8,8,8,5,5,5] (64k codes).
- Decoder: a rectified-flow model with adaLN-Zero.

**Training.**
- Nested dropout keeps K_keep tokens, uniform in {1..K}, or powers of two in one variant. The two parts of the paper disagree on which was used in the main runs. [V/S conflict]
- Loss: rectified flow plus REPA (alignment to DINOv2). No loss from the generator reaches the tokenizer. [V]

**Generation.**
- A LlamaGen-style AR generator samples token by token, and the token count is chosen at sampling time. [V]
- The paper suggests stopping "as soon as the condition is fulfilled", but describes no stopping mechanism. [V]

**Results.**
- ImageNet with a 1.33B AR model and no CFG: d18-d28 at 32 tokens reaches rFID 1.45 / gFID 1.86. [V]
- Token sweep (gFID): 1 token 3.14, 16 tokens 1.75, 32 tokens 1.71, 256 tokens 2.45. [S] More tokens can be worse for generation. [I]
- The first tokens carry semantics, with DINOv2 class accuracy plateauing near 32 tokens. [V]

**Revision and robustness training:** none. [V]

### VideoFlexTok (Atanov et al., arXiv 2604.12887, ICML 2026; video) — the closest published tokenizer to arm B

**Architecture.**
- Registers are interleaved in time with the VAE latents ([p1, r1, …, pT, rT]) under a time-causal mask; the registers are causal among themselves. [V]
- 256 registers per latent frame; FSQ with 64k codes; the input is VidTok 3D-VAE latents (f = 4, 8, 8). [V]
- Decoder: a time-causal DiT with rectified flow. [V]

**Training.**
- Nested dropout masks the last K − k tokens. The paper says k is uniform; the summary says powers of two. [V/S conflict]
- Loss: rectified flow plus REPA. No loss from a downstream generator. [V]

**What the coarse tokens carry.**
- Semantics, motion and geometry; colour is abstracted away. [V]
- With an edited first frame and only 1–2 tokens per frame, the first tokens "primarily capture the motion information". [V]

**Generation.**
- A LLaMA-like AR model in time-first order; the token budget is chosen at inference, and "all token budgets lead to plausible generations". [V]
- No learned stopping. No revision of earlier tokens. No robustness training. [V]

**Results.**
- K600 class-to-video with a 2.2B AR model: rFVD 48.7, gFVD 80.0, against LARP 42.1 / 87.5. [S]
- gFVD by tokens per frame: 1 → 187, 4 → 151, 16 → 153, 64 → 210, 256 → 247. [S] Again, more tokens give worse generation beyond a point. [I]
- A flat 1D variant is much worse (gFVD 352). [S]
- On text-to-video it reaches quality comparable to a 5× larger model, and 672 vs 5,376 tokens for 81 frames. [V]

**Overlap with arm B.**
- Shared: learned register/query tokens read from a latent video grid, causal ordering among tokens, nested dropout giving coarse-to-fine order, and a variable token budget at generation.
- Different:
  - generation: AR token by token, not level-parallel;
  - decoder: flow, not deterministic;
  - quantizer: FSQ, not a cosine VQ;
  - B has no time-causal structure (its tokens are global over 10 frames);
  - B has explicit levels of 4/16/64/256 tokens with block-causal attention; VideoFlexTok's registers are causal one by one.

**What VideoFlexTok does not test.** It never isolates, in one fixed generator, *why* register tokens generate better than a grid tokenizer, which is what Study 1 measured. Its flat-1D and time-causal-2D ablations are the nearest, and they change several things at once. [S]

### LARP (Wang et al., arXiv 2410.21264, ICLR 2025; video)

**Architecture.** [V]
- n learned holistic queries are concatenated with the patch embeddings, and only the query outputs are quantized.
- Quantizer: a stochastic VQ that samples codes from a cosine softmax at temperature 0.03 (codebook 8,192, dimension 8).
- Decoder: a transformer with learnable patch queries.

**Objective.**
- L = L_rec + α·L_prior with α = 0.06. [V]
- The prior is a 21.7M-parameter GPT trained jointly. Its input is a projection of the de-quantized latents, so its NLL gradients reach the encoder, which pushes the tokenizer towards codes an AR model can predict. [V]
- Scheduled sampling inside the prior (token-level mixing, warmed up to a rate of 0.5). [V]

**Ablations (LARP-B, gFVD).** [S; check the table]
- Without the prior: rFVD 23, gFVD 190. With it: rFVD 31, gFVD 107.
- Without scheduled sampling, gFVD 142. With deterministic quantization, gFVD 149.
- So better reconstruction came with worse generation.

**Results.** UCF-101 gFVD 57 with a 632M-parameter AR model. [V/S]

**Revision, coarse-to-fine order, robustness:** none described. [V]

**Relevance.**
- LARP is the closest prior work for "train the video tokenizer with a generation-side signal".
- Its signal is the prior's **predictability** (NLL), not the **decoded consequence** of prediction errors.
- Study 1 found that predictability (CE) ranked the arms in the opposite order to generation quality: B has higher CE and is better. So LARP's signal and the one Study 2 needs are not the same (§4 and NOVELTY.md).

### DetailFlow (arXiv 2505.21473; images)

**Tokenizer.** A 1D token sequence in which a prefix of n tokens is trained to reconstruct a downsampled image at resolution ℛ(n) = R − b(N − n)^α (α = 1.5); codebook 8,192 × 8. [V/S]

**Generation and self-correction.**
- Parallel decoding works on groups of tokens: causal across groups, bidirectional within a group. [V]
- Self-correction: in training, a group is perturbed by sampling each of its tokens from its 50 nearest codebook entries, and the *encoder* produces corrected later tokens conditioned on the noisy group. The AR model is trained on 30% of such sequences. [V]
- Only **later** groups are corrected; earlier groups are never revised. The paper says later tokens "lack the capacity to rectify global errors". [S]

**Results.** gFID 2.96 with 128 tokens, against VAR's 3.3 with 680 tokens. [V] Parallel decoding with g = 4: 4.11, and 3.68 with self-correction added. [S]

**Relevance.** DetailFlow is the closest published "generator robust to its own earlier errors" scheme in a coarse-to-fine 1D tokenizer. Note that it builds its training errors from **codebook neighbours**, not from the generator's own predictions.

### ResTok + HAR (arXiv 2601.03955; images)

**Tokenizer.**
- A 1D ViT tokenizer based on TiTok-L with 128 latent tokens, VQ 8,192 × 8. [V]
- It adds hierarchical residuals: image tokens are pooled into scales inside the encoder, coarse-to-fine attention is masked, and latent tokens are pooled, upsampled and subtracted. [V]

**Generator (HAR).** A next-token AR prefix, then "an entire level of latent tokens at once": level-parallel generation in 9 steps. [V/S]

**Results.** gFID 2.34. [V]

**Ablation (no CFG, 30-epoch tokenizer).** [S] Baseline gFID 6.01; four hierarchies without residuals 6.58; with both residuals 4.56, while rFID got worse (1.67 → 2.11).

**Revision and robustness:** none.

**Relevance.**
- This is the closest published image analogue of "hierarchical learned-query tokens + level-parallel generation".
- Its ablation suggests that **residual** structure *inside* a 1D learned-query tokenizer helps generation. So the A-vs-B contrast in Study 1 cannot be read as "residual is bad".

### EOSTok tokenizer (arXiv 2605.00503; images)

A TiTok-style 1D tokenizer: causal over queries, IBQ quantizer, 4,096 codes, 256 tokens, nested dropout. [V/S] Its training objective is covered in §4.

### TiTok, One-D-Piece, "Semanticist" (principal-component tokens) [A/M]

These are 1D learned-query tokenizers with tail-drop or PCA-like ordering. They were not read for this review and are cited only as the family that FlexTok and DetailFlow belong to.

### MilliVid (arXiv 2606.09056; video)

- Per-frame hierarchical **continuous** latents from an image pyramid; each level is decodable on its own. [V]
- Video diffusion with a coarse-to-fine rollout.
- Coarse tokens are **never revised**: the model "does not see the fixed (already generated) or pending (not yet generated) tokens". [V]
- No robustness training. Long-horizon results are much better than FramePack (FID 29 vs 58). [V]

## 3. Residual and hierarchical quantization, and next-scale generation

- **VAR** (next-scale prediction) and **HMAR** were covered in the earlier review.
  - In VAR the finest scale equals the latent grid. [I, from VAR's design]
  - Study 1's arm A does **not** have this property (AUDIT.md finding F1).
- **Infinity** (arXiv 2412.04431): bitwise next-scale AR with **Bitwise Self-Correction (BSC)**.
  - Procedure [V]: the bits of each scale are flipped with a probability drawn uniformly from [0, p], the accumulated feature is recomputed from the flipped scales, and the **next** scale's target is re-quantized against the flipped prefix.
  - So the model learns to correct, *at later scales*, the errors that earlier scales make. Earlier labels are never rewritten. [V]
  - Gains: FID 9.76 → 3.48 at 512²; a random flip *without* re-quantization gives no gain (9.69); p = 30% is best. [S; tables]
- **GRN** (arXiv 2604.13030; ByteDance; images and video)
  - Tokenizer: Hierarchical Binary Quantization over Wan-2.1 VAE latents, with per-round error below 1/2^j. [V]
  - Generator: predicts the **whole token map** at each step, starting from random tokens. At step t the input is F_t = S_t·Y_t ⊕ S̄_t·Y_rand, with a random selection mask growing to 100%, so filled tokens can be **overwritten** at any position. [V]
  - Training mixes ground-truth and random tokens at uniform ratios. [V]
  - Selecting tokens by confidence was worse than random selection (FID 3.63 vs 10.64). [V/S]
  - ImageNet FID 1.81 (GRN-G). [V]
  - Relevance: GRN is the clearest published case of **trained revision of any already-generated token**. It is not level-wise, so "fine-to-coarse" does not apply to it.
- **SAR**, "Rethinking training dynamics in scale-wise AR" (arXiv 2512.06421)
  - Student-forcing passes, plus a loss aligning student-forced outputs with teacher-forced ones. [V]
  - Coarse scales are never revised. [V]
  - FlexVAR-d16 FID 3.05 → 2.89. [S]
- **PyraTok, HiTVideo** [A]: pyramidal / multi-scale discrete video tokenizers.

## 4. Generation-aware tokenizers and decoders

This is the area most relevant to Study 2's Phase 3 and the one with the **most overlap** with what Study 2 might propose.

**LARP** — see §2. A prior-NLL loss pushes the encoder towards predictable codes. [V]

**CRT**, "When Worse is Better" (arXiv 2412.16326)
- A 2-layer causal transformer with an ℓ2 next-token loss on **pre-quantization** latents, backpropagated into the encoder (λ = 4). [V/S]
- rFID gets worse (2.36 vs 2.21) while gFID gets better: 2.35 vs 2.55 at 775M, and 2.18, matching LlamaGen-3B. [V]
- Validation CE predicts gFID ordering "only when the number of training steps is held constant". [V]
- Codebook utilisation and entropy did not explain the gain. [S]

**RecaP**, "Same Tokenizer, Better Tokens" (arXiv 2611.33261)
- Nothing in the model is trained. Per image, codes are chosen by k* = argmin_k ℓ(x, D(q(k))) + (λ/n)(−log₂ p(k|y)) over the 16 nearest codes per position. [V]
- **Code synonymy is explicit**: two reconstruction-only searches "agree on only 55% of token positions at equal PSNR". [V]
- gFID-50k improves 16% on IN-1k (p = 0.003). [V]

**EOSTok** (arXiv 2605.00503, ICML 2026) — the closest existing *decoded-consequence* objective
- End-to-end: L_E2E = L_VQVAE + λ_NTP·L_NTP, with the NTP gradient reaching the encoder through a soft index matrix. [V]
- **APR loss**: L_APR = ‖x − D_ψ(G_θ(z_q))‖², i.e. the generator's teacher-forced continuous prediction is *decoded* and compared with the image. [V]
- Gradient path: Eq. 4 depends on encoder, decoder and generator; the summary says both NTP and APR reach the tokenizer. [V/S]
- NTP alone collapses code usage: 51.8% usage, gFID 8.01. Adding APR restores 99.7% usage and gives gFID 3.32 against a 3.82 baseline. [V]
- Overhead about 15% FLOPs. [S]
- Images only, flat 1D, AR; no hierarchy-specific error model; teacher-forced (not sampled) predictions; target = the recorded image. [V/I]

**GEAR** (arXiv 2606.32039)
- Joint VQ + AR training through a soft read-out π = softmax(A/τ). The tokenizer is updated only with L_VQ + λ·L_align (soft branch); NTP never reaches the tokenizer. [V]
- The straight-through variant collapses (gFID ≈ 105). [V/S]

**l-DeTok** (arXiv 2507.15856)
- The decoder must reconstruct from corrupted latents: x′ = (1 − τ)x + τε(γ), γ = 3, plus random masking up to 70%. [V]
- Better generation for six generators (MAR-B FID 3.31 → 2.65 for the combined corruptions). [V]
- Continuous latents; no generator signal. [V]

**RobusTok**, "Image Tokenizer Needs Post-Training" (arXiv 2509.12474; earlier 2503.08354)
- Main training: with probability β = 0.1 per image, chosen VQ indices are replaced by one of their top-δ = 100 nearest codebook neighbours, with δ annealed. The perturbation is applied after the VQ loss, "to enhance decoder robustness". [V]
- Post-training: encoder and quantizer frozen. The decoder is fine-tuned on latents that are a σ-fraction reconstructed and the rest **generated** (AR) or SDEdit'ed (diffusion), **paired with the real source image as target**. [V]
- **pFID** (FID under synthetic perturbation) is claimed to correlate with gFID better than rFID, from scatter plots without a coefficient. [V]
- RAR-L gFID 1.60 → 1.36. [V]
- Failure modes: without annealing, "mode collapse and loss of generation diversity"; post-training can hurt some tokenizers at some σ. [V]
- The evidence that its perturbations resemble generator errors is only an MMD-based choice of α and δ. [V]

**Sample-Aligned Decoders (SAD)** (arXiv 2611.22458)
- Only the decoder is trained: L = ‖D_φ(E(x)) − D_0(E(x))‖₁ (anchor) + λ·d̂(ψ(D_φ(z_gen)), ψ(x_real)), with **unpaired** real images and a frozen DINOv2 ψ; d̂ is a GAN hinge or MMD. [V]
- It argues against perturbation-based robustness. A noise-robust decoder and paired post-training did *not* help in its ablation (FID 13.40 and 13.10 vs 13.32 baseline), while SAD gave 12.36. [V]
- It explicitly "cannot add diversity or repair wrong structure". [V]
- DiT-XL/2 FID 2.30 → 2.13 at 0.9 GPU-h of decoder training. [V]
- Video is future work. [V]

**HiTokSR** (arXiv 2606.01157; super-resolution) [A]: decoder-only fine-tuning on the generator's top-5 samples; top-1 fine-tuning "overfits to the generator's fixed bias".

**GigaTok** [A]: increasing tokenizer capacity improves reconstruction and degrades generation.

**Chalcroft 2026** [A]: none of the generator-free statistics tested (token entropy, PSNR, …) predicted generation quality.

**Summary of the area.**
- (i) Reconstruction does not predict generation; several groups show reconstruction getting worse while generation improves (LARP, CRT, l-DeTok, ResTok, GigaTok).
- (ii) Two families of fixes exist:
  - make codes more **predictable** (LARP, CRT, RecaP, EOSTok's NTP);
  - make the decoder **robust or aligned** to generator outputs (RobusTok, SAD, HiTokSR, l-DeTok, EOSTok's APR).
- (iii) Whether random perturbations resemble generator errors is disputed (RobusTok post-training and SAD say they do not).
- (iv) **None** of these:
  - is hierarchical with a level-parallel generator;
  - is evaluated on video dynamics and physical validity;
  - handles multiple valid futures in the decoder target (all pair a generated latent with one recorded image or use distribution matching);
  - separates *representation* effects from *decoder* effects with a decoder-swap control. [I, from what was read]

## 5. Robustness of the generator to its own errors

- NCM conditioning corruption; Infinity BSC; DetailFlow self-correction; SAR; GRN's random-token training; MaskGIT-style corruption (Study 1 used 10% corruption of visible codes).
- All of these make **later** predictions robust to **earlier** errors, except GRN, which can overwrite any token.
- **None** revises a coarser level using information from a finer level after the finer level exists. [V for DetailFlow, BSC, SAR, MilliVid and ResTok]

## 6. Parallel decoding, masked and any-order generation

Covered in `rncm/LITERATURE.md` §10:
- Li & Cai; EB-Sampler; Li & Shen ("Coordination or Conditioning?"); Goyal et al. on pseudo-Gibbs with masked-LM conditionals; ReMDM.

The implication for Study 2, from that theory and from Study 1's flat pass curve, is set out in ARCHITECTURE.md §4.1. If a single pass per level already matches four passes, the within-level dependence the parallel sampler ignores is small. A revision step that uses only the same model's conditionals then has little error to remove; it can help only if it brings in information the draft did not use (an outcome-trained critic, or computation exposed in the finer draft).

## 7. Revision and refinement samplers

- **Token-Critic** (Lezama et al., ECCV 2022) [A]
  - A second transformer is trained to tell real tokens from generated ones; the lowest-scored tokens are re-masked and resampled.
  - Gains on ImageNet are complementary to classifier rejection.
- **GRN** (§3): trained random re-masking of all positions.
- **GAZER**: an external MLLM critic rewinds one scale. Covered in the earlier review.
- **TECO** (draft-and-revise MaskGIT for video) and **PredToken** [A].
- **The project's own negative result.** `ncm_bidir` gate V (learned value of a coarse revision): held-out AUROC 0.52, FAIL. The frozen-NCM revision line was closed (`rncm/PROGRESS.md`, earlier commits). Any new revision design must explain why it would not fail the same way.

## 8. Adaptive computation and variable length

- **ElasticTok** (arXiv 2410.08368)
  - Per-block tail-drop with FSQ or VAE.
  - Inference by a target length or a reconstruction threshold; full search costs 4,096 NFE, and neural regression gives 9% error. [V]
  - 1.3–5× fewer tokens at the same threshold; no generator is studied. [V]
- **AdapTok** (arXiv 2505.17011)
  - A block-causal 1D tokenizer with per-block tail-drop (l from a truncated Gaussian on [32, 512]); a learned scorer; integer-linear-programming allocation over a batch under a global budget. [V]
  - The **tokenizer**, not the generator, decides the lengths at encode time. [V]
  - UCF gFVD 67; "comparable to CausalTok with 1.8× fewer tokens". [V]
  - No oracle upper bound and no generator latency. [S]
- **EVATok** (arXiv 2603.12267)
  - Brute-force search over 625 per-block assignments with a proxy tokenizer, then a ViT-S router. [V]
  - 24–30% fewer tokens at similar rFVD/gFVD. [V]
  - No generator latency; router top-1 accuracy only 6–12%. [S]
- FlexTok and VideoFlexTok: the budget is chosen by the user at generation time (§2).
- **Gap.** No work found lets the **generator** decide its depth during generation *and* reports measured generator latency against an oracle and a fixed-budget baseline. [I] Study 1's oracle analysis (AUDIT.md F9) suggests the gap may not be worth filling at this scale.

## 9. Language modeling

- **Large Concept Models** (Meta, arXiv 2412.08821) [A]: autoregressive prediction of sentence embeddings (SONAR) as "concepts", by MSE, diffusion or quantized variants. The hierarchy is one level of concepts above tokens; there is no revision.
- **ConceptLM / Next Concept Prediction** (arXiv 2602.08984) [A]: predicts discrete multi-token concepts.
- **NCM** (§1).
- Latent reasoning (e.g. Coconut), self-correction with RL (SCoRe), and the hierarchical diffusion LM HDLM (2510.08632, search only in the earlier review) were **not read** for this review and are not relied on.
- The transferable lessons are those of §6: parallel-decoding error theory and pseudo-Gibbs validity.

## 10. Benchmarks for generalization

- **Stochastic Moving MNIST.** I3D-based FVD/LPIPS may be poorly suited to it (arXiv 1904.12165). [A]
- **BAIR robot pushing.**
  - 64×64; the standard protocol conditions on 1–2 frames.
  - FVD is computed on 256 samples and is biased at that size; a 30k-sample balanced protocol has been proposed (arXiv 2304.13723, 2003.04035). [A]
  - VideoGPT (VQ-VAE + transformer) reports FVD 103.3. [A]
- **Physion** (8 physical scenarios) and **CLEVRER** (collisions) are physics-oriented but larger. [A]
- **UCF-101 and K600** are the standard discrete video-tokenizer benchmarks (LARP, AdapTok, EVATok, VideoFlexTok). They are too expensive at their usual resolutions for a 24 GB Turing GPU at useful scale. [I]

## 11. The closest works, side by side

| work | tokens | what the hierarchy represents | generation | generator affects tokenizer? | variable length | revisits earlier tokens | trained against realistic generator errors | overlap with Study 2's candidate (NOVELTY.md) |
|---|---|---|---|---|---|---|---|---|
| NCM (text) | residual multiscale VQ | global → detail (qualitative) | level-parallel, 1 pass per level | no | no | no | random code corruption in the generator | the generation scheme |
| VideoFlexTok | 1D registers on 3D-VAE latents, nested dropout, FSQ 64k | semantics/motion first | AR token by token | no | user-chosen budget | no | no | tokenizer design (≈ arm B family) |
| FlexTok | 1D registers, nested dropout | semantics first | AR | no | user-chosen | no | no | tokenizer design |
| ResTok + HAR | 1D + hierarchical residuals | pooled scales | level-parallel after AR prefix | no | no | no | no | level-parallel from hierarchical 1D tokens (images) |
| DetailFlow | 1D, prefix ↔ resolution | resolution | grouped parallel | no | yes (resolution) | later groups only | codebook-neighbour perturbation | generator-side robustness |
| LARP | holistic queries, stochastic VQ | none (implicit order) | AR | **yes: prior NLL** | no | no | scheduled sampling in the prior | generation-aware video tokenizer (predictability) |
| CRT / RecaP | grid VQ | none | AR | yes (predictability) / code choice | no | no | no | predictability signal |
| EOSTok | 1D IBQ, nested dropout | none | AR | **yes: NTP + decoded prediction (APR)** | no | no | teacher-forced predictions, decoded | **closest to a decoded-consequence objective** |
| RobusTok | grid VQ | none | AR / diffusion | decoder post-trained on generated latents | no | no | **top-δ neighbour swaps + generated latents (paired)** | **decoder robustness to generator errors** |
| SAD | continuous | none | diffusion | decoder aligned to generated latents (unpaired) | no | no | real generated latents | **decoder adaptation** |
| Infinity BSC | bitwise multiscale | scales | next-scale AR | no | no | no (later scales correct) | random bit flips + re-quantization | robustness at later levels |
| GRN | hierarchical binary quantization | rounds | parallel, any-position overwrite | no | no | **yes, any token, random selection** | random-token mixing | trained revision (not level-wise) |
| AdapTok / EVATok / ElasticTok | 1D / block tail-drop | — | AR | no | **yes (tokenizer decides)** | no | no | adaptive depth |
| GAZER (earlier review) | next-scale | scales | next-scale AR | no | no | **rewinds one scale with an external critic** | no | fine → coarse via critic |

## Sources (this review)

- NCM: https://arxiv.org/html/2610.14162
- VideoFlexTok: https://arxiv.org/html/2604.12887v1 · project https://videoflextok.epfl.ch · ICML https://icml.cc/virtual/2026/poster/64675
- FlexTok: https://arxiv.org/html/2502.13967
- LARP: https://arxiv.org/html/2410.21264v2
- l-DeTok: https://arxiv.org/html/2507.15856v2
- RobusTok: https://arxiv.org/html/2509.12474v1 · https://arxiv.org/html/2503.08354v1
- Sample-Aligned Decoders: https://arxiv.org/html/2611.22458v1
- EOSTok: https://arxiv.org/html/2605.00503
- GEAR: https://arxiv.org/html/2606.32039
- DetailFlow: https://arxiv.org/html/2505.21473v2
- Infinity: https://arxiv.org/html/2412.04431v2
- SAR: https://arxiv.org/html/2512.06421
- AdapTok: https://arxiv.org/html/2505.17011v2
- EVATok: https://arxiv.org/html/2603.12267
- ElasticTok: https://arxiv.org/html/2410.08368v2
- RecaP: https://arxiv.org/html/2611.33261
- CRT: https://arxiv.org/html/2412.16326v2
- GRN: https://arxiv.org/html/2604.13030
- MilliVid: https://arxiv.org/html/2606.09056v1
- ResTok: https://arxiv.org/html/2601.03955
- Search only [A]:
  - Chalcroft: https://arxiv.org/pdf/2608.07713
  - HiTokSR: https://arxiv.org/html/2606.01157v1
  - Token-Critic: https://arxiv.org/pdf/2209.04439
  - Large Concept Models: https://arxiv.org/abs/2412.08821
  - ConceptLM: https://arxiv.org/html/2602.08984
  - PyraTok: https://arxiv.org/html/2601.16210.pdf
  - VideoGPT: https://arxiv.org/pdf/2104.10157
  - BAIR FVD protocol: https://arxiv.org/pdf/2304.13723

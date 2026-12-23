# A-NCM: related work and what is ours

Reviewed 2026-12-23, adding to `ncm_mac/concept_study/LITERATURE.md` (2026-12-19).

**Read status.** Each paper was read from its arXiv HTML. Long papers were read verbatim for roughly the first 40k characters; the rest
came from a model-written summary of the page. Claims from the summary part are marked (S) and must be checked before they are cited.
Nothing here relies on memory.

## Closest work

| work | tokenizer | generator | revision of generated content | adaptive computation |
|---|---|---|---|---|
| **NCM** (Kumbong, Khare et al., Stanford / Together AI, [2610.14162](https://arxiv.org/abs/2610.14162), text) | Multiscale residual VQ (VAR-style, Eq. 7–8). Each level quantizes the downsampled residual. Nested dropout over levels. Loss = reconstruction + VQ terms (Eq. 9). Trained first, then frozen; **no predictive or prior-aware term** | One pass per level; codes within a level independent given ẑ^(k−1) (Eq. 4–5). Block-diagonal attention; prefix-LM for conditioning. Level weights ℓ_k^(−α). Uniform conditioning corruption | **None** (Alg. 2 only accumulates) | **None** in the read text. Fixed depth and lengths are listed as limitations (S); input-dependent schedules, end-to-end training and model-error corruption are future work (S) |
| **VideoFlexTok** (Atanov et al., Apple / EPFL, [2604.12887](https://arxiv.org/abs/2604.12887)) | Registers interleaved with the latents of a **pretrained 3D VAE** (VidTok), time-causal; **not tied to patches**. FSQ (64k codes). Nested dropout gives a coarse-to-fine order inside each frame. Rectified-flow DiT decoder plus REPA to DINOv2. Predictiveness is only argued from causal structure, not trained | GPT-style AR, token by token, "time-first" order | None | The user picks the number of tokens per frame; the model does not decide |
| **VideoAR** (Ji et al., Baidu, [2601.05966](https://arxiv.org/abs/2601.05966)) | Causal 3D conv, multiscale residual quantization per frame, bitwise (Infinity) | Next-scale within a frame, AR across frames, block-wise causal mask | **Training-time only**: XOR bit-flip corruption of earlier frames and scales with re-quantized targets (from Infinity's bitwise self-correction). No revision at inference | None |
| Infinity, bitwise self-correction ([2412.04431](https://arxiv.org/abs/2412.04431)) | Bitwise multiscale | VAR | Training-time random bit flips with re-quantized next-scale targets; no inference-time revision | None |
| VAR ([2404.02905](https://arxiv.org/abs/2404.02905)) | Multiscale residual VQ | Next-scale, block-causal | None ("r_k can only attend to its prefix") | None |
| FlexTok ([2502.13967](https://arxiv.org/abs/2502.13967)), ALIT ([2411.02393](https://arxiv.org/abs/2411.02393)), ElasticTok ([2410.08368](https://arxiv.org/abs/2410.08368)), KARL ([2507.07995](https://arxiv.org/abs/2507.07995)), CAT ([2501.03120](https://arxiv.org/abs/2501.03120)) | Adaptive token count: nested dropout (FlexTok, ElasticTok), recurrent allocation (ALIT), learned halting (KARL), caption-based resolution (CAT). FlexTok and KARL are grid-free 1D; ElasticTok and CAT are grid-based | FlexTok: AR. CAT: DiT. The others train no generator | None | The **tokenizer's** length adapts, by reconstruction thresholds, search, halting or captions. Generation is not adaptive, except CAT, which sets its size from a caption |
| LARP ([2410.21264](https://arxiv.org/abs/2410.21264), video) | Holistic 1D tokens. A 21.7M AR prior is trained jointly: L = L_rec + 0.06·L_prior. The prior reads de-quantized latents, so gradients reach the encoder; cosine logits reach the codebook | AR | None | None |
| EOSTok ([2605.00503](https://arxiv.org/abs/2605.00503), images) | Next-token loss into the tokenizer through a straight-through soft assignment. **Shows collapse**: codebook use falls from 99.8% to 51.8% and gFID worsens from 3.82 to 8.01. Fixed by APR: decode the AR model's predicted tokens and reconstruct | AR | None | None |
| Token-Critic ([2209.04439](https://arxiv.org/abs/2209.04439)), ReMDM ([2503.00307](https://arxiv.org/abs/2503.00307)) | Single scale | Masked generation | Token-Critic: a separate critic trained on-policy picks tokens to resample. ReMDM: a sampler-only remasking schedule | Fixed step counts |
| REPA-E ([2504.10483](https://arxiv.org/abs/2504.10483)), GigaTok ([2504.08736](https://arxiv.org/abs/2504.08736)) | REPA-E: end-to-end continuous VAE + diffusion; the diffusion loss must be stop-gradiented or latents collapse (variance 17 → 0.02 (S)). GigaTok: AR probing is only an evaluation; semantic regularization plus an entropy loss | Diffusion / AR | None | None |

## What A-NCM adds, stated narrowly
1. **A progressive, grid-free discrete concept hierarchy for video.**
   - It is learned from patch features trained from scratch, not from a pretrained VAE latent.
   - Each level's concepts are computed from the video and the *quantized* coarser concepts.
   - Its predictive term is the **code length under NCM's own level-parallel factorization**. That makes the tokenizer objective an
     explicit rate–distortion trade-off for the generator that will be trained on it, with a stated gradient path, leakage tests and
     collapse guards.
   - *Differs from:* VideoFlexTok (continuous VAE input, flow decoder, no trained predictive term); LARP and EOSTok (flat sequences,
     next-token prior); NCM (grid residual, no predictive term).
2. **A level-parallel generator that both advances and revises whole levels with fine→coarse attention**, trained on uniform,
   counterfactual (alternative simulated future) and on-policy corruption. The same network gives post-commitment consistency scores.
   - *Differs from:* Infinity and VideoAR (corruption only at training time, no revision at inference); Token-Critic and ReMDM
     (single scale, separate critic or a sampler heuristic).
3. **Learned computation allocation over {advance, revise level k, allocate concepts, stop}**, tested against compute-matched fixed
   schedules, blind revision and best-of-N by likelihood, on a simulator with exact physical ground truth and a known distribution of
   valid futures.

**Not ours, not to be claimed:**
- coarse-to-fine discrete video generation;
- grid-free coarse-to-fine tokenizers;
- predictive or prior-aware tokenizer training as such;
- training-time self-correction by corruption;
- remasking samplers;
- adaptive token counts in tokenizers.

**Before any novelty claim in a paper:**
- Read in full the NCM appendices (C, F, I), VideoFlexTok §3.4–§4.3 and appendices, and the LARP ablation table.
- Search for next-scale models that revise coarser scales at inference. The reader found none, but it had no search tool for that
  question.

# What four papers measured about the attention bottleneck

2026-12-20. Read from the full texts. Lines marked *(my calculation)* are not in the papers.

| | model, hardware | measured bottleneck | reported gain |
|---|---|---|---|
| [SVG](https://arxiv.org/abs/2502.01776), ICML 2025 | CogVideoX, HunyuanVideo, Wan 2.1; H100, FlashAttention-2 | attention is 51% of the time at 17k tokens, 73% at 45k, over 80% at 120k (different models) | whole run 2.28x, 2.33x, 1.51x (Wan) |
| [VSA](https://arxiv.org/abs/2505.13389), NeurIPS 2025 | Wan 2.1 1.3B retrained; H100, FlashAttention-3 | latent 16x28x52 (23,296 tokens): 31 s with full attention, 18 s with VSA | attention about 6x, whole run 1.7x |
| [DSA](https://proceedings.iclr.cc/paper_files/paper/2026/hash/c3728248f3c627d1f16ca5726cdf83f5-Abstract-Conference.html), ICLR 2026 | Wan 2.1 1.3B and 14B, HunyuanVideo; 1 to 8 H100, FlashAttention-2 | 720p, 5 s: attention / feed-forward / other = **79 / 13 / 8 for Wan 1.3B**, 88 / 8 / 4 for 14B, 86 / 9 / 5 for Hunyuan | 7.43x and 10.79x on 8 GPUs (1.3B, 14B) |
| [Google](https://developers.googleblog.com/accelerating-spatio-temporal-attention-for-video-diffusion-on-tpus/), 30 Sept 2026 (developer blog, not peer-reviewed) | an unnamed 40-head model; 8 TPU v6e | self-attention share of one block: 55.5% at 76k tokens, 72.5% at 171k, 88.2% at 302k | whole denoising 1.28x, 1.49x, 1.69x |

## Settings and limitations

**SVG** (no training). Sorts attention heads into spatial and temporal ones by testing 1% of the tokens (about 3% extra time), keeps about 30% of the pairs, reorders temporal tokens.
- The first 25% of steps stay dense. Settings are chosen per model by hand; adaptive sparsity is left for future work.
- Part of the gain is not sparsity: of 2.33x on HunyuanVideo, sparse attention gives 1.81x; the rest comes from FP8 and faster query/key norm (7.4x) and rotary positions (15x).

**VSA** (needs training). Picks 32 cubes of 4x4x4 tokens per query cube, 91% sparse on Wan.
- Fine-tuning used 32 H200 GPUs and 80,000 synthetic videos; the kernel is written for recent GPUs.
- Fixed cube size; best sparsity is open. The same mask in PyTorch's FlexAttention gives only 2x, not 7x.

**DSA** (no training). SVG's patterns spread over several GPUs.
- Scales below linear for Wan 1.3B. Many kernel launches cost time; a fused kernel is future work. Using only spatial heads was fastest (175 s against 180 s), with little quality loss reported.
- States "302k tokens" for 720p. That is the latent before patching; the transformer sees 75,600 (21 x 45 x 80), as Google's table confirms.

**Google** (no training). SVG on TPUs.
- Skipping empty tiles while masking inside every visited tile was 22% *slower* than dense attention, with 61% of the pairs removed. Aligning the mask with the tiles gave 2.40x.
- Similarity to the dense video is low: 24 to 26.5 dB. One prompt and seed. Kernel times use synthetic inputs.

## Research gaps

1. **The attention share is not one number.** At about 76k tokens it is 79 to 88% (DSA, one H100) or 55.5% (Google, eight TPUs). Model, chip, kernel and definition all differ, and DSA does not say whether projections and text attention are included.
2. **None of the four follows one model on one device from short to long videos**, with every part and the decoder shown. SVG's trend uses three different models; Google varies only resolution and shows only self-attention.
3. **Real gains are far below what the share allows** *(my calculation)*. If attention is 79% and 75% of the pairs go, Wan 1.3B could run 2.45x faster; DSA's own single-GPU figure for SVG is 1.29x. For 14B: 2.94x against 1.55x. Keeping some steps dense may explain part of it; none of the papers accounts for the rest.
4. **What limits the model after attention is fixed** is hardly studied. VSA reports attention falling to 20%; SVG's faster norm and position kernels show that small operations already matter.
5. **Older 16-bit-only GPUs are untested.** All results use H100-class GPUs or TPUs.

**What this experiment addresses:** gaps 1, 2 and 5, for one model. VSA's times also give a second check *(my calculation)*: 31 to 18 s with 6x faster attention means attention took about 50% of the run at 23,296 tokens on an H100.

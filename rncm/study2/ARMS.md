# Study 2 arms: every difference, quantified (prereg/S2.md §4.1)

Written with the code (`tok2.py`, `train_tok2.py`, `train_gen2.py`) **before any Study 2 training**. Numbers measured on
the TITAN RTX with untrained weights: `results/s2/profile.json` (isolated step time, latency, peak memory) and
`results/s2/flops_arms.json` (FLOPs, `torch.utils.flop_counter`, matmul/conv only).

## 1. What every arm shares

- **Data.** Tokenizers: Study 1's stream `Source(10_000)` with torch seed 0, 25,000 steps of 16 videos (400k). This is the
  same sequence of videos that Study 1's A and B saw. Generators: stream `Source(40_000)` with torch seed 40, 7,500 steps of 32
  (240k), cosine schedule ending at 240k. Every 240k generator has the same initialization, videos and mask draws; only the
  codes (the tokenizer) differ.
- **Optimization.** As in Study 1: AdamW 4e-4, cosine with 2% warm-up, grad clip 1, fp16 autocast with GradScaler. Learned-query
  arms have a 1,000-step continuous warm-up before quantization.
- **Interface.** 340 tokens in groups of 4 / 16 / 64 / 256, 1,024 codes per group, a 64-channel context latent of 5 × 8 × 8,
  and the same conv encoder / decoder backbone (ncm_mac). The generator is AOGen (12.63M) with Study 1's masks.
- **Not shared.** Tokenizer *weight initialization* follows from torch seed 0 and the architecture, so it differs between
  arms wherever the architectures differ. Tokenizer-seed noise is not measured in this stage (prereg §1.1).

## 2. Measured size and cost

| arm | params | Δ vs parent | train FLOPs / step (b16) | isolated step time | train peak memory | encode / decode GF per video | decode latency b256 |
|---|---|---|---|---|---|---|---|
| A | 5,180,545 | — | 805 GF | 0.122 s | 1.50 GB | 7.45 / 10.09 | 0.68 s |
| B | 7,424,673 | — | 982 GF | 0.145 s | 1.84 GB | 8.31 / 11.94 | 0.71 s |
| B_flat | 7,424,673 | 0 | 982 GF | 0.146 s | 1.84 GB | 8.31 / 11.94 | 0.73 s |
| A_att | 7,420,241 | +2.24M vs A; −0.06% vs B | 1,018 GF (+27% vs A, +4% vs B) | 0.156 s | 2.30 GB | 9.57 / 12.21 | 0.80 s |
| A_T | 5,205,585 | +25k (+0.5%) | 795 GF (−1%) | 0.141 s | 1.50 GB | 7.13 / 9.77 | 0.79 s |
| A_ovr | 5,197,249 | +17k (+0.3%) | 833 GF (+4%) | 0.118 s | 1.67 GB | 6.89 / 10.11 | 0.68 s |
| B_res | 7,424,673 | 0 | 1,305 GF (+33%) | 0.197 s (+36%) | 2.50 GB | 17.2 / 17.9 | 0.81 s |

**Cost differences are not compensated.** Every arm trains for the same number of steps on the same videos. B_res's extra 33%
FLOPs favour B_res; A_att's +27% over A favour A_att. Where such an arm loses, the extra compute strengthens the
conclusion; where it wins, compute is a named alternative explanation.

## 3. Differences arm by arm

### B_flat (from B): "is hierarchical organization needed?"
- **Named difference.** Full self-attention among the 340 queries instead of the block-causal mask. No nested dropout: the
  decoder always sees all 340 tokens.
- **Unchanged.** The query initialization (content pooled onto A's four grids plus a Fourier position), one codebook per group
  of 4 / 16 / 64 / 256, the decoder, the parameters and the FLOPs.
- **Consequences to keep in mind.**
  - The groups remain a *partition* of the tokens with a scale-structured initialization, so some multi-scale prior survives.
  - The forward sampler still fills group 0, then 1, 2, 3. For B_flat this order carries no designed meaning.
  - Decoding a prefix (groups ≤ 2, the 84-token readout) was never trained, so B_flat's prefix numbers are reported but not
    interpreted.
- **1,500-step check** (smoke): full PSNR 20.4 dB vs B's 19.5 dB. Coarse-group usage is lower (65 / 304 / 682 / 962 vs
  207 / 715 / 960 / 1,011).

### B_fine (generator only, from B_ref240): "is coarse generation needed?"
- **Training.** G0–G2 are always hidden (MASK inputs). G3 is masked at a cosine rate, 10% of the visible G3 codes are
  corrupted, and the loss is on masked G3 only.
- **Same as B_ref240.** The sequence length (340 positions), parameters, steps, batch and FLOPs per step.
- **Different from B_ref240.** All training signal goes to G3, versus about a quarter of B_ref240's forward-pattern samples
  (plus the any-order and single-group masks). The mask *family* also differs: MaskGIT-style within G3 only.
- **Sampling.** G3 in the same number of passes as the matched sampler: 4 for fwd1, 8 for fwd2.
- **Decoding.** G0–G2 are set to a fixed per-position modal "null plan" (prereg §4.1). The null-plan cost is measured.
  B_ref240's samples are also decoded with the null plan (control "B_ref240-null").

### A_att (from A): parameter-matched residual baseline
- **Named difference.** A transformer over the 640 latent positions (2 self-attention + MLP blocks, width 212, 4 heads,
  Fourier positions), applied after the conv encoder and before quantization. A second identical transformer runs after
  dequantization and before the conv decoder. Both are zero-initialized residuals, so they start as A.
- **Not like B.**
  - It has no learned queries, no cross-attention and no token-level hierarchy change.
  - The context latent the generator receives is A's conv-encoder output; it does *not* pass through the encoder
    transformer (the transformer is built for the 10-frame future grid).

### A_T (from A): the temporal handicap
- **Named difference.**
  - The latent is mapped from 10 to 4 frames by a learned 4 × 10 matrix, initialized to area pooling, after a zero-initialized
    temporal residual conv.
  - Before the decoder, it is mapped back from 4 to 10 frames by a learned 10 × 4 matrix, initialized to linear interpolation,
    followed by a temporal conv.
- **Effect on the quantizer.** The residual quantizer works on the (4, 8, 8) latent, so its finest level is exactly the
  latent grid and no residual detail is lost to interpolation inside the quantizer. The 10 ↔ 4 maps are learned instead of
  fixed.
- **Unchanged.** The levels, codebooks, stochastic depth and the context encoder (frames 0–4) are as in A.

### A_ovr (from A): override composition on fixed grids
- **Named difference.** Level g quantizes the area-pooled *full* latent Down_g(z), with no residual. The decoder input is a
  1×1×1 conv fusion of the four upsampled level maps (Φ_g(up(e_g))) instead of their sum.
- **Further differences that come with the switch.**
  - **Levels are encoded independently.** Each level is a separate description of the latent, not conditioned on the coarser
    levels (B's levels are conditioned through block-causal attention).
  - **Per-level standalone loss.** MSE(Φ_g(up(e_g)), sg[z]) for each level (the analogue of A's cumulative loss), so each map
    on its own approximates z.
  - **Straight-through per level.** The encoder gets gradients through every level's pooled latent.
  - **Nested dropout.** Levels > g are replaced by learned per-level [DROP] maps (p = 0.5, g uniform in {0, 1, 2}),
    matching B's nested dropout. A truncates a cumulative sum instead.
  - **Fusion conv.** 16.4k parameters, initialized to the mean of the four maps.
- **Unchanged.** A's grids, so A_ovr keeps A's temporal handicap at the finest level. Also A's codebook machinery (EMA,
  dead-code restart, Euclidean distance) and the conv backbone.

### B_res (from B): residual composition with learned queries
- **Named difference.** Levels are encoded in sequence.
  - Level g's queries cross-attend the *residual* memory feat(h − sg[Σ_{h'<g} d_{h'}]) + pos, where d_g is level g's decoded
    latent contribution.
  - The conv decoder reads Σ_kept d_g. Nested dropout truncates this sum.
- **Further differences that come with the switch.**
  - **Self-attention within a level only.** B's block-causal attention to coarser queries is replaced by the residual memory
    as the route by which the coarser levels condition the finer ones.
  - **Content initialization.** Each level's queries pool the residual, not the full latent.
  - **Decoder transformer once per level.** Its memory is that level's tokens, so it runs 4 times per decode (B: once over
    all tokens). This is +33% training FLOPs and +36% step time.
  - **No [DROP] embedding.** A dropped level contributes nothing to the sum.
- **Unchanged.** Every parameter tensor of B (no new parameters), the cosine group VQ, the warm-up and the conv backbone.
- **1,500-step check:** full PSNR 19.6 dB vs B's 19.5 dB; usage 180 / 460 / 765 / 1,001.

### B_ctxA (generator only, from B_ref240): the context encoder
B's codes as targets. The generator's context latent comes from A's frozen conv encoder (Study 1 `tok_A`) instead of B's.
Shapes, generator and recipe are identical.

### References A_ref240, B_ref240 (and B_ref240 seed 41)
Study 1's tokenizers with new 240k-schedule generators. All screens compare like with like at 240k; Study 1's 480k
generators are used only by D1, H9, CI_fine and H6.

## 4. What the 2×2 does and does not isolate

{A, A_ovr, B_res, B} crosses **composition** (residual / override) with **aggregation** (fixed grids / learned queries).
Neither switch is a pure change of composition:
- **A → A_ovr** also changes how levels are fused (concatenation + 1×1 conv), adds per-level losses, makes the levels
  independent descriptions, and swaps stochastic depth for nested dropout.
- **B → B_res** also removes cross-level self-attention, changes the query initialization and runs the decoder transformer
  per level (+33% FLOPs).

The report therefore speaks of the "composition switch as implemented", lists these differences beside every 2×2 result,
and does not claim a clean isolation of composition.

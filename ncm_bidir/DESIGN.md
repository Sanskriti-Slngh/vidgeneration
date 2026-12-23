# NCM with bidirectional refinement between learned scales: review of the original code and proposed change

2026-12-22. Read-only review of `vidgeneration/ncm_mac` (the Mac folder `~/experiments/ncm`). Nothing was trained or run on the GPU.
The only thing executed was a CPU check that every checkpoint loads; all keys matched. The hand-defined concept experiments (`ncm_revisable/`) are paused.

## Part 1. The original architecture

### 1.1 Data and setup
- **Benchmark:** Stochastic Moving MNIST. Frames are 64×64 with two digits, and a digit gets a random new velocity at each wall. The model sees 5 context frames and predicts 10.
- **Two stages:** a frozen tokenizer (`src/tokenizer.py`), then a generator trained on its codes (`src/generators.py`, `src/train_gen.py`).
- **Context:** the 5 context frames are *not* quantized. They go into the generator as continuous encoder latents.

### 1.2 How the tokenizer creates concepts at each scale (`MultiscaleResidualVQ3D`)
1. **Continuous latent.** A per-frame conv encoder, with one temporal residual conv, maps the 10 target frames to a latent z of shape (B, 64, T=10, H=8, W=8). It is GroupNorm-normalised.
2. **Residual quantization, coarse to fine.** Start with residual r = z and reconstruction ẑ = 0. For level k = 0…7:
   - take the area-average of r down to level k's grid (t_k, h_k, w_k);
   - find the nearest entry in level k's own 1024×64 codebook (EMA-updated, no gradients);
   - linearly upsample those code vectors back to (10, 8, 8);
   - blend them through Phi_k, a 3×3×3 conv mixed 50/50 with the identity;
   - add the result to ẑ and subtract it from r.
3. **What a concept is.** A "concept" at level k is a codebook index. It names **what is still missing from the coarser levels' reconstruction**, averaged over one cell of level k's grid. Level 0 is one vector for the whole clip (all 10 frames, whole frame). Each further level describes a correction to the sum of the levels before it.
4. **Nested dropout.** With probability 0.5, the decoder is trained on ẑ cut off after a random level, so any prefix of levels decodes to a plausible coarse video.

Main tokenizer, `runs/tok_joint`: the `joint` schedule, which coarsens time and space together.

| level | grid (t, h, w) | codes | codebook entries in use | PSNR when decoded up to this level |
|---|---|---|---|---|
| 0 | 1×1×1 | 1 | 58 | 14.1 |
| 1 | 2×2×2 | 8 | 587 | 15.5 |
| 2 | 3×3×3 | 27 | 893 | 16.5 |
| 3 | 4×4×4 | 64 | 1020 | 18.3 |
| 4 | 5×5×5 | 125 | 1024 | 20.1 |
| 5 | 6×6×6 | 216 | 1024 | 21.6 |
| 6 | 8×7×7 | 392 | 1024 | 22.6 |
| 7 | 10×8×8 | 640 | 1024 | 25.8 |
| total | | **1,473** | | test FVD 19.2 (floor 10.2) |

What the levels hold, from linear probes in `concept_study/RESULTS.md` Q1:

| codes so far | position R² | velocity R² | identity recall |
|---|---|---|---|
| 9 (levels 0–1) | 0.91 | 0.57 | 0.42 |
| 36 (levels 0–2) | 0.94 | 0.70 | 0.49 |
| 225 (levels 0–4) | 0.94 | 0.78 | 0.55 |

So motion and position are nearly fixed by about 36 codes, and stroke detail comes last.

Other tokenizers:
- `tok_space`: every level keeps all 10 frames (2,040 codes).
- `tok_single`: one level of 10×8×8 (640 codes), used for MaskGIT.

### 1.3 How the decoder combines scales
The scales are **summed in latent space**: ẑ = Σ_k Phi_k(Up(codebook_k[codes_k])). This is a single (64, 10, 8, 8) tensor. A per-frame conv decoder with one temporal conv turns ẑ into 64×64 frames.

There is no per-scale decoder and no cross-scale attention in the tokenizer. Generation can also pass "soft" vectors instead of codes: probability-weighted codebook averages, which go through the same Phi_k and are summed the same way.

### 1.4 How the current NCM predicts successive scales (`NCMGenerator`, `runs/gen_ncm_10k`)
**Backbone:** a transformer with 6 layers, width 256, 4 heads and qk-norm, 6.89M parameters.

**Tokens:**
- **Prefix:** 320 continuous context tokens (5×8×8, projected from 64 to 256 dimensions).
- **Level 0:** one learned query.
- **Level k ≥ 1:** n_k tokens. Each token's input is `Linear(area_down(ẑ^(k−1), grid_k))` plus a level embedding plus a 3D Fourier position. Here ẑ^(k−1) is the cumulative reconstruction of levels 0…k−1, area-resized to level k's grid.

**Attention: block-diagonal.** Every level attends to the prefix and to its own tokens only. **No token ever attends to another level's tokens.** Coarser levels reach level k only through the reconstruction in its input. A block-causal (VAR-style) variant exists in the code (`--model var`), but no checkpoint was trained.

**Training:**
- all 8 levels in one pass, with teacher forcing (1,793 tokens);
- loss: cross-entropy per level, weighted by n_k^0.5;
- corruption: per sample, rate ρ ~ U(0,1), uniformly random replacement codes at levels 1–6 of the input.

**Generation: 8 forward passes**, one per level.
- The prefix keys and values are cached once.
- Pass k sees the prefix and n_k tokens, and samples all n_k codes in parallel.
- After pass k, ẑ += Phi_k(Up(codes_k)).
- Best decoding: levels 0–2 drawn at T = 1, the rest as soft decisions. Test FVD 66, 8.2 ms per video on the M5 (MaskGIT needs 32 steps and 86 ms for 69).

### 1.5 Are earlier concepts frozen? Yes, in three separate ways
1. **Sampling loop.** `generate()` appends `codes[k]` and adds its contribution to ẑ. Nothing ever rewrites an earlier level.
2. **Attention.** Block-diagonal, so there is no path from level j > k back to level k, even during training. Level k is also trained only to predict its own codes from coarser input. Nothing is trained to re-predict a coarser level.
3. **Tokenizer.** It is residual: level k's code is defined relative to levels 0…k−1. So if a coarse code changes, the finer codes already chosen no longer mean the right thing. Any revision has to re-derive the levels below the one it changes, or revise them jointly.

**What the earlier diagnostics say about where revision could help:**
- About 21–35% of NCM's excess fine-level error comes from **its own wrong coarse codes** (Q4). The rest is the difficulty of fine prediction even when the coarse codes are true.
- Half the digits change identity during generation (identity kept: 0.51 against 0.97 for real futures). The trajectory error is 5.5 px against a 1.5 px measurement floor.
- Revising inside a level gained nothing (follow-up 4, `ncm_mask`): codes of one level barely inform each other. Revision *across* levels, from fine to coarse, has never been tried.

### 1.6 What can be reused (all checked to load on this machine)

**Checkpoints**

| checkpoint | role |
|---|---|
| `runs/tok_joint/tok.pt` | main tokenizer, kept frozen |
| `runs/gen_ncm_10k/gen.pt` | main NCM (160k videos); starting point for the change |
| `runs/overfit_ncm/gen.pt` | NCM fitted to 128 videos; overfit sanity check |
| `runs/gen_maskgit/gen.pt` + `runs/tok_single/tok.pt` | MaskGIT baseline |
| `runs/gen_ncm_mask/gen.pt` | in-level refinement baseline (72k videos) |
| `runs/gen_ncm`, `gen_ncm_space`, `gen_ncm_ar2` | 72k ablations (with `tok_space` for the space-only one) |

**Code**

| code | role |
|---|---|
| `src/evaluate.py` | FVD over 2,048 videos, SSIM/PSNR best-of-10, `oracle_levels` (true coarse levels given), `max_levels` |
| `src/fvd.py`, `src/pytorch_i3d.py` | FVD; real-video I3D features already cached in `results/real_i3d_*.npy` |
| `src/probe.py`, `concept_study/sim.py` | identity kept, trajectory error. Use the fixed definition of "determined" in `sim.py`, not the one in `probe.py` |
| `src/diversity.py` | spread across samples, and its correlation with the spread of true futures |
| `src/speed.py` | ms per video |
| `src/overfit_check.py` | overfit check |

Results to compare against: `results/metrics.jsonl` and `results/speed.jsonl`.

**Not in the copy, needed before any evaluation:**
- `assets/i3d_rgb_imagenet_k400.pt` (FVD network, 49 MB);
- `assets/probe_nets.pt` (identity and position probes);
- `data/MNIST` (the code calls `download=False`);
- `torchvision`, which isn't installed in the venv here.

The code itself runs on CUDA unchanged: `DEV` picks cuda first.

## Part 2. Proposed minimal change: one learned revision pass

**What stays the same:**
- the tokenizer, codebooks and decoder, all frozen;
- the transformer, its weights (initialised from `gen_ncm_10k`), the per-level output heads, the inputs built from ẑ, the forward passes and the decoding rule.

**What is added:**
1. **A second kind of pass, `revise(0…m)`, on the same network.**
   - It processes the tokens of every level drafted so far, levels 0…m, in one pass (225 tokens for m = 4).
   - Each token of level k gets `Linear(area_down(ẑ_draft, grid_k)) + level_emb[k] + pos_k + rev_emb`. Here ẑ_draft is the **full current draft, including level k itself and all finer drafted levels.** In the forward pass, only coarser levels are visible.
   - **Attention in this pass is full across levels 0…m** (plus the prefix). So coarse tokens can read the fine tokens directly, not only through area-pooling.
   - The existing heads[k] output a new prediction for level k. The revised levels are rebuilt from these, and ẑ is recomputed from scratch.
2. **One new parameter vector, `rev_emb`** (256 numbers), which marks a revision pass. Nothing else is new.

**Generation schedule, fixed in advance: 9 passes instead of 8.**
1. Draft levels 0–4 as now: 5 passes, with levels 0–2 random and the rest soft.
2. Revise levels 0–4 jointly: 1 pass. The output is soft, so it corrects the draft rather than drawing it again; the variety comes from the draft.
3. Generate levels 5–7 from the revised ẑ: 3 passes.

Why m = 4:
- Position, motion and identity have saturated by level 4 (1.2).
- The greedy damage was concentrated at levels 4–5.
- Revising before the two largest levels (392 + 640 codes) means those levels are generated on top of the corrected concept.

Why revise jointly: re-predicting the whole residual stack 0…4 together avoids the inconsistency between residuals described in 1.5.

The extra cost is about one pass. Its sequence (prefix 320 + 225 tokens) is a little longer than the level-4 pass, so I'd expect roughly 10–15% more generation time. That is an estimate, to be measured with `speed.py`.

**Training: a fine-tune of `gen_ncm_10k`, not a new model.**
- **Batches:** each batch is half forward-mode examples (the unchanged NCM loss, so the forward passes don't drift) and half revise-mode examples.
- **Revise-mode target:** the true codes of levels 0–4, from the tokenizer's encoding of the real future.
- **Revise-mode draft:** 50% on-policy drafts, made by a frozen copy of `gen_ncm_10k` with the evaluation decoding (5 passes, no gradients). The other 50% is true codes with the existing uniform corruption, extended to levels 0–4. The on-policy half matches what the pass sees at test time, as the README's "train on NCM's own samples" fix suggests.
- **Blind examples:** 25% of revise examples are "blind". Level k sees only levels ≤ k, in both the input and attention. This trains the control below.
- **Step budget:** to be fixed after a timing profile. My expectation is about 2,500 steps (a quarter of the original run), well under 30 minutes on the TITAN RTX.

**Checks before any generation results, in order. Stop at the first failure.**
1. **Code checks:**
   - with the revision pass switched off, the outputs are bit-identical to `gen_ncm_10k`;
   - a unit test confirms the attention mask in both modes;
   - the blind mode cannot read finer levels (its output doesn't change when finer drafts change).
2. **Overfit:** on `overfit_ncm`'s 128 videos, revising corrupted drafts recovers the true codes.
3. **Forward mode intact:** the per-level validation cross-entropy of the fine-tuned model is within 2% of `gen_ncm_10k`.
4. **Teacher-forced revision:** on held-out on-policy drafts, revision fixes more wrong codes at levels 0–2 than it breaks.

**Comparisons, all on the same test videos:**

| arm | passes | what it isolates |
|---|---|---|
| NCM as is (`gen_ncm_10k`, 3 random + soft) | 8 | baseline |
| **NCM + revision pass** | 9 | the proposal |
| NCM + blind revision pass (same fine-tuned weights) | 9 | an extra pass *without* fine-to-coarse information |
| NCM + re-encoding (no training: re-quantize ẑ_draft with the tokenizer, then continue) | 8 + quantizer | a free, non-learned fine-to-coarse projection |
| true levels 0–4 given (`oracle_levels = 5`) | 3 | how much better coarse concepts could possibly help |
| MaskGIT, 32 steps | 32 | the previous tie |

**What is reported:**
- test FVD (2,048 videos), SSIM/PSNR best-of-10;
- identity kept and trajectory error, on the determined subset, using the fixed `sim.py` definition;
- spread and its correlation with true spread;
- how many coarse codes the revision changes, and of those, how many move to the true code or away from it. This is strict only on determined futures; elsewhere it is descriptive, because a different valid future is not an error;
- passes, ms per video, and the extra training time.

**What this change does not do, on purpose.** Each of these would be a bigger change, to consider only if this one shows a fine-to-coarse benefit:
- iterated revision (several revise passes, or revising after every level);
- a non-residual tokenizer, where changing a coarse code would not invalidate finer ones;
- full attention across all levels in every pass, which turns NCM into a multiscale MaskGIT;
- training the tokenizer jointly with the generator.

**Main risk.** The fine levels are generated *from* the coarse ones, so they may carry little independent evidence about them, and the revision may just echo the draft. In-level revision gained nothing (follow-up 4). The blind-revision and re-encoding arms exist to show whether any gain comes from the fine levels or merely from an extra pass.

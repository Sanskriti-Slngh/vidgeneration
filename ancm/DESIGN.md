# Adaptive Next-Concept Video Modeling (A-NCM): experimental plan

Written 2026-12-23. **Nothing has been trained or launched.** This document is for review before any GPU work. Compute numbers come
from `ancm/budget.py` (CPU only), with output in `ancm/results/budget.json`. Related work: `ancm/LITERATURE.md`.

**Earlier results are preserved.** The frozen-NCM correction line is closed: P1 FAIL, gate V FAIL, and the exploratory diagnostic are
all in `ncm_bidir/`. Every earlier result, checkpoint and failed verdict stays unchanged. This study writes only under `ancm/`.

---------------------------------------------------------------------------------------------------------------------------------
## 0. Summary
- **Hypothesis.** At matched training and inference compute, a video generator becomes more physically consistent and higher in
  quality if:
  - it uses a learned, grid-free, progressive discrete concept hierarchy optimized for prediction;
  - it can advance, revise, extend or stop that hierarchy, with adaptive control.
- **One study, five trained generator arms** (A, A-bc, B, C, D), two seeds each. The tokenizers come from **three tokenizer runs**: A*,
  B, and C, which branches from B.
- **Training cost.** Every generator arm gets the same training FLOPs (80.7 PFLOP) and the same number of optimizer steps (15k). The
  tokenizers get the same FLOPs as each other (82.5 PFLOP).
- **Compute estimate (TITAN RTX):**
  - full study: **21–34 GPU-hours**;
  - one generator seed: 13–21 GPU-hours.
  - The range is between a measured anchor (9.2 TFLOP/s effective) and an optimistic 15 TFLOP/s; see §9.
  - This is far above the earlier 90-minute caps and needs your approval (§12).
- **Stop rules.** Gates stop the study at the first technical or learnability failure (§7). No hyperparameter sweeps. Criteria are fixed
  here, before training.

---------------------------------------------------------------------------------------------------------------------------------
## 1. Hypotheses and planned comparisons
All generator arms train with the same FLOPs and optimizer steps (§8). "Matched inference" means equal generator GFLOP per video,
counted by `budget.py`, with a measured check by FlopCounterMode.

| id | comparison | isolates |
|---|---|---|
| P1 | **B vs A-bc** | the learned grid-free concept tokenizer, with the same generator architecture and compute (tokenizer effect only) |
| P2 | **C vs B** | predictive supervision of the tokenizer. B and C are identical except that the predictor's gradient reaches the tokenizer in C |
| P3 | **D-fwd vs C** | a generator trained to advance and revise, run forward only (training effect, no extra inference) |
| P4 | **D-policy vs D-fixed, D-best-of-N, D-blind**, all at equal inference FLOPs | adaptive revision with cross-scale information, against fixed use of the same compute |
| P5 | **D-policy (at C's inference FLOPs) vs A and vs C (both at matched FLOPs through best-of-N by likelihood)** | the full hypothesis |

Arm A (original NCM) also gives the link to all earlier results.

**Primary endpoints** (test set; §10):
- **energy score** of tracked positions against the true future distribution (stochastic accuracy, a proper scoring rule);
- **illegality** (distance to the nearest physically legal trajectory, px);
- **FVD-2048**.

**Secondary endpoints:**
- identity (probe accuracy and the swap metric);
- motion error before the first random bounce;
- SSIM and PSNR, best and mean of 10;
- diversity (spread, and its correlation with the true spread);
- reconstruction quality;
- inference cost.

---------------------------------------------------------------------------------------------------------------------------------
## 2. What is reused (inspected 2026-12-23)
| component | file | use |
|---|---|---|
| SM-MNIST generator (SVG protocol, random bounces), train stream, fixed val/test sets | `ncm_mac/src/data.py` (`make_batch`, `Stream`, `eval_set`) | unchanged. MNIST is local; the torchvision shim is `ncm_bidir/shim` |
| Simulator state, legal-trajectory graph, true futures | `ncm_mac/src/probe.py` (`Truth`, `_graph`, `legal_distance`), `ncm_mac/src/diversity.py` (`true_futures`), `ncm_bidir/simdata.py` (`candidate_videos`) | physics metrics; alternative futures for training D; RL rewards |
| Tracker, identity probe, scoring | `ncm_mac/src/probe.py` (`locate`, `track`, `identity`, `score`); swap metric `ncm_bidir/eval_bidir_v2.py` | unchanged; probes are already trained |
| FVD (local I3D weights, cached real features), SSIM/PSNR best@k | `ncm_mac/src/fvd.py`, `ncm_mac/src/evaluate.py`, `ncm_mac/cluster_results/real_i3d_*.npy` | unchanged |
| Multiscale residual VQ tokenizer, conv encoder/decoder trunks | `ncm_mac/src/tokenizer.py` | arm A (retrained as A*, same recipe); conv trunks reused (narrower) as the new tokenizer's patch encoder and pixel decoder |
| NCM generator (block-diagonal, corruption, α-weighting, soft decisions), transformer blocks, segmented attention | `ncm_mac/src/generators.py`, `ncm_mac/src/common.py` | arm A unchanged; blocks and segmented attention reused in every new model |
| Training loop, decoding grid, speed and FLOP measurement | `ncm_mac/src/train_gen.py`, `speed.py`, `flops.py` | adapted |
| GPU ledger, heartbeat markers, external `timeout -s KILL`, deadline checks | `ncm_bidir/util.py`, `ncm_bidir/ad_run.py` | the same discipline for every job |

**Not reused:**
- the `ncm_bidir` correctors and value networks (closed line);
- the `ncm_revisable` design (a different world, never built);
- any pretrained VAE or external feature network.

---------------------------------------------------------------------------------------------------------------------------------
## 3. Data and shapes
- **Clips:** 15 frames of 64×64 in [0,1], two MNIST digits, integer velocities in [−4, 4], random new velocity at each wall bounce.
  Frames 0–4 are context (`x_ctx`, B×5×64×64) and frames 5–14 are the target (`x`, B×10×64×64).
- **Training data:** a fresh stream from MNIST train digits.
- **Evaluation:** fixed val (seed 1234, 1,024 contexts) and test (seed 4321, 2,048 contexts), with test-digit glyphs.
- **Generator training sets:** fixed by seed (480k clips for the two-stream arms; the other arms draw more clips from the same seeded
  stream), so tokenizer codes can be cached once and shared across seeds and arms.
- **Concept budget:** 8 levels with n = (1, 8, 27, 64, 125, 216, 392, 640), 1,473 concepts in all. These are the same counts as NCM's
  `joint` schedule, so sequence lengths, number of passes and bit budget match.
  - Arm A: VQ with 1,024 codes per level = 14,730 bits.
  - New tokenizers: FSQ with 1,000 codes per level = 14,681 bits (−0.3%).

---------------------------------------------------------------------------------------------------------------------------------
## 4. Concept tokenizer (arms B, C, D)
Concepts are not tied to grid cells. They are learned slot queries that read patch features and the already-quantized coarser
concepts. No level is told what to encode.

### 4.1 Encoder
1. **Patch features.**
   - Per-frame conv trunk (channels 32→64→128→128, three stride-2 stages, ResBlocks; `tokenizer.Encoder` with
     `ch=(32,64,128,128)`), then a temporal residual conv and a 1×1 conv to D_t = 192.
   - Output: F_tgt ∈ ℝ^{B×640×192} (10 frames × 8×8 patches; one patch = 8×8 pixels) and F_ctx ∈ ℝ^{B×320×192} (5 context frames,
     used by the predictor and the generators).
   - A 3D Fourier position embedding is added (`common.FourierPos`).
2. **Concept transformer.**
   - 3 layers, width 192, 4 heads, qk-RMSNorm, pre-LN (`common.Block`).
   - It runs **level by level** (K = 8 sequential passes, KV-cached). Pass k processes two groups of new tokens:
     - the embeddings ê_{k−1} of the *quantized* level k−1 (n_{k−1}×192);
     - the learned slot queries s_k (n_k×192), plus a level embedding.
3. **Attention mask** (True = may attend):
   - patch ↔ patch (bidirectional);
   - ê_j → patches + ê_{≤j};
   - s_k → patches + ê_{<k} + s_k.
   - Patches never attend to concepts. Concepts never attend to the continuous (unquantized) states of other levels: only quantized
     information passes between levels.
4. **Quantization (FSQ, Mentzer et al.), per level k:**
   - u_k = W_in,k · h(s_k) ∈ ℝ^{n_k×4}.
   - ẑ_k = round(b(u_k)) with b(u) = tanh(u)·(L−1)/2 (with the standard half-step offset for even L) and L = (8, 5, 5, 5).
   - Index = mixed-radix code in [0, 1000).
   - Straight-through gradient: ẑ = b(u) + sg(round(b(u)) − b(u)).
   - Dequantized concept: ê_k = W_out,k · (ẑ_k / ((L−1)/2)) + slot_emb_k + level_emb_k ∈ ℝ^{n_k×192}.
   - FSQ has no codebook or commitment loss and no dead codes by construction, which matters once a predictive term pushes on the
     codes.
5. **Two kinds of nested dropout:**
   - **Level cutoff.** With p = 0.5 the decoder sees levels ≤ k for k ~ U{1..7}; otherwise all 8 (as NCM and `tok_joint`).
   - **Within-level allocation.** With p = 0.3 per level (levels 1–7), keep a prefix of m_k slots with m_k/n_k ∈ {1/4, 1/2, 3/4}
     (rounded up; level 1 in chunks of 2). This gives every level a coarse-to-fine slot order, which the ALLOCATE action needs. The
     encoder always encodes all slots; the decoder masks the dropped ones.

### 4.2 Decoder
- **Transformer:** 3 layers, width 192, over [640 patch queries (learned 3D position embeddings); kept concepts ê].
- **Mask:** patch queries → all queries and kept concepts; concepts → kept concepts.
- **Output:** patch outputs (B×640×192) are reshaped to B×192×10×8×8 and decoded by the conv trunk (`tokenizer.Decoder`,
  `ch=(128,128,64,32)`) to pixel logits (B×10×64×64).
- **Soft input.** The decoder also accepts expected concept vectors Σ_j p_j ê(j), for NCM-style soft decisions.

### 4.3 Objectives
For one clip:

L_tok = **10·BCE(D(ê_{≤K}), x)** + **10·BCE(D(ê_{≤k}, m), x)** + **λ_ent·L_ent** + [C only: **λ_pred·L_pred + λ_apr·L_apr**]

1. **Reconstruction:** pixel BCE with logits, weight 10, the same as `tok_joint` (`recon_w = 10`).
2. **Progressive reconstruction:** the same loss at the sampled cutoff k and allocation m (§4.1, item 5). This makes every prefix
   decodable and orders information coarse to fine.
3. **Quantization:** FSQ (straight-through). λ_ent·L_ent is a per-level batch entropy term (MAGVIT-v2 / GigaTok form):
   L_ent = E_i[H(q_i)] − H(E_i[q_i]), where q_i = softmax(−‖b(u_i) − g_j‖²/τ_q) over the 1,000 FSQ grid points g_j, τ_q = 0.5,
   λ_ent = 0.01. It keeps codes used and assignments confident.
4. **Predictive objective (rate under NCM's factorization):**
   - A predictor P_ψ (2 layers, width 192, two-stream, the same factorization and masks as the B/C generator in §5.2) reads F_ctx and
     the dequantized coarser concepts, and predicts all levels in one pass:

     L_pred = Σ_k w_k · (1/n_k) Σ_i −log P_ψ(c_k^i | ê_{<k}, F_ctx), with w_k ∝ n_k^{1−α}, α = 0.5 (NCM's weighting).
   - Σ_k L_k (unweighted) is the code length, in nats, of the whole code given the context.
   - **APR** (from EOSTok): L_apr = BCE(D(ẽ), x), where ẽ_k = Σ_j P_ψ(j | ê_{<k}, F_ctx) ê_k(j). This decodes the predictor's
     teacher-forced level predictions.

#### How the predictive objective reaches the tokenizer weights (arm C)
- **(a) Input path.** P_ψ reads ê_{<k} and F_ctx. In the forward pass these are the exact quantized values, so no extra information
  flows; gradients flow by straight-through into W_out, W_in, the concept transformer and the conv patch encoder. Effect: coarser
  concepts become more *informative about* finer ones and the context features more predictive.
- **(b) Target path.** The CE target c_k^i is discrete. The tokenizer receives gradient through a straight-through soft target
  y = onehot(c) + q − sg(q) (q as in L_ent). So ∂L/∂u = −Σ_j (∂q_j/∂u) log P_ψ(j). Effect: the encoder output moves toward grid
  points that the predictor finds likely, which makes the code *more predictable*.
- **(c) APR path.** Gradient reaches the decoder (which must render predicted concepts) and, through P_ψ's inputs, path (a).
- **The predictor P_ψ itself** is trained on L_pred in **both** B and C, with learning-rate multiplier 10 (LARP uses 50). Only the
  routing differs:
  - **in B**, ê, F_ctx and the soft targets enter P_ψ through `sg()`, and APR's decoder gradient is stopped. B's tokenizer therefore
    sees only reconstruction, progressive reconstruction and entropy, and B and C have identical compute;
  - **in C**, all three paths are open.
- B's predictor loss is also the diagnostic of how predictable B's codes are.

#### Why there is no future leakage
1. The predictor sees target-frame content **only through the quantized coarser codes**, i.e. exactly what the generator will have
   generated at that point.
2. The context prefix is computed from frames 0–4 only.
3. Mask property: the query stream of level k attends to code levels < k only. Tested exactly on CPU (L1–L3 below).
4. There is no BatchNorm anywhere, so batch coupling cannot leak. The batch entropy term acts only on encoder outputs, not on
   predictor inputs.
5. The predictor is discarded after tokenizer training. The generator is trained later on frozen codes, and the tokenizer encoder
   never sees future frames at generation time.
6. Moving information between levels cannot reduce the code length for free. By the chain rule, Σ_k L_k is the code length of the
   *whole* code given the context, so the term can only be lowered by making the whole code cheaper to predict from context.

#### Why it should not collapse
- L_pred is a rate term, so the objective is distortion + λ·rate. The trivial minimizers (constant codes, or codes fixed by the
  context) give up the information needed to reconstruct the random future, so the reconstruction terms penalize them.
- **Guards:**
  1. warm start (λ_pred = 0 for the first 30% of steps, the part shared with B), then a linear ramp over 1,000 steps;
  2. λ_pred fixed by rule, not tuned: λ_pred = 0.1 · (mean reconstruction loss) / (mean L_pred) over the last 200 steps of the shared
     30%;
  3. λ_apr = 1;
  4. the entropy term;
  5. APR, which only rewards predictability that still decodes to the true clip (EOSTok's fix for exactly this collapse).
- **Monitored gates** (§7, G-tok).
- **Expected effect (testable, §10.1):** the random content (bounce outcomes) should concentrate in a few coarse concepts, and the
  finer concepts become predictable given the coarse ones. This is the regime where NCM's "sample coarse, soft fine" decoding works
  best.

---------------------------------------------------------------------------------------------------------------------------------
## 5. Generators
Every new generator uses 6 layers at width 256 with 4 heads (the same blocks as NCM), tied code embeddings and output heads, segmented
(block-sparse) attention, and the conditioning prefix Linear(F_ctx) + 3D Fourier position + type embedding.

### 5.1 Arm A: original NCM
- Tokenizer A*: `tok_joint`'s exact recipe, retrained to the same tokenizer FLOPs (§8).
- `NCMGenerator` (block-diagonal; level input = coarser cumulative latent resized to the level grid; corruption; α = 0.5), unchanged.
  6.89M parameters.

### 5.2 Arms A-bc, B, C: the NCM-equivalent generator for ungridded concepts (two-stream)
- **Why it differs from A.** NCM's level input (the coarser reconstruction resized to the level's grid) needs a grid; concepts don't
  have one. The equivalent is to let level k read the codes of levels < k directly, which needs two streams:
  - the **code stream**: c_k embeddings + slot + level embeddings, 1,473 tokens;
  - the **query stream**: slot + level + type embeddings, 1,473 tokens.
- **Sequence:** [prefix 320 | code 1,473 | query 1,473] × 256.
- **Mask:**
  - prefix ↔ prefix;
  - code level j → prefix + code levels ≤ j;
  - query level k → prefix + code levels < k + query level k.
- **Heads and loss.** Head k (tied to E_k) maps query level k to 1,000 logits (1,024 for A-bc). Loss = Σ_k w_k CE, α = 0.5.
- **Corruption.** NCM's conditioning corruption on the code stream: per-sample rate ρ ~ U(0,1), uniform replacement, level 0 skipped,
  clean labels.
- **Inference.** 8 passes with a KV cache. Pass k = query level k, plus code level k−1 appended.
- **Size and cost.** 7.23M parameters (+5% over A). Inference 55.2 GFLOP per video.
- **A-bc** uses tokenizer A*'s grid codes with Fourier grid positions as slot embeddings. It separates the tokenizer effect (P1) from
  the change of generator architecture that ungridded concepts force.

### 5.3 Arm D: revision-capable next-concept transformer
**Tokens and inputs**
- One stream: [prefix 320 | concepts present (≤ 1,473)] × 256.
- Slot input = level embedding + slot embedding + mode embedding (advance or revise) + one of:
  - E_k[c] if the slot is visible;
  - m_k (a learned per-level mask) if it is a target;
  - absent slots are dropped from the sequence.
- 7.23M parameters.

**Two attention modes, one set of weights**
- **advance** (block-causal): level j → prefix + levels ≤ j. It can be KV-cached, so 8 advance passes cost one forward over 1,793
  tokens (29.8 GFLOP per video), about A's 26.5.
- **revise** (full): every present concept → prefix + all present concepts. Coarse levels read the fine levels (fine→coarse). One pass
  over the full hierarchy costs 34.5 GFLOP.

**Outputs**
- Logits for every present slot:
  - **masked slots** get the main loss;
  - **visible but corrupted slots** get a denoising loss at weight 0.25.
- The second output is the **post-commitment consistency score** s_i = p(current code_i | everything else), available for every
  visible concept after every pass at no extra cost. This answers the earlier failure: the NCM's pre-sample confidence did not predict
  errors (AUROC ≤ 0.57).

**Training state sampler** (per example; level weights as NCM)
1. **Advance or allocate, 50%.**
   - Frontier j ~ Cat(w).
   - Levels < j are visible, with NCM uniform corruption at ρ ~ U(0,1), level 0 skipped.
   - On level j, slots [0, a) are visible and [a, b) are targets. a = 0 with p = 0.7 (ADVANCE); otherwise a is an allocation-chunk
     boundary (ALLOCATE). b is the allocation end.
   - Levels > j are absent. Advance mode.
2. **Revise, 50%.**
   - Present levels 0..f−1 with f ~ U{2..8}; target level k ~ U{0..f−1}. A fraction μ ~ U(0.25, 1] of level k's slots is masked;
     the rest are visible.
   - The visible concepts get one corruption source:
     - **uniform** (50%): ρ ~ U(0, 0.5);
     - **counterfactual** (25%): every non-target level is independently, with p = 0.5, replaced by the codes of an *alternative
       valid future* of the same context (`simdata.candidate_videos`), encoded by the frozen tokenizer. These are structured,
       physically plausible errors: the target is the true clip's codes, so the model learns to make level k agree with the evidence
       from the other levels;
     - **on-policy** (25%, after 30% of training): the visible levels are the model's own sampled draft (advance passes, no gradient).
       The target is the codes of the **nearest of 4 simulator futures** that are valid for the context, measured by distance between
       dequantized level-≤2 concepts. Before that point this share is uniform.
   - Revise mode.

**Loss:** Σ_k w_k · [CE on masked slots + 0.25 · CE on corrupted visible slots].

**Inference operations** (each is one generator pass, batched over videos):
- **ADVANCE:** generate the next level, at default full allocation (sampled, or soft as in NCM's decoding).
- **ALLOCATE(Δ):** generate the next 25% of the frontier level's slots.
- **REVISE(k, μ):** remask the fraction μ ∈ {0.25, 1} of level k with the lowest s_i, and resample it given all other present levels.
- **STOP:** decode the present hierarchy. The tokenizer decodes any prefix or allocation.

**Fixed schedules and controls** (same weights):
- **D-fwd:** 8 advance passes.
- **D-fixed(R):** D-fwd, then R revise passes in a fixed order (coarse to fine over the sampled levels, then the soft levels).
- **D-blind(R):** as D-fixed, but each revise pass hides the levels finer than the target. This isolates the fine→coarse information.
- **D-best-of-N:** N D-fwd samples; keep the one with the highest model log-likelihood of its sampled codes.

### 5.4 Adaptive policy (trained only if gates R and H pass, §7)
- **Network:** MLP, 2×128 hidden, about 25k parameters.
- **Input** (no ground truth):
  - per level: allocated fraction, mean and 10th-percentile s_i, mean entropy of the last prediction, times revised;
  - globally: passes used, FLOPs used / budget, frontier level.
- **Actions** (invalid ones masked): ADVANCE, STOP, ALLOCATE, and REVISE(k, μ) for k ∈ 0..7 and μ ∈ {0.25, 1}.
- **Reward** (ground truth enters only here, from the simulator, on training contexts):

  R = −[illegality + min over 8 valid futures of the tracked position error] − 2·(1 − identity) − λ·FLOPs/FLOPs(D-fwd)
  - Constrained PPO: λ is a Lagrange multiplier adapted so that **mean inference FLOPs = 55 GFLOP per video, the inference cost of B
    and C**.
  - A second policy is trained at 2× that budget, for the cost–quality curve only.
- **PPO settings:** 20k episodes; 256 episodes per update; 4 epochs; clip 0.2; GAE λ = 0.95; γ = 1 (terminal reward); entropy bonus
  0.01; at most 24 passes.
- **Selection:** the policy checkpoint with the best validation reward at budget (512 val contexts). The test set is not touched.

---------------------------------------------------------------------------------------------------------------------------------
## 6. Parameters and compute per video (from `budget.py`; 2 FLOPs per multiply-add; training = 3 × forward)

### Parameters
| component | A (original) | new |
|---|---|---|
| tokenizer, deployed | 5.62M | 5.43M: conv encoder 1.17, concept encoder 1.34, concept decoder 1.34, conv decoder 1.18, embeddings 0.41 |
| tokenizer predictor (training only) | none | 2.75M (B and C alike) |
| generator | 6.89M | 7.23M (A-bc, B, C, D) |
| policy | none | 0.025M |

### GFLOP per video
| | GFLOP per video |
|---|---|
| tokenizer training (new: encoder + predictor + 3 decodes, ×3) | 275 (A* recipe: 50.6) |
| tokenizer encoding, target + context (new) | 24.2 |
| concept decode, full | 21.3 (A: 9.5) |
| generator training: A / two-stream / D mixture | 79.9 / 168.2 / 53.3 |
| inference: A, 8 passes | 26.5 (measured) |
| inference: A-bc, B, C, 8 passes | 55.2 |
| inference: D-fwd | 29.8 |
| inference: each D revise pass | 34.5 |

---------------------------------------------------------------------------------------------------------------------------------
## 7. Checks and gates (run in order; any failure stops the study and is reported)
**C0. CPU tests, before any GPU use.**
- **L1:** with the coarser codes held fixed, perturbing the target frames changes neither the predictor's nor the generator's
  level-k logits (exact).
- **L2:** a level-k query or concept never receives continuous state from other levels (gradient-flow test with sg).
- **L3:** the context prefix is invariant to target frames.
- **Implementation equivalence:**
  - segmented and dense masked attention agree to 1e-5;
  - KV-cached and uncached advance passes agree;
  - revise mode with nothing masked is a fixed point of the denoising head on clean codes (sanity check, not an exact equality).
- **FSQ and decoding:** FSQ round trip; decoding works for every cutoff and allocation.
- **FLOPs:** measured FLOPs within 10% of `budget.py`.

**C1. Profile, about 10 GPU minutes.** Seconds per step and peak memory for every job at its planned batch (cap 20 GiB, enforced with
`set_per_process_memory_fraction`). This fixes gradient accumulation and converts FLOPs to hours. If the conservative total exceeds the
approved budget by more than 20%, every arm's videos are scaled down by the same factor. This rule is fixed now.

**C2. Overfit and learnability, about 30 GPU minutes.**
- **Tokenizer** on 512 clips: PSNR ≥ 28 dB within 2k steps.
- **Two-stream generator** on 512 cached clips: mean train CE < 1 nat per code.
- **D** on 512 clips: restores ≥ 90% of corrupted codes of a uniformly corrupted level.

**G-tok, after the tokenizers.** On 1,024 val clips:
- B: full-reconstruction PSNR ≥ A* − 1.0 dB, and rFVD ≤ A* + 10;
- C: PSNR ≥ B − 0.5 dB, and rFVD ≤ B + 5;
- every level's code perplexity ≥ 32 (levels ≥ 2) and ≥ 8 (levels 0–1);
- the progressive PSNR curve increases with the number of levels.

If B fails, the grid-free tokenizer does not work at this size: stop. If only C fails, the predictive term collapsed the codes: report
it, and continue with B's tokenizer as D's tokenizer (pre-specified fallback).

**G-gen, after each generator.**
- Adequacy: the validation loss falls by less than 2% over the last 20% of steps. Otherwise the arm is reported as still improving; it
  is not extended without approval.
- Reproduction: arm A's validation FVD lies within 15 of the earlier NCM (68 on val).

**G-R, revision learnability, before any policy.** On 512 val contexts:
- **R1 (injected):** levels 0–2 are each uniformly corrupted (50%). REVISE(k) with the other levels true must repair at least 0.10 more
  of the corrupted codes (absolute) than D-blind.
- **R2 (natural):** D-fixed(1 sweep) beats D-fwd on the composite reward (95% context-bootstrap interval > 0) and beats D-blind(1 sweep)
  (interval > 0).
- **R3 (diversity):** the energy score is no worse than D-fwd by more than 5%, and the spread is not reduced by more than 20%.
- If R1 passes and R2 fails, revision is learned but not useful on the model's own errors: stop before RL, and report the fixed
  schedules.

**G-H, headroom, before PPO.** On 512 train contexts with 6 fixed schedules under the budget: the per-video hindsight best must beat the
best single fixed schedule by more than twice the seed-to-seed standard error of the reward. Otherwise RL is not justified: report
D-fixed at the budget.

---------------------------------------------------------------------------------------------------------------------------------
## 8. Training protocol (fixed; no sweeps)
**Shared settings**
- AdamW (β 0.9/0.95), cosine decay to 10% after warm-up, gradient clipping 1.0.
- fp16 autocast with GradScaler (TITAN RTX has no bf16). FSQ, softmax, CE and quantizer math in fp32.
- Seeds: generators 1 and 2; tokenizers seed 1 only.

**Tokenizers: 82.5 PFLOP each**
- **A\***: `tok_joint` recipe (batch 16, lr 3e-4, 500-step warm-up, recon_w 10, fine_drop 0.5) for 102k steps (1.63M clips).
  - The existing `tok_joint` saw only 128k clips (6.5 PFLOP), and its val PSNR was still rising at the end: 23.0, 25.1, 25.8 dB at
    steps 3k, 6k, 8k.
  - It is kept as a reference and not used for A.
- **B**: batch 32, lr 3e-4, 9,375 steps (300k clips). Predictor learning rate ×10.
- **C**: branches from B's checkpoint at step 2,812 (30%, before any predictive gradient), then the λ_pred rule (§4.3), with the same
  remaining steps.

**Code caches**
- A* (for A-bc), B and C, each over the seeded 480k-clip training set.
- Context frames are regenerated from seeds.
- C's cache is shared by C and D.

**Generators**
- Equal training FLOPs (80.7 PFLOP) and **equal optimizer steps (15k)**. Batch = clips / steps:

  | arm | batch | clips seen |
  |---|---|---|
  | A | 67 | 1.01M |
  | A-bc, B, C | 32 | 480k |
  | D | 101 | 1.51M |
- lr 4e-4 (the earlier H200 scale runs used it at batch 16), 1,000-step warm-up.
- Gradient accumulation if the profile requires it.
- **Documented imbalance:** D and A see more clips per FLOP. Learning curves are logged against both clips and FLOPs.
- D's on-policy drafts use the current weights without gradient, refreshed every step for the sampled examples.

**Policy**
- PPO as in §5.4, only on gate pass.

**Operations**
- Every job runs under an external `timeout -s KILL`, with heartbeat ledger markers and a resumable checkpoint every 500 steps.
- One job on the GPU at a time from this study. Other users' programs are never touched; wall-clock time will vary with them.
- Everything under `ancm/`; checkpoints in `ancm/runs/` (git-ignored); code, configs, logs and results pushed after every phase.

---------------------------------------------------------------------------------------------------------------------------------
## 9. GPU budget (TITAN RTX, from `ancm/results/budget.json`)
**Throughput used for the conversion**
- Effective throughput is anchored on a measured run: NCM-size generator, batch 16, fp16, 0.151 s per step (`ncm_bidir/results/profile.json`) → **9.2 TFLOP/s**.
- 15 TFLOP/s is the optimistic case for the larger batches here. The real value is fixed by C1.

| job | PFLOP | GPU-hours at 9.2 / 15 TFLOP/s |
|---|---|---|
| tokenizer A* | 82.5 | 2.5 / 1.5 |
| tokenizer B | 82.5 | 2.5 / 1.5 |
| tokenizer C (the 70% after the branch) | 57.8 | 1.75 / 1.1 |
| code caches (A*, B, C) | 26.5 | 0.8 / 0.5 |
| generators: 5 arms × 2 seeds × 80.7 | 807 | 24.4 / 15.0 |
| gates, headroom, PPO | 6.3 | 0.2 / 0.1 |
| evaluation (all arms, seeds, D schedules, val decoding grid) | 33.2 | 1.0 / 0.6 |
| profile, overfit and learnability checks | 16.1 | 0.5 / 0.3 |
| **total** | **1,112** | **33.6 / 20.6** |
| total with one generator seed | 709 | 21.4 / 13.1 |

**Memory** (checked by C1, cap 20 GiB)
- Two-stream at batch 32 over 3,266 tokens: about 8 GiB of activations with segmented attention.
- D at batch 101 needs gradient accumulation of 2.
- The tokenizers fit at batch 32.

---------------------------------------------------------------------------------------------------------------------------------
## 10. Evaluation protocol (test set touched once, after every training and selection choice)
**10.1 Tokenizers (A\*, B, C)**
- PSNR and SSIM, full and per level prefix (the progressive curve); rFVD on 2,048 test clips; code perplexity per level; bits.
- Ridge probes per prefix (position, velocity, identity, unpredictable part of the future), reused from
  `ncm_mac/concept_study/probes.py`. These describe what the levels learned; nothing is assigned by hand.
- B and C's predictor code length per level, i.e. the rate.

**10.2 Generation (every arm and seed)**
- Decoding is chosen on val (1,024) from the same grid for every arm: fully soft; first r ∈ {1, 2, 3, 4} levels sampled and the rest
  soft; T ∈ {1.0, 0.7} on the sampled levels. That is 9 settings, chosen by val FVD as in the earlier study.
- On test:
  - FVD with 2,048 clips (I3D, real features cached; floor 10.2);
  - SSIM and PSNR, best@10 and mean (256 contexts × 10);
  - `probe.score` on 1,024 contexts × 10 samples:
    - illegality;
    - energy score against 8 simulator futures;
    - motion error on the deterministic frames;
    - free and deterministic spread, and spread correlation with the true spread (`diversity.py`);
    - identity;
  - the swap metric;
  - NFE, generator GFLOPs per video (FlopCounterMode), and ms per video (batch 32, median of 5, with the GPU utilization of other
    processes recorded; timings taken while the GPU is shared are flagged).

**10.3 D schedules** at matched FLOPs: D-fwd; D-fixed; D-blind; D-best-of-N; D-policy; and, for P5, A and C best-of-N by likelihood at
D-policy's FLOPs.

**10.4 Statistics and decision rules (fixed now)**
- **Per comparison:** for each primary endpoint, the difference in each seed, plus a pooled context-bootstrap 95% interval (2,000
  resamples).
- **"Better"** requires the same sign in both seeds **and** an interval excluding 0 after Holm correction over the 5 comparisons × 3
  primary endpoints.
- **FVD** additionally needs |Δ| ≥ 10. The earlier study measured seed-to-seed variation of about ±6.
- **The hypothesis is supported** only if P5 is "better" on at least 2 of 3 primary endpoints and worse on none.
- All endpoints are reported for all arms whatever the outcome. Gate failures are reported as results.

---------------------------------------------------------------------------------------------------------------------------------
## 11. Risks and how they would show
1. **The grid-free tokenizer fails to form a progressive hierarchy at 5.4M parameters.** Shows as G-tok (progressive curve, PSNR).
2. **The predictive term collapses codes.** Shows as G-tok (perplexity, rFVD); fallback in §7.
3. **Revision is learned on injected errors but does not help the model's own errors.** This was the lesson of the frozen line. Shows
   as G-R2, with a stop before RL.
4. **Revision cuts diversity.** Shows as G-R3 and the energy score.
5. **The policy cannot read utility from its state features**, as gate V showed before. Shows as G-H and a stop before RL.
6. **Confounds:**
   - A and D see more clips per FLOP than B and C;
   - A-bc and B/C have a different generator architecture from A, which is exactly why A-bc exists;
   - the tokenizers are single runs.
7. **Shared-GPU slowdowns.** Deadlines are enforced and runs resume from checkpoints; FLOP-matching does not depend on wall-clock.
8. **fp16 instability.** GradScaler; a non-finite loss stops the job (technical failure).

## 12. Decisions needed from you
1. **The GPU budget:**
   - full study with 2 generator seeds: 21–34 GPU-hours;
   - 1 seed: 13–21 GPU-hours, but then FVD differences under about 10 cannot be called.
   - The earlier 90-minute cap does not fit this study.
2. **Retraining tok_joint as A\*** at the tokenizers' FLOPs (recommended: the existing one was still improving).
3. **Keeping the A-bc control** (recommended; +3.0 to 4.9 GPU-hours with 2 seeds).
4. **Permission to run the phases unattended** with the gates above, pushing after each phase.

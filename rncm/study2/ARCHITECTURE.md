# Study 2 architecture and mechanisms

**Notation.**
- y: the context, frames 0–4.
- x: the future, frames 5–14.
- E, D: encoder and decoder. Q: the quantizer.
- c = (c⁰, c¹, c², c³): codes of 4 / 16 / 64 / 256 tokens.
- p_θ: the any-order generator (AOGen, unchanged unless stated).
- 𝒱(y): the set of futures the simulator considers valid given y.
- x_{1..K}(y): K samples from 𝒱(y). The simulator can draw these exactly: re-draw the future uniforms with the frame-4 state fixed, as `s1_eval.ceiling_items` already does.

Everything keeps Study 1's interface: 340 tokens, a vocabulary of 1,024 per level, the same generator, and the same data pipeline. Results therefore stay comparable with Study 1.

## 1. Tracks

| track | question | depends on | status |
|---|---|---|---|
| T1 attribution (Phase 2) | which A/B difference produces B's generation gain; does hierarchy itself matter | — | core |
| T2 repairable hierarchy (Phase 3 + 4, contribution C1) | do override hierarchies tolerate coarse errors, and does repair training make the finer level correct them | T1 partly (B_res, A_ovr arms) | core |
| T3 consequence-aligned decoding (Phase 3, contribution C2) | does decoder or representation training on the generator's real errors, with set-valued targets, beat published robustness methods | none (frozen Study 1 codes and generators) | core, cheap |
| T4 controlled upward revision (Phase 4, C3) | does fine → coarse information help when everything else is held equal | none (Study 1 checkpoints) | cheap test, then gated |
| T5 adaptive depth (Phase 5) | measurement only | T1 | deprioritized (AUDIT F9) |
| T6 generalization (Phase 6) | do T1–T3 effects survive interactions, occlusion and appearance change | T1–T3 | gated |

## 2. T1: a configurable tokenizer family for attribution

**Implementation.** One module, `study2/tok2.py`, with flags. Its defaults reproduce Study 1's A or B exactly; a reproduction test asserts that the state-dict keys and the forward outputs match `models.py` when the same weights are loaded.

### 2.1 Factors

| factor | level 0 (as in A) | level 1 (as in B) |
|---|---|---|
| **AGG** encoder aggregation | area-pool onto fixed grids (A_LEVELS) | learned queries (2-layer cross-attention transformer, positional + content init) |
| **DEC** decoder de-aggregation | linear upsample + Φ conv per level | 640 learned position queries attending to the tokens (2-layer transformer) |
| **COMP** composition across levels | additive residual: z ≈ Σ_g up(e(c^g)); level g encodes the residual | override: each level re-describes the latent, causally conditioned on coarser levels; the decoder reads all kept levels jointly |
| **QNT** quantizer | Euclidean EMA VQ | cosine EMA VQ (dc = 32) with 1,000-step continuous warm-up |
| **DROP** level dropout | stochastic depth (truncate the cumulative latent) | nested dropout with a learned [DROP] embedding |
| **TGRID** finest temporal resolution | 4 latent frames (linear interpolation to 10) | unconstrained / full |
| **CTX** generator context encoder | the arm's own encoder | a shared, fixed context encoder |
| **CAP** capacity | as is | parameter- and attention-matched additions |

**How COMP is implemented under each aggregation.**
- **Residual under learned queries (B_res).**
  - Level g's tokens are decoded by the shared decoder transformer into a latent contribution d_g (B, 64, 10, 8, 8).
  - The decoder input is Σ_{h ≤ G} d_h for the kept levels G.
  - The encoder's level-g queries cross-attend to the residual memory r_g = z − sg[Σ_{h<g} d_h], computed sequentially level by level. This is the residual analogue of block-causal attention, similar in spirit to ResTok.
  - Nested dropout truncates the sum.
  - Cost: 4 decoder passes per training step instead of 1, about +25% tokenizer training FLOPs. A compute-matched B control (B trained 25% longer) covers it.
- **Override under fixed grids (A_ovr).**
  - Level g quantizes the area-pooled *full* latent, Down_g(z), not the residual.
  - The decoder input is Conv1×1(concat_g up(e(c^g)) masked by nested dropout), instead of Σ_g up(e(c^g)).
  - The finest level alone is therefore a full description of the latent at its grid, and the coarser levels are available both as a fallback and as a plan.

### 2.2 Arms

Each arm is a single difference from A or B unless marked; costs are in COMPUTE.md.

| arm | = | differs from | by | tests |
|---|---|---|---|---|
| A | Study 1 A | — | — | reference (reuse seed 0) |
| B | Study 1 B | — | — | reference (reuse seed 0) |
| **A_T** | A | A | TGRID: a learned temporal compression 10 → 4 after the encoder and expansion 4 → 10 before the decoder (1-D convs over time, about +0.1 M parameters), so the finest level equals the latent grid (4,8,8) | AUDIT F1: is A handicapped by its temporal grid? |
| **A_ovr** | A | A | COMP = override | 2×2 cell: does override composition help without learned queries? |
| **B_res** | B | B | COMP = residual | 2×2 cell: does the residual hurt within learned queries? |
| **B_flat** | B | B | no block-causal mask and no nested dropout: 340 holistic queries (TiTok / LARP-like) | does *hierarchy* matter, beyond learned queries? |
| B_flex | B | B | token-wise causal mask + nested dropout over k ∈ {1..340} uniform, i.e. FlexTok / VideoFlexTok-style ordering with a deterministic decoder | the strongest published-style learned-query ordering |
| A_att | A | A | CAP: a 2-layer transformer (width 192, the same as B's) over the 640 latent positions after the encoder and before the decoder (about +2.2 M parameters, about +9% FLOPs) | is B's gain extra capacity / attention? |
| B_noND | B | B | DROP off (no nested dropout) | is progressive organization needed for full-budget generation? |
| B_euc | B | B | QNT = Euclidean (warm-up kept) | quantizer; may collapse as in E0, which would be recorded as a technical failure, not as evidence |
| B_ctxA / A_ctxB | generator only | B / A | CTX swapped: the generator for B's codes is conditioned on A's frozen encoder, and vice versa | AUDIT F11 |

**The 2×2 {A, A_ovr, B_res, B}** is the targeted interaction test for H-OVR. A_T and A_att are the strong residual baselines. B_flat and B_flex are the published-style learned-query baselines. B_noND, B_euc and the context swaps are cheap single differences, run only if the screen leaves the attribution open (DECISION_TREE.md).

### 2.3 Measurements for every arm

| group | measurements |
|---|---|
| reconstruction | PSNR at each budget (L0, L0–1, L0–2, all); rFVD; sharpness and motion-energy ratios |
| generation | the same ILL / IDN / DET / COV-over-ceiling / PREC / FVD as Study 1, plus sharpness and motion ratios, at fwd1 and fwd2 and at the 84-token prefix |
| ceiling gap | per-context generator − own reconstruction, as in Study 1 |
| per-level predictability | CE per level |
| effective token use | usage and perplexity per level; influence per level (the A2 substitution test); re-encode stability |
| error tolerance | the A2 natural-vs-random substitution table, scaled up (STAGE S2-3a) |
| systems | measured latency (batch 1, 16, 256) and peak memory for encode, decode and each sampler; training cost from the ledger |

## 3. T3: consequence-aligned decoding (contribution C2)

### 3.1 M1: decoder adaptation on the generator's real errors with set-valued targets

**Setting.** The encoder, quantizer, codebook and generator are all frozen, so the codes and the generator's samples are unchanged. Only the decoder D_φ is trained, initialized from D_0. Because nothing upstream changes, any change in generation metrics comes **from the decoder alone**: this is the cleanest separation of "decoder robustness" from "representation" and "generator".

**Data.**
- For each training context y (fresh simulator draws, MNIST train glyphs), draw a generated code set c̃ ~ p_θ(· | y) with fwd1 (4 passes) and K = 8 valid futures x_{1..8}(y). Generated sets are cached once in shards of 50k samples.
- 5% of the c̃ come from fwd2, to cover the deployed samplers.

**Objective.**

  L(φ) = E_x ‖D_φ(c*(x)) − x‖_BCE  +  λ · E_{y, c̃} min_{j ≤ K} ‖D_φ(c̃) − x_j(y)‖_BCE

- The first term is the anchor: reconstruction from the true codes, as in RobusTok and SAD.
- The second term is the set-valued, winner-take-all target. The nearest valid future is chosen by pixel BCE.
- Gradient: φ only. The min selects an index and is not differentiated.
- λ = 1. Training runs 5,000 steps at batch 16 + 16, AdamW 1e-4.

**Variants, each its own control** (same steps, data and learning rate):

| variant | generated-side input | target | corresponds to |
|---|---|---|---|
| M1-clean | true codes only (λ = 0, twice the anchor batch) | x | **compute control** |
| M1-rand | uniform random codes at the generator's level-wise mismatch rate | x | Study 1 random-corruption robustness |
| M1-nbr | each code replaced by one of its top-δ = 100 codebook neighbours (rate matched) | x | RobusTok main-training perturbation |
| M1-paired | generated c̃ with σ = 0.7 true codes kept | the recorded x | RobusTok post-training |
| M1-unpaired | generated c̃ | MMD between locator-feature statistics of D(c̃) and of real futures (the decoded positions and crops) | SAD-style (DINOv2 is unavailable offline; the frozen locator and glyph crops are the feature space) |
| **M1-set** | generated c̃ | min_j over K valid futures | **ours** |

**Expected failure modes and the checks against them.**
- (a) **Snapping.** The decoder learns to map any code set to a typical valid video and ignores the codes.
  - Check: clean reconstruction PSNR must stay within 0.5 dB of D_0.
  - Check: decoded *distinguishability*, i.e. the mean PSNR between decodes of the true codes of two different valid futures of the same context, must stay within 10% of D_0's.
  - Check: the coupled-edit EFF must not drop by more than 0.05.
- (b) **Over-smoothing / averaging.** The winner-take-all target prevents averaging over futures.
  - Check: the sharpness ratio must not drop by more than 0.05.
- (c) **Penalizing legitimate alternatives.** The set target avoids it.
  - Check: COV/ceiling must not drop by more than 0.03.
- (d) **Overfitting to one generator.** The decoder is generator-specific; SAD reports the same.
  - Check: evaluate the adapted decoder with a *second* generator seed, from STAGE S2-2's replicate.

### 3.2 M3: representation-level consequence training (72-h plan only; gated)

Run only if M1-set beats the M1 controls *and* the T1 attribution says the representation matters.

**Joint training** of tokenizer (E, Q, D) with a light level-parallel prior q_ψ (4 layers, width 256, conditioned on the context latent, one pass per level):

  L = L_rec(D(c*), x) + λ_c · E_{ĉ} min_j ℓ(D(ĉ), x_j) + L_NLL(q_ψ; sg[c*]) + L_commit

**The relaxed sample ĉ.**
- Levels 0–2 are true codes.
- At level 3, a random ρ = 0.3 share of positions is replaced by Gumbel-softmax relaxed samples of q_ψ: ĉ_i = Σ_v softmax((log q_ψ(v | ·) + g_v)/τ) e_v, with τ = 0.5. The logits are stop-gradiented, so the prior cannot learn to "make harmless errors".
- The rest are true codes.

**Gradient flow.**
- The decoder gets gradients from both terms.
- The encoder gets gradients through the straight-through true-code positions and through the context latent that q_ψ conditions on, which is detached (no gradient).
- The codebook is EMA, with no gradient.
- So the representational change comes from which code assignments the encoder makes under the consequence loss.

**Separating representation from decoder.** The *decoder-swap test*:
1. Freeze the resulting encoder and codebook.
2. Train a fresh decoder with **plain reconstruction only**.
3. Train a fresh generator.

If the generation gain persists with the plain decoder, it is representational; if it vanishes, it was the decoder (already covered by M1).

**Controls.**
- An EOSTok-APR-style variant (decode the *expected* teacher-forced prediction Σ_v q_ψ(v) e_v, recorded target).
- A LARP-style variant (prior NLL into the encoder, no decoded term).
- Compute-matched B.

**Failure modes and their gates.**
- Code collapse, as in EOSTok's NTP-only run. Gate: usage ≥ 900 per level and perplexity within 20% of B's.
- Reconstruction loss of more than 1 dB.
- The prior learning to copy. q_ψ has no access to x, so it cannot.

### 3.3 The four explanations, and the control that separates each

| explanation | control |
|---|---|
| 1. the representation improved | decoder-swap test (§3.2); for T1 arms, natural-error substitution with each arm's own decoder *and* with a decoder retrained on plain reconstruction |
| 2. the decoder became robust | M1 variants with frozen codes and generator |
| 3. the generator became more accurate | per-level CE and **consequence-weighted error** (CWE: decoded position error of the substitution of the generator's level codes into true sets, on determined contexts) of the generator on fixed codes; generator long-training arm |
| 4. more training compute | M1-clean; compute-matched B (+25%) for B_res; generator +15% steps for repair training (§4.5) |

## 4. T2 and T4: revisable hierarchical generation

### 4.1 When can revision help? (theory, as a decision rule)

Let p_θ's conditionals define the model, and let the forward sampler produce p_fwd. Then

  KL(p_data ‖ p_fwd) ≲ (model error) + (within-level factorization error, i.e. the conditional total correlation of each level given the coarser levels; Li & Cai; EB-Sampler).

A revision kernel built only from the same model's conditionals can at best move p_fwd towards the model's own joint, if one exists (Goyal et al.). So it can only remove the factorization term.

- **Study 1:** fwd1 = fwd4 on every metric, so the factorization term is already small. Revision of this kind has **no headroom**. This explains H-R's null result better than "upward information does not exist".
- **Headroom exists only with new information:**
  - (a) a learned critic of validity (Token-Critic, GAZER);
  - (b) revision conditionals trained on *outcomes* rather than on data likelihood;
  - (c) evidence the finer draft exposes that the coarse decision did not use.
- **The size of (a) is measurable.** Best-of-N validity selection over N independent samples bounds what any selection or revision with a perfect critic can achieve at about N× compute. Best-of-2 already gives −0.19 ILL for B (AUDIT F9).

### 4.2 The controlled feedback-vs-blind pair (the user's design, made exact)

**Shared across both arms:**
- the draft: fwd1 with Gumbel table G₀ (`Sampler(gumbel_seed=…)`);
- the weights;
- rounds R ∈ {4, 8};
- each round's coarse block S_r: b = 2 positions **inside one group** (group drawn 1:4 for G0 : G1 by size), from a seeded RNG shared across arms;
- each round's fine set F_r: either all of G2 ∪ G3 (variant "full") or a seeded random ρ = 1/8 of each (variant "eighth");
- each round's noise: a Gumbel table keyed on (seed, round, pass, position), shared;
- 2 generator calls per round.

**Round r:**
1. Pass 1, redraw S_r:
   - feedback: hide S_r, everything else visible (the finer draft included);
   - blind: hide S_r ∪ G2 ∪ G3, all other coarse codes visible.
2. Pass 2: hide F_r and redraw it given everything (identical in both arms).

The **only** difference is whether pass 1 sees the finer draft.

**Equal model calls and measured equal compute.** Both arms run the full sequence per call, and latency is measured.

**Mask-distribution check.** Report how often each arm's pass-1 mask occurs in training (`train_masks`). Both are rare. A third arm, "feedback-trained", is run only in STAGE S2-5 after training the generator with these mask families.

**Scored by the decoded outcome.** ILL, IDN, DET, COV and FVD at R = 0, 4, 8. Also the fraction of rounds whose decoded validity changes (better / worse) and the per-round accept statistics.

### 4.3 The corrected corrective-information diagnostic

**Pool.** det2: fresh contexts with a fully determined future, built by rejection sampling of contexts with no future random draw; at least 512.

**For a coarse token i in group g:**

  CI_fine(i) = log p_θ(T_i | y, c_{coarse \ i}, c_{fine}) − log p_θ(T_i | y, c_{coarse \ i}, fine hidden)

- Every other coarse token, same-level ones included, is visible in **both** terms.
- **The target T_i is an equivalence class**, not a single oracle code: the set of codes v whose substitution at i changes the decoded video by less than a tolerance (PSNR ≥ 35 dB to the clean decode, determined by decoding all 1,024 candidates for a subsample). The log-probability is that of the class.
- It is reported on (a) real code sets and (b) drafts, and on (c) drafts where the coarse token is wrong in decoded terms.
- A positive CI_fine on (c) is the precondition for any upward-revision design.

### 4.4 Repair-capability probe on existing checkpoints (no training)

Teacher-force the true coarse codes c*^{≤k}, corrupted at rate ρ ∈ {0, 0.1, 0.25, 0.5}, with (i) the generator's own wrong samples or (ii) random codes. Then generate the finer levels with fwd1 and decode.

The **repair curve** is decoded validity (ILL, DET, IDN) against ρ, per arm (A, B, and later the T1 arms). An override hierarchy that repairs keeps validity flat. An additive one degrades.

This is the zero-training test of H-OVR and H-REP.

### 4.5 M2: repair training of the generator (contribution C1)

**Recipe.** AOGen with Study 1's masks, plus a *repair* mask family at p_rep ∈ {0.15, 0.3} of samples:
1. Choose k ∈ {0, 1, 2}.
2. Replace a ρ ~ U(0, 0.5) share of the codes at levels ≤ k with codes sampled from a **lagged copy** of the generator itself (EMA weights, refreshed every 1,000 steps; fwd1 over levels ≤ k, given y). These are realistic, self-generated coarse errors, as in SAR's student forcing.
3. Hide all levels > k.
4. Cross-entropy on the **true** levels > k.

**What the generator learns.** To predict the true finer content even when the coarse plan it conditions on is partly wrong.

**For an override hierarchy** (B and its variants), the finest level fully determines the output, so correct fine predictions *are* the repair.

**For an additive hierarchy (A)** the fair counterpart is **Infinity BSC**: re-quantize the targets of levels > k against the corrupted prefix, c^{>k}_BSC = Q(z − ẑ(c̃^{≤k})), using A's tokenizer. Level > k then encodes a *correction* of the prefix error. Variant **A+BSC** is the strongest residual repair baseline. "A+repair-naive" uses true targets without re-quantization; this is incoherent for a residual, and is included as the expected-worse control.

**Cost.** 2 extra forward passes of the lagged model per repaired sample: about +15% at p_rep = 0.3. Control: the Study 1 recipe trained 15% longer.

**Failure modes and the checks against them.**
- (a) The generator learns to *ignore* the coarse codes. That would destroy the hierarchy's planning role and the coarse prefix.
  - Measure *coarse reliance*: KL(p(fine | y, true coarse) ‖ p(fine | y, coarse of another context)).
  - Gate: it must not drop by more than 50% from the Study 1 generator.
  - Also check the 84-token generation quality.
- (b) Realistic errors drift as the model improves. Mitigated by the lagged-model refresh.
- (c) The cost of BSC re-encoding for A. Measured.

### 4.6 Upward revision trained on outcomes (STAGE S2-5, conditional)

**Run only if** STAGE S2-1 shows either:
- (i) the controlled feedback arm beats blind by the MES on ILL or DET; or
- (ii) CI_fine > 0 on wrong coarse codes, *and* a critic trained on decoded drafts reaches held-out AUROC ≥ 0.7 for "this draft's coarse plan causes an invalid output". The old gate V failed at 0.52.

**Design (sketch, finalized only if gated in).**
- A coarse-plan critic h(y, c) → P(invalid), trained on decoded validity labels of fwd1 drafts.
- At inference: draft; if h > threshold, redraw the coarse block with the largest critic-gradient attribution, then regenerate the fine level (one pass).
- Compute-matched against best-of-N and against blind resampling with the same number of calls.

**Why this is not the failed frozen-NCM corrector.**
- The label is the *decoded validity of the whole video*, not a per-edit value.
- The candidate set is restricted to coarse blocks of an override hierarchy, where coarse errors are the cause of invalid plans (measured in §4.4).
- The gate requires AUROC ≥ 0.7 before any revision training is spent.

## 5. T5: adaptive depth (measurement only)

Study 2 builds no learned depth controller (AUDIT F9: oracle gain −0.06 ILL at −11% FLOPs vs −0.19 from best-of-2 noise; fwd1 dominates the 84-token prefix on quality and latency).

**Measured instead, at near-zero cost:**
- (a) The depth oracle with the best-of-N noise control for each new arm and for the harder simulator.
- (b) The latency of a *truncated-sequence* generator (context + the levels needed) and of a decoder that skips [DROP] slots, profiled with untrained weights for timing only.

**Revisit only if** the harder simulator gives an oracle gain exceeding the matched noise control by at least the MES *and* a measured latency saving of at least 25%.

## 6. T6: generalization

### 6.1 Simulator v2 (`simcoupled2.py`, CPU, built and tested before any GPU use)

It extends `simcoupled.py` while keeping its exact-validity machinery:

| feature | specification | metrics |
|---|---|---|
| more objects | 3 digits (4 in a stress split) | |
| interactions | elastic collisions between digits (deterministic given positions and velocities; random draws only at walls, as now) | legality graph extended with collision transitions; the checker is tested against simulated videos as in `tests/test_simcoupled.py` |
| occlusion | z-ordered rendering, so digits pass in front of or behind each other | identity must persist through occlusion; IDN determinable frames exclude occluded windows |
| appearance change | at a wall contact, with probability 0.3, a digit's brightness flips (or it scales by 0.8 / 1.25) | a new validity check: appearance events only at contacts |
| horizon | 10 future frames (compute unchanged); a 20-frame split for long-range checks | |

Pools: train / dev3 / confirm3, plus held-out digit-class pairs and held-out *numbers of digits* (train on 3, test on 4).

### 6.2 Established benchmark (needs a dataset-download approval; not in the 12/36/72 plans)

BAIR robot pushing, 64×64.
- Protocol: condition on 2 frames, predict 14; FVD on 256 samples ×4 seeds, plus the 30k-sample protocol.
- It has no validity metrics, so robustness curves (M1, repair) and FVD / PSNR-best-of-N are the measures.
- Estimated cost: tokenizer and generator about 1.5× Study 1's per run (frames and data loading).

### 6.3 Evidence that would justify scaling beyond the TITAN RTX

1. The claimed effect (C1 and/or C2) is supported with ≥ 3 seeds on confirm2, with Holm-corrected CIs, and beats the strongest published-style baseline at matched tokens and compute.
2. It keeps its sign and at least the MES in simulator v2 (interactions and occlusion).
3. On BAIR it improves FVD by at least 10% relative over the matched baseline in ≥ 3 of 4 seeds, at no worse measured latency.
4. The effect does not shrink across two generator sizes (12.6 M and about 40 M parameters).

Only then is the next step a larger real-video setting (UCF-101 / K600 at 128², the VideoFlexTok / LARP regime), which needs more than 24 GB or a multi-GPU budget.

## 7. Infrastructure, carried over from Study 1 and extended

- Every training script uses the Study 1 resume machinery: `tools/rngstate.py` checkpoints including RNG and simulator state, checkpoints every 1,000 steps, and the resume-equivalence test re-run for each new script.
- `tools/supervise.py` with `SUPERVISE_GPU=1`, so every attempt, failed or crashed, enters the ledger.
- **New:**
  - a per-job hard wall-clock limit (1.5× the estimate; the job exits cleanly at its next checkpoint);
  - a per-process GPU memory cap (`torch.cuda.set_per_process_memory_fraction`, 0.30 for training, 0.35 for evaluation);
  - a free-memory check before each launch (wait if free memory < cap + 2 GB; never touch other users' processes);
  - a plan-level ledger cap, enforced by `ledger.Job.tick` raising `BudgetExceeded`, as in Study 1.
- **Probes (information terms) are dropped.** They cost 90 min per arm and produced negative TC estimates (REPORT_S1 §8).

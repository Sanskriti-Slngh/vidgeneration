# Literature review for R-NCM (Revisable Next-Concept Modeling), updated for v3 (section 10)

2026-12-23. Written to test the proposal (`../../research_proposal.md`) against prior work, and in particular to try to **invalidate its novelty**. It extends `../ancm/LITERATURE.md` (the A-NCM review) and does not repeat it.

## How each paper was read

Every entry has a reading-depth tag. Claims rest only on what the tag allows.

| tag | meaning |
|---|---|
| **[V]** | Method section and equations read verbatim, this session or the previous one. Long pages were cut at about 40k characters, so the tail of each (usually the appendices, some tables, the limitations) is [S] |
| **[S]** | Read only as a model-made summary of the page. Numbers are unverified |
| **[A]** | Abstract or search snippet only |
| **[M]** | From my prior knowledge. Not re-read this session |

## 1. Summary: what is new in the proposal and what is not

| proposal component | closest prior work | verdict |
|---|---|---|
| Learned query groups L0–L3 (4/16/64/256), coarse to fine, no manual semantics | FlexTok, TiTok, VideoFlexTok (registers + nested dropout) [V, previous session]; LARP [S]; Slot-MLLM (slot queries + residual VQ) [V] | **Not new.** Learned-query 1D tokenizers with ordered or nested groups are standard. Only the use inside next-concept *video* generation is untested, which is an engineering gap, not a contribution |
| Concept = (code, learned spatiotemporal influence mask); gated decoding | Slot Attention / SAVi / PlaySlot decoder (per-slot RGB + mask, softmax compositing, PlaySlot Eq. 4) [V]; SlotFormer [V]; SlotDiffusion [A] | **Not new.** Code-derived masks are alpha compositing of slots. Masks computed from the target video are a continuous side channel and invalid for generation (see section 4) |
| Intervention training: factorial futures, swap a changed concept, decode the counterfactual | IIT (Geiger et al.) [V]; Locatello 2020 pairs sharing a random factor subset [V]; CoPhy / Filtered-CoPhy (predict D from AB, C) [A]; C-JEPA object masking as "latent intervention" [V]; Twin Rollouts noise coupling [V] | **Mostly not new.** Swap or interchange training on paired data is IIT or Locatello applied to video tokens. IIT needs a hand-written causal model and a hand-chosen alignment, which the proposal's "learned matching" tries to remove. Locatello's adaptive selection already does that without a matching module. **What is untested:** whether such training improves *generation* (not only control) in a discrete multiscale video generator |
| Revision of earlier (coarser) concepts after finer ones, inside next-concept generation | Infinity bitwise self-correction (training flips only) [V]; SAR (training only, inference unchanged) [V]; TensorAR (overlapping windows; re-predicts *local* positions, single resolution) [V]; ReMDM (remasking sampler) [V]; Token-Critic [V]; HDLM (word → cluster → mask; self-correction only with stochastic cluster corruption, ξ<1) [V/S]; MaskGIT iterative decoding [M] | **(v3 correction: this narrow form IS published. GAZER rewinds and resamples a coarse scale after previewing finer ones, in next-scale video models, with an external MLLM critic; section 10.3.)** v2 said: "The narrow form is not found: a model that revises a *coarser* scale after seeing finer ones, at inference, in multiscale video." Every scale-wise model read moves only forward. But remasking and resampling any token given all others is known (ReMDM, MaskGIT, Gibbs sampling). The only possible contribution is **upward (fine → coarse) feedback**, and our own data (ncm_bidir G4: full revision ≈ blind revision) already argue against its value |
| One shared transformer for next-level prediction and masked recovery | MaskGIT / any-order masked models [M]; HDLM [V] | **Not new** as an architecture. Our own G3 failure shows the risk: the shared objective degraded forward prediction |
| Joint loss (recon + prediction + intervention + revision + quantization) | EOSTok: next-token loss through the tokenizer collapses code usage (99.8 → 51.8%) unless APR is used [V, previous session]; REPA-E: diffusion loss needs a stop-gradient or latents collapse [V, previous session] | **Known risk.** End-to-end predictive loss into a tokenizer is documented to collapse it |
| RL controller (EXPAND / REVISE / SPLIT / RESAMPLE / STOP) | Adaptive tokenizers (ElasticTok, ALIT, KARL, CAT) [V/S, previous session]; SCoRe (multi-turn RL self-correction for LLMs) [M] | Premature. Our gate V (learned value AUROC 0.52 held out) shows there is no learnable signal to act on yet |
| Evaluation of controlled alternative futures | Twin Rollouts (noise-coupled branches; locality and outcome metrics) [V]; CausalCascade (effect and preserve IoU over simulator pairs) [V/S]; FORCE (D_fixed: coverage × cosine of predicted vs true edit response) [V] | The metrics exist. Our addition can be a **validity-aware** version for stochastic futures (section 6) |

**Bottom line.** None of the five components is new by itself. Three combinations have no prior work that I could find:

- **(a) a falsifiable link from interventional token modularity to generation quality.** In parallel discrete decoding, tokens decoded together are sampled from a product of marginals. That approximation is exact only if they are conditionally independent. Tokens that align with independent causal factors should shrink the gap. See ARCHITECTURE.md, H1.
- **(b) distribution-preserving revision with fine-to-coarse feedback** in multiscale discrete video generation. This is novel only if feedback beats blind remasking.
- **(c) validity-aware counterfactual evaluation** for stochastic video: noise coupling plus a set of legal futures from the simulator, so a valid alternative future is never scored as an error.

Each of the three is a hypothesis. None is a result yet.

**v3 revision of this bottom line (section 10):**
- **(a)** The parallel-decoding error is the conditional total correlation (Li & Cai; EB-Sampler; Li & Shen), and RMDM already conditions on a learned latent to reduce it. What remains is narrower: H-EF (ARCHITECTURE.md §A10). An interventional objective makes discrete coarse tokens carry the exogenous *events*, tested against a learned plan (B) and against pairing without single-event coupling (D).
- **(b)** The "distribution-preserving" claim is withdrawn: block-parallel and state-dependent remasking is not invariant (Goyal et al.; our exact toy). Coarse revision after a fine preview is published (GAZER, external critic). At most, a finding about model-internal corrective information remains.
- **(c)** Unchanged, now with measured detection limits and a coverage ceiling (REVIEW_RESPONSE.md).

## 2. Language modeling, and what transfers

**NCM, Next-Concept Modeling (2610.14162)** [V, previous session]
- The tokenizer is trained separately. There is no predictive term and no revision or adaptivity.
- This repository's video NCM descends from it.

**HDLM, Hierarchical Diffusion LMs (2510.08632)** [V intro and method; S results]
- Forward process: a continuous-time Markov chain word → cluster → mask, where the mask state is absorbing. q_t(z_t|x) = Cat(α_t x + β_{t,c} Γx + β_{t,m} m).
- The ELBO has two parts:
  - a word cross-entropy restricted to the token's cluster, applied when z_t is a cluster;
  - a cluster-level cross-entropy, applied when z_t is the mask.
- With a single cluster it reduces to MDLM.
- In the default process (ξ = 1) a decoded word is never revised. Self-correction comes only from **stochastic cluster corruption** (ξ < 1).
  - [S] Ablations: generative perplexity 144 → 70 (ξ = 0.9) and → 54 (ξ = 0.8).
  - Validation perplexity gets *worse* (23.4 → 23.5 → 25.9).
- **Transfer:** a coarse concept as a "cluster" of fine codes is HDLM's structure. Their revision comes from training the model on noise at the coarse level, not from feedback from finer tokens. It trades likelihood for sample quality.
  - This is the language-model analogue of our ncm_bidir finding that revision raised code accuracy but lowered diversity.

**SCoRe** (multi-turn RL self-correction) [M]
- Applies RL to a model's own second attempts. It needs a reward that tells correct from incorrect answers.
- Our gate V shows we have no such signal for concept edits (held-out AUROC 0.52). RL is therefore premature.

**IIT, Interchange Intervention Training (2112.00826)** [V method; S results]
- **Interchange intervention** IntInv(M, b, s, V): run M on the base input b, with variables V set to the values they take when M runs on the source input s.
- **Loss:** Σ_{b,s} Loss(IntInv(C, b, s, V), IntInv(N_θ, b, s, Π(V))).
  - C is an **executable high-level causal model written by the researchers**.
  - Π is a **hand-chosen alignment** of high-level variables to neuron sets. The authors report that the choice matters a great deal, and that aligning near the head was ineffective.
- **Guarantee:** zero loss implies causal abstraction. It holds only relative to the given C and Π.
- **Transfer:** the proposal's factorial A/B/C/D scheme is IIT with C = "the two bounce events are independent factors" and Π = "learned token-to-event matching". So the scheme carries hand-written semantics, which conflicts with the proposal's "no manual semantics". IIT gives no tool to learn Π.

## 3. Representation learning and disentanglement

**Locatello et al. 2020, Weakly-Supervised Disentanglement Without Compromises (2002.02886)** [V]
- **Pairs:** x1 = g(z) and x2 = g(f(z, z̃, S)). The pair shares a random subset S of factors, and which factors are shared is unknown.
- **Theorem 1 (identifiability)** assumes:
  - independent continuous factors;
  - P(S ∩ S′ = {i}) > 0 for every i;
  - g a diffeomorphism;
  - infinite data;
  - known k.
- **Adaptive rule (Ada-GVAE):**
  - δ_i = KL(q(z_i|x1) ‖ q(z_i|x2));
  - average the coordinates with δ_i < τ, where τ = ½(max δ + min δ);
  - decode both members of the pair from the averaged posteriors.
- **No matching module is needed.** This is the cleanest replacement for the proposal's "learned token-to-event matching".
- **Caveats** (the authors'): the assumptions may fail in practice; the heuristic needs "not all factors changed".
- **Transfer:** we adopt the adaptive-averaging form for discrete tokens (ARCHITECTURE.md §3.3).

**C-JEPA, Causal-JEPA (2602.11389)** [V method; S results]
- Frozen object slots (VideoSAUR on DINOv2, or SAVi). Whole objects are masked across the history.
- The masked token is φ(z_{t0}^i) + e_τ: the object's first-frame token is kept as an identity anchor.
- **Loss:** L2 to the frozen slot targets, on masked history plus all future tokens.
- "Causal" means "temporally directed predictive dependencies, rather than claims of causal identifiability" (Remark 1, verbatim).
- [S] Counterfactual VQA on CLEVRER: about +21 points over the same model without object masking.
- **Latents only.** No pixels are generated and no counterfactual data is used.
- **Transfer:**
  - Masking whole concepts is a self-supervised stand-in for intervention pairs, and it is usable on real video.
  - Its "intervention" changes what the predictor can see. It is not a do-operation, so it supports no causal claim, and we will make none.

**IA-JEPA, Entity-Centric World Models (2605.15466)** [V method]
- Masks the 40% of patches with the highest second temporal derivative.
- CLEVRER causal multiple-choice accuracy rises from 3.2% to 14.3%, read with supervised probes. No rollout is evaluated.
- Its staged 300-epoch schedule against a baseline is a compute confound. That is a warning for our own controls.

**Klindt et al. 2021, Temporal Sparse Coding** (natural transitions vary sparsely) [M]
- Gives identifiability from *temporally adjacent* frames under a sparse-change prior.
- **Transfer:** this is the only route we found to pair supervision on real video, where no simulator pairs exist. Adjacent clips are used as Locatello pairs. It is exploratory (roadmap E9b).

**Slot-MLLM (2505.17726)** [V]
- A slot Q-Former (Gaussian-initialized slot queries, slot attention plus GRU, 32 slots) over frozen DINOv2.
- Residual VQ on the slots: 4 depths, a shared 8,192-entry codebook.
- The decoder is unCLIP Stable Diffusion.
- Next-token generation with Vicuna-7B. GenEval 0.31 vs 0.29 for SEED-LLaMA. Reconstruction is weak (PSNR about 12 dB).
- **Novelty attack:** discrete, slot-structured, multi-depth tokens for autoregressive generation already exist, in images. The slots carry no explicit masks.

## 4. Object-centric dynamics and video prediction

**SAVi / Slot Attention decoders** [M]; **PlaySlot (2502.07600)** [V]
- **Decoder:** per-slot RGB o_n and mask m_n, composited as Σ_n o_n·softmax(m_n) (Eq. 4). The masks are a function of the slot code, so they are not a side channel.
- **PlaySlot actions:** an inverse dynamics model gives latent actions z = p + v, a vector-quantized prototype plus a continuous term. A 4-layer transformer predictor is trained without teacher forcing.
- **Results:** PSNR 21.4 vs SVG 21.0 on BlockPush. It **loses to SVG on ButtonPress** (26.0 vs 32.2).
- Multiple futures are shown only qualitatively. There is no diversity or coverage metric.

**SlotFormer (2210.05861)** [V]
- A deterministic transformer rollout over SAVi or STEVE slots. Loss L_S + λ·L_I.
- LPIPS is better than PredRNN, but PSNR is worse (32.4 vs 33.7 on OBJ3D).
- Authors' own limitations [S]:
  - "cannot model the uncertainty of future dynamics";
  - "fail to scale up to real world data".
- **Transfer:** object-centric models win on object-level metrics and lose on stochasticity and realism. Our discrete stochastic generator is the complementary side.

**FORCE (2611.00023)** [V]
- Pairwise relation latents with a hand-written force law that matches the simulator.
- **Metric:** D_fixed = coverage × mean cos(Δŷ, Δy*). Δ is edited minus factual at the end of the rollout, and the reference is branched from a stored simulator state.
- From video: 0.19–0.37. From exact states: 0.57–0.85.
- A distance-only selection baseline **beats the method on 3 of 4 edits**. The authors drop the claim of relation discovery.
- **Lessons:**
  - perception precision bounds counterfactual edits;
  - strong trivial baselines can erase a claimed mechanism, and ours must be tested against them.

**MaskViT (2206.11894)** [V]
- VQGAN per frame (16×16 tokens), alternating spatial and spatiotemporal window attention.
- **Variable masking ratio** r ~ U[0.5, 1) during training; iterative decoding at inference.
- BAIR-64 (1 → 15 frames): FVD 93.7 at 189M parameters, against FitVid 93.6 (302M) and VideoGPT 103.3.

**MAGVIT (2212.05199)** [V tables]
- BAIR frame prediction: FVD 76 (B, 128M) and 62 (L, 464M). Kinetics-600 (5-frame condition): 24.5 (B) and 9.9 (L). 12 decoding steps.
- These are the external anchors for E9. Our models (10–20M) will not match them, so E9's claims are about matched-compute comparisons.

**SVG-LP** (Denton & Fergus 2018) [M]
- A learned-prior VAE on SM-MNIST, the same stochastic-bounce data our `make_batch` follows.
- It is the classical stochastic baseline and reports the best of N samples.

## 5. Scale-wise and next-scale generation, and revision

**VAR / Infinity / InfinityStar (2511.04675)** [V; S tail]
InfinityStar:
- First frame as a separate clip; per-clip pyramids that are **spatial only**. The authors say growing the time axis too causes flicker.
- Tokenizer: bitwise residual quantizer (BSQ, up to 2^64 codes) on an inherited Wan 2.1 VAE.
- **Stochastic Quantizer Depth:** the last N scales are dropped at random. Reason given: information is "extremely imbalanced" and the tokenizer otherwise ignores the early scales.
- Attention: to the clip's own earlier scales plus only the last scale of the previous clip.
- [S] Self-correction is Infinity's training-time bit flipping.
- **Nothing ever revises a coarser scale at inference.**
- **Transfer:** SQD is a residual-tokenizer fix for the same "coarse codes carry little" problem the proposal diagnoses. Arm A* must include it, or the comparison against the residual baseline is unfair.

**SAR, Self-Autoregressive Refinement (2512.06421)** [V; S tables]
- A post-training stage: teacher-forced pass, then a one-step student-forced rollout. Loss L_TF + γ·L_CSF.
- Inference is unchanged.
- FlexVAR-d16 FID 3.05 → 2.89, with **precision lower at all three sizes** [S].
- Coarse-scale masked prediction raises FID@4 but hurts full-resolution FID (3.05 → 5.02) and recall (0.52 → 0.47).
- **Transfer:** exposure-bias training is a cheap, strong baseline for "revision". Making later scales robust to coarse errors is an alternative to revising the coarse scales. It enters as arm R6 in E6.

**TensorAR (2505.16324)** [V]
- Overlapping k-token windows, so each position is re-predicted up to k times.
- Uniform categorical noise on the overlap guards against leakage: q = Cat((1 − β(j))x + β(j)/V).
- LlamaGen-B FID 5.46 → 4.71 at +4.6% parameters. Plain fine-tuning for equal steps gives no gain.
- Recall is about flat. **Revision is local and single-resolution.**

**ReMDM, Token-Critic, MaskGIT** [V/M]
- Remasking and resampling decoded tokens at inference, by schedule, by low confidence, or by a critic, is established.
- Our contribution cannot be "revision exists". It must be what revision is *conditioned on* (finer levels) and *what it preserves* (the model's distribution).

## 6. World models, counterfactuals and evaluation of stochastic futures

**Twin Rollouts (2608.08982)** [V]
- Definition 2: τ^CF = Roll_θ(x^F_{≤t*}, a′, ε^F_{t*:T−1}). Same prefix and same future noise, indexed by world time.
- **Locality violation** L = Σ d(x^CF ⊙ (1 − D_t), x^F ⊙ (1 − D_t)), where D_t is the set of causal descendants, exported by the simulator.
- **Outcome fidelity** O = Σ d(x^CF ⊙ D_t, y^CF ⊙ D_t).
- **No experiments yet** ("forthcoming").
- **Transfer:**
  - Noise coupling is how we score edits without penalizing valid alternatives. Outside the descendants of the intervention, the factual and counterfactual should agree exactly. Inside them, the counterfactual is compared with the **set of legal futures**, not one rollout.
  - Coupling is exact in our own simulator, because we control every exogenous draw.

**CausalCascade, "A Plausible Future Is Not a Causal Future" (2610.15562)** [V metrics; S construction]
- 50 Blender scenes; delete, move, scale and mass interventions; 225 evaluation pairs; **one reference rollout per variant**.
- **Effect IoU** over suppressed and induced motion; **Preserve IoU** over preserved motion.
- Nine open image-to-video models: Effect IoU about 0.01–0.07; Preserve about 0.25–0.30 at best.
- **Interpretation:** a single reference and strict IoU penalize valid alternative timings. Our protocol fixes this with a validity set rather than a single reference.
- Code and data are said to be on GitHub and Hugging Face. Licence not verified.
- It is evaluation only, at a resolution far above our models, so not usable for training.

**CoPhy / Filtered-CoPhy (1909.12000, 2202.00368)** [A]
- Counterfactual physics benchmarks: observe AB, intervene to get C, predict D. Filtered-CoPhy predicts in pixel space.
- The proposal's A/B/C/D naming coincides with this setup. **CoPhy is the prior work for "train with paired counterfactual simulations"** and must be cited as such.

**Force Prompting (2505.19386)** [A]
- About 15–23k Blender videos with physical control signals, used to fine-tune CogVideoX.
- **Transfer:** simulator-paired control data gives *controllability*, and it generalizes. That is the "controllability-only gains" outcome, which the roadmap must be ready for.

**Our own validity infrastructure** (`ncm_mac/src/probe.py`, `diversity.py`)
- A legal-state graph per context (`_graph`, `legal_distance`).
- Rates of illegal transitions and energy violations.
- Identity from a digit classifier.
- `true_futures(split, n_total, n, k)`, which samples the set of valid futures.
- Together these give precision (generated futures that are legal) and recall (simulator futures that are covered). No paper read here has a coverage-over-valid-futures metric for counterfactual edits. This part of the evaluation is ours.

## 7. Tokenizer–generator coupling (previous session, summarized)

**EOSTok, LARP, GigaTok, REPA-E, VideoFlexTok** [V/S, previous session]
- A predictive or prior loss can help generation (LARP: gFVD 190 → 107, while rFVD gets worse, 23 → 31 [S]).
- The same kind of loss can collapse code usage (EOSTok, without APR) or latents (REPA-E, without stop-gradient).
- **Rule we adopt:** no generation loss flows into the tokenizer in the first confirmatory stage. A predictive regularizer is a separate, stop-gradient-controlled ablation (E7b). See `../ancm/DESIGN.md` for the A-NCM version of this argument.

## 8. Real-video benchmarks and external anchors

| benchmark | protocol | external anchors (parameters) | role here |
|---|---|---|---|
| SM-MNIST 64×64 | 5 context → 10 frames, stochastic bounces | SVG-LP [M]; our NCM 60–66 FVD over 3 seeds and MaskGIT 57–73 (5–7M, 160k videos) | stage S. Has an exact validity oracle |
| Interacting-object world (new, ours) | 3 objects, collisions, occlusion, stochastic events | none (ours) | stage I. Interactions break the independence that makes SM-MNIST easy |
| BAIR-64 | 1 → 15 frames, FVD | MaskViT 93.7 (189M); MAGVIT-B 76 (128M), -L 62 (464M) | stage R, first. Real robot video |
| CLEVRER | rendered collisions; object annotations | SlotFormer (LPIPS, object metrics), C-JEPA (VQA) | stage R, second. Object-level validity is measurable from annotations |
| Kinetics-600 | 5 → 11 frames | MAGVIT-L 9.9 | out of reach on one TITAN RTX; listed for completeness |
| CausalCascade | counterfactual image-to-video at high resolution | open image-to-video models | not usable at our scale; its metrics are adopted |

Every dataset download needs the user's approval: the standing rules forbid new model downloads and do not cover datasets.

## 9. What would most likely invalidate R-NCM

1. **Parallel decoding may not be what limits quality.** Then mechanism M1 has no room to help.
   - Our NCM and MaskGIT are within seed noise of each other (60–66 vs 57–73), although they decode with very different factorizations. That is a mild warning.
   - v3 note: this closes only M1. The other mechanisms (event concentration, sample efficiency, generalization, identity, revision, control) are measured in the same study (ARCHITECTURE.md §B1).
2. **SM-MNIST's digits are independent and additively rendered.** A plain learned-query tokenizer may already be modular, so swap training adds nothing. That would be a false negative of the *environment*, not of the idea. E8 (interactions) exists for this reason.
3. **Fine-to-coarse feedback may add nothing over blind remasking.** Our ncm_bidir G4 already found full ≈ blind, teacher-forced. If E6 confirms it, claim (b) dies and only "remasking", which is known, remains.
4. **The gains may come from the extra paired data, not the pairing.** v3 controls this with Q-randpair (arm D): pairs with the same context, the same loss and the same cost, but a fully redrawn partner. A learned coarse plan alone (RMDM's mechanism) is controlled by arm B.
6. **(v3) The closest mechanisms are published.** GAZER rewinds coarse scales after previewing finer ones, and RMDM conditions parallel decoding on a learned latent (section 10).
5. **A trivial baseline may match the mechanism,** as FORCE's distance-only selection did. Every edit metric gets a heuristic baseline (region remask).

## 10. Update for v3 (2026-12-23, after the user's review): parallel decoding, pseudo-Gibbs revision and the two closest competitors

**How these were read.**
- Li & Cai, EB-Sampler and Goyal et al. were read in full text by a fetch agent, with equations quoted. Their appendices were not read.
- RMDM, ReMDM, GAZER and Li & Shen: the first ~40k characters of each were read verbatim; the rest came from a model-written summary. Claims that rest on the summary are marked [S].
- SCAN (AAAI): the site blocks automated access, so it was **not read**.

### 10.1 What parallel decoding costs (known theory; our M1 rests on it)

**Li & Cai 2025** (arXiv 2505.21400) [V]
- Theorem 1: E_M KL(p_X0 ‖ p_{Y0|M}) ≤ (2^⌈log2 s_max⌉ − 1)/L · Σ_i I(X^(i); X^(−i)) + ε_train.
- Assumes random unmasking, with each revealed token sampled independently from the learned conditional.
- The bound is a sum of leave-one-out mutual informations. The lower bound matches up to constants [S].
- Adaptive (entropy-based) orders are not analysed.

**Ben-Hamu et al. 2025, EB-Sampler** (2505.24857) [V]
- The error splits into model error plus a **joint-dependence error**, KL(q(x^{z_i} | x^{z<i}) ‖ Π_l q(x^l | x^{z<i})), i.e. the conditional total correlation of the block (eq. 7).
- That error is bounded by Σ_l H − max_l H (eq. 8).
- The selection rule is state-dependent. With exact conditionals the clean-conditional process has marginal q for any selection rule (their eq. 6 discussion). The bias with *learned* conditionals is not analysed.
- Speed-up figures are inconsistent within the paper (abstract 2–3×; text 22–44×).

**Li & Shen 2026, "Coordination or Conditioning?"** (2612.06600) [V intro; S theorems]
- KL(sequential ‖ parallel) = G_coord (the block's total correlation) + G_cond (stale round-start predictions), their Theorem 3.2.
- At low temperature the coordination gap vanishes; under greedy decoding all of the loss was conditioning.
- Lesson for us: at temperature 1 (our setting) the coordination term matters. A representation that lowers TC addresses only G_coord.

**Zhao & Cai 2026** (2602.20126) and Asadov & Kayumov (2611.31990) [search only]: rates in total correlation and dual total correlation.

**Consequence for R-NCM.** The link "lower within-step dependence → smaller parallel-decoding error" is established theory. Only *how a representation is trained to lower it*, and whether that helps generation of video dynamics, could be ours.

### 10.2 Revision samplers: what is valid

**Goyal, Dyer & Berg-Kirkpatrick, ICLR 2022** (2106.02736) [V]
- Masked-LM conditionals need not correspond to any joint distribution. Their 2-token example has a cycle-ratio product of 99² ≠ 1.
- Degenerate Gibbs sampling, single-site and block, is called incorrect and gives poor samples (NMT BLEU 9.0 vs 24.7 with MH).
- MH with the masked conditionals as proposals and an energy E_norm(X) = −Σ_t log p_mlm(X_t | X_\t) as target restores validity for that energy.
- Our exact toy (`tools/gibbs_exact.py`) reproduces their point: the stationary distribution depends on the scan order.

**ReMDM, Wang et al. 2025** (2503.00307v4) [V main text]
- Theorem 3.1: for the remasking posterior with the *true* x, the forward marginals equal MDLM's, for any σ_t ∈ [0, min{1, (1 − α_s)/α_t}].
- No sampler-level guarantee with a learned denoiser was found in the part read.
- Confidence-based, max-cap, rescale, switch and loop schedules are design choices (chosen by search [S]), not derived. So "lowp is distribution-preserving like ReMDM" was never supported.

**HMAR, Kumbong et al., CVPR 2025** (2506.04421) [search abstract]
- Next-scale prediction with Markovian conditioning, plus intra-scale masked refinement in several steps.
- This is our forward(s > 1) sampler in a published image model.

### 10.3 The two closest competitors

**GAZER** (2606.22550; training-free semantic correction for next-scale AR visual models) [V method; S tables]
- Frozen InfinityStar, STAR and Helios backbones, plus a frozen Qwen3-VL critic.
- At a fixed schedule of scales: sample a rollout preview of the finer scales, decode it, and ask the MLLM for enhancement and suppression cues.
- Rewind one scale and resample it from CFG-style cue logits, softmax(l⁻ + ω(l⁺ − l⁻)) with ω ≥ 1, which changes the distribution on purpose. The finer scales are regenerated.
- Results: T2I/T2V-CompBench gains (e.g. Helios object interaction 0.555 → 0.674), at 1.63× time and +18 GB memory.
- Fine → coarse information flows only through the external critic.

**RMDM** (2609.12382; Representation-based Masked Diffusion Model) [V method; S results]
- A frozen pretrained text encoder gives z1. A MeanFlow map is trained to transport z1 to N(0, I). The MDM is trained conditioned on z (AdaLN); at inference z ~ N(0, I) is fixed for the whole decode.
- It defines the "conditional dependency gap", T(x_M | x_U) = KL(p(x_M | x_U) ‖ Π p(x_i | x_U)). Proposition 3.1: it vanishes iff the tokens are conditionally independent given (x_U, z).
- No dependence-minimizing objective; the gap is not measured.
- Text only. Reported gains at few steps and about 3.6× throughput at matched GenPPL [S].

The full seven-dimension comparison with R-NCM is in ARCHITECTURE.md §A9, and what remains of our hypothesis is in §A10.

### 10.4 Searched only, still to read before any claim

| work | why it matters |
|---|---|
| Discrete Copula Diffusion (2410.01949, ICLR 2025) | inference-time copula supplies the missing dependence; 8–32× fewer steps |
| Partition Generative Modeling (2505.18883) | |
| Representation-based / latent-augmented parallel decoding in text | |
| SCAN (AAAI; self-calibrated AR with refinement of earlier outputs) | |
| latent action models (Genie and successors) | the closest video prior for "event tokens" |
| SVG-LP | per-frame stochastic latent |

## Sources (fetched or searched this session)
- [Causal-JEPA](https://arxiv.org/html/2602.11389)
- [IA-JEPA / Entity-Centric World Models](https://arxiv.org/html/2605.15466)
- [FORCE](https://arxiv.org/html/2611.00023)
- [Twin Rollouts](https://arxiv.org/html/2608.08982)
- [IIT](https://arxiv.org/html/2112.00826v2)
- [Locatello 2020](https://arxiv.org/html/2002.02886)
- [TensorAR](https://arxiv.org/html/2505.16324v2)
- [SAR](https://arxiv.org/html/2512.06421)
- [HDLM](https://arxiv.org/html/2510.08632v1)
- [InfinityStar](https://arxiv.org/html/2511.04675v2)
- [SlotFormer](https://ar5iv.labs.arxiv.org/html/2210.05861)
- [PlaySlot](https://arxiv.org/html/2502.07600v2)
- [Slot-MLLM](https://arxiv.org/html/2505.17726v2)
- [CausalCascade](https://arxiv.org/html/2610.15562)
- [MaskViT](https://arxiv.org/html/2206.11894)
- [MAGVIT](https://ar5iv.labs.arxiv.org/html/2212.05199)
- [PyraTok](https://arxiv.org/abs/2601.16210)
- [VTok](https://arxiv.org/abs/2602.04202)
- [Force Prompting](https://arxiv.org/abs/2505.19386)
- [Filtered-CoPhy](https://arxiv.org/pdf/2202.00368)
- [CoPhy](https://arxiv.org/pdf/1909.12000)
- [SlotDiffusion](https://arxiv.org/html/2305.11281v2)

v3 sources (read as described in section 10):
- [Li & Cai 2025](https://arxiv.org/html/2505.21400v2)
- [EB-Sampler](https://arxiv.org/html/2505.24857v1)
- [Goyal et al. 2022](https://ar5iv.labs.arxiv.org/html/2106.02736)
- [ReMDM](https://arxiv.org/html/2503.00307v4)
- [RMDM](https://arxiv.org/html/2609.12382v1)
- [GAZER](https://arxiv.org/html/2606.22550v1)
- [Coordination or Conditioning?](https://arxiv.org/html/2612.06600v1)
- [HMAR](https://arxiv.org/html/2506.04421v1)
- [Discrete Copula Diffusion](https://arxiv.org/html/2410.01949v2) (search only)
- [Partition Generative Modeling](https://arxiv.org/pdf/2505.18883) (search only)
- [Zhao & Cai 2026](https://arxiv.org/pdf/2602.20126) (search only)
- [Total correlation in diffusion-LM parallel decoding](https://arxiv.org/pdf/2611.31990) (search only)
- [SCAN](https://ojs.aaai.org/index.php/AAAI/article/download/37400/41362) (blocked, not read)

Not read, and therefore not relied on: SCoRe, SVG-LP, SAVi and Klindt 2021 are [M]. VideoSAUR, POVT and CAGE were found by search only. Kinetics-600 numbers come from MAGVIT's table.

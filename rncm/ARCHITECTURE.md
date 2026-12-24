# R-NCM v3: critical review of the proposal and revised architecture

2026-12-23. Status: **plan only.** No GPU work has been launched.

- **Supersedes v2** (commit b3113a0). The changes answer the user's review (REVIEW_RESPONSE.md).
- **Input:** `../../research_proposal.md`, called "the proposal".
- **Prior work:** LITERATURE.md.
- **Our own evidence:**
  - `../ncm_bidir/REPORT_adaptive.md`
  - `../ncm_bidir/results/REPORT.md`
  - `../ncm_mac/results/`
  - `../ncm_revisable/pilot/REPORT.md`
  - `../ancm/DESIGN.md`

**The research objective is unchanged:** a learned hierarchical representation that improves video **generation quality**, with useful revision and better physical consistency. Within-level factorization is *one* of several mechanisms through which a representation could do that. It is not the objective, and it does not gate the line on its own (§B1, DECISION_TREE.md).

---

## Part A. Critical review of the proposal

### A1. The diagnosis is half right

**What it says.** In a residual hierarchy q_k = Q_k(z − Σ_{j<k} q_j), a coarse code has no meaning of its own. Revising it changes what every finer residual means.

**What is right.** The decoder of a residual tokenizer sees only the sum. Our `tok_joint` uses 58 of 1,024 codebook entries at level 0 and 587 at level 1, against all 1,024 at every finer level. InfinityStar reports the same imbalance.

**What our evidence says about revision.**

1. **ncm_bidir G4.** Revision with the finer levels visible was no better than blind revision: 0.484 vs 0.484 at level 0, and 0.245 vs 0.236 at level 1.
2. **Gate V.** A learned value had held-out AUROC 0.52. The exploratory linear and logistic models reached 0.58–0.65, no better than edit size (0.63). The system could not tell which concept was wrong.
3. **"A beneficial candidate existed at 38% of positions"** (corrected in v3).
   - The pool `util` contained only **fully determined** contexts: `sc_data.det_pool` keeps a context only if no wall draw affects any predicted frame of either digit. Each context had exactly one legal future.
   - So the 38% is **not** selection among valid alternative futures, as v2 claimed. The NCM's own top-4 alternatives really did contain codes that moved a determined trajectory toward the only correct one. Picked in hindsight and combined, they reached −0.91 px per context, comparable to the oracle edits.
   - Caveats that remain:
     - **Hindsight selection on a noisy measurement.** The edit threshold was 0.10 px, the tracker floor 1.1–1.6 px. Best-of-4 selection on such a quantity is biased upward (regression to the mean).
     - **Coverage of the claim.** Determined contexts have no bounces, so they are an unrepresentative, easy subset.
     - **Usefulness at inference.** The inference-time signal for picking the edit was weak: the best lightweight policy captured about 11% of the hindsight oracle.
   - **Revised reading.** Correctable errors exist in draft coarse codes even where the future is unique. Detecting them from inference-time information is the open problem. A representation could help by making errors more *detectable* (more corrective information, §B4), not only by making them more *fixable*.

**Consequence.** Errors exist and some are locally fixable. Whether a representation makes them detectable is open. The plan measures this directly (corrective information, §B4) instead of assuming it either way.

### A2. When can revision help?

If the coarse-to-fine factorization p(c_0)…p(c_K | c_{<K}) were exact, and every level were sampled exactly, revision could not improve samples *in distribution*. It can help through:

- **(i) parallel-decoding error.** Sampling a set of tokens independently from per-token conditionals costs, per draw, the conditional total correlation of that set (Li & Cai 2025; Ben-Hamu et al. 2025, eq. 7; Li & Shen 2026). This is known theory, not ours.
- **(ii) model error and exposure bias.** Fixes include training-time corruption (Infinity, our NCM, TensorAR), student forcing (SAR) and remasking samplers (ReMDM).
- **(iii) representational error.** The tokens make a wrong future easy to express and the right one hard. Only a better representation fixes this, and revision with a better representation may then be more effective.

Upward (fine → coarse) information is useful only if the finer tokens carry information that *corrects* the coarse ones on the model's own drafts. G4 says that in our earlier setting they did not. v3 measures this as corrective information (§B4), separately from upward predictability on real codes.

v2's claim that its revision sampler was "distribution-preserving" is **withdrawn**. §B5 states what is and is not preserved, with exact tests.

### A3. Influence masks: side channel or old idea

- **Masks computed from the target video** are an unquantized side channel, and the generator would also have to produce them.
- **Masks computed from the codes** are slot-attention compositing (SAVi, PlaySlot), which is safe but not new.

The code-derived variant (Q-m) is **deferred** until a learned-query arm shows promise. Influence is *measured*: swap one token and record the extent of the pixel change.

### A4. Intervention training

1. **Extra supervision that baselines never see.** The control is **Q-randpair** (arm D):
   - pairs share the context, but the partner's whole noise table is redrawn;
   - it has the same pair loss, the same cost per step and the same number of videos as Q-swap.

   Q-unpaired from v2 is dropped as the primary control. "Same videos" and "same FLOPs" could not both hold for it (COMPUTE.md). Arm B (plain Q) serves as the no-pair reference.
2. **Composition A + B + C → D assumes additive events.**
   - Training targets are always simulator-rendered counterfactuals.
   - Composition is only a test, and only in the non-interacting world.
3. **Learned token-to-event matching.** Replaced by Locatello-style adaptive selection.
   - The midpoint rule cannot select all tokens, and it can select 339 of 340 (REVIEW_RESPONSE.md #5).
   - The guard and diagnostics are therefore redesigned (§B3).
4. **No route to real video.** Real video has no simulator pairs.
   - On real data the substitutes are temporal sparse-change pairs (Klindt et al.) or whole-concept masking (C-JEPA), labelled exploratory.
5. **Why should it improve generation?** v3 states the link precisely as the event-factorization hypothesis (§A10, §B1).

### A5. One shared transformer with a joint loss

- **Shared forward and revision objective.** Our G3 failed this way: forward CE was 1.1–4.1% worse.
  - v3 uses one any-order masked objective. Next-level prediction is a special case of it.
  - The forward-pattern cross-entropy is monitored. A forward-only control is optional in study 1 (EXPERIMENT_ROADMAP.md, arm A0).
- **Generation losses into the tokenizer.** These have known collapse modes (EOSTok, REPA-E). Training is staged and no generation loss enters the tokenizer.
- **Loss weights.** All are fixed in advance and none is swept.

### A6. RL controller: removed

There is no learnable signal yet (gate V). It returns only if some choice of *what* to revise beats random selection held out (node D5).

### A7. Evaluation targets in the proposal

The proposal's absolute targets came before any measured baseline. v3 criteria are:
- relative to matched arms;
- on validity-aware metrics whose detection limits are measured (REVIEW_RESPONSE.md);
- with coverage reported against the simulator's own ceiling.

### A8. What survives

| component | verdict |
|---|---|
| Learned query groups | **kept** as arms B, C, D. They must beat a fair residual A* (arm A) at equal bits and FLOPs |
| Influence masks | **deferred** (Q-m); influence is measured instead |
| Intervention training | **rebuilt**: adaptive swap consistency on noise-coupled pairs, with a cost-matched random-pair control |
| Integrated revision | **rebuilt** as revision *kernels* of the any-order generator. Not claimed to preserve the distribution. Compared with more forward steps and with blind regeneration at matched passes |
| Joint loss | **split** into stages |
| RL | **removed** |
| Factorial data | **kept**: noise-coupled simulator, plus held-out digit-class pairs for generalization |

### A9. The two closest papers: GAZER and RMDM

GAZER: Training-Free Semantic Correction for Autoregressive Visual Models (arXiv 2606.22550). RMDM: Representation-based Masked Diffusion Model (arXiv 2609.12382). For both, the method sections were read verbatim and the results partly from a summary (LITERATURE.md §10).

| dimension | GAZER | RMDM | R-NCM v3 (proposed) |
|---|---|---|---|
| **Representation learning objective** | none: frozen next-scale tokenizers and backbones (InfinityStar, STAR, Helios) | none aimed at dependence. A frozen pretrained text encoder (BERT / Qwen3-Embedding) gives z1. A MeanFlow map is trained to transport z1 to N(0, I) (prior alignment). The MDM is then trained conditioned on z | discrete coarse-to-fine video tokenizer trained for reconstruction, plus **single-intervention swap consistency** on noise-coupled pairs (arm C). The objective asks one exogenous event to change few tokens |
| **Token organization** | the backbone's multiscale residual token maps (spatial or spatio-temporal pyramids) | flat text tokens plus **one global continuous latent** z | 4 / 16 / 64 / 256 discrete tokens in ordered groups, learned queries (B, C, D) or residual grids (A). The coarse groups are meant to hold **events**, the finer groups their rendering |
| **Hierarchical information flow** | coarse → fine during generation. Fine → coarse only *outside the model*: a decoded preview of finer scales is judged by an MLLM, whose text cues steer the re-sampled coarse scale | one level: z → tokens, one-directional. z is fixed for the whole decode | any-order masked generator. Every token can condition on every other, coarser and finer. Fine → coarse is a measured quantity (I_up, corrective information) |
| **Generation-time revision** | yes, at a fixed schedule: rewind one scale, resample it with CFG-style cue logits (deliberately changing the distribution), regenerate everything finer | none (no remasking; z never revised) | revision kernels inside the generator: fine-to-coarse block resampling, blind regeneration and random-block resampling, at matched passes. **No external critic.** Distribution effects are measured, not assumed |
| **Training supervision** | none (training-free); an external 8B MLLM at inference | data only, plus a pretrained encoder trained on external data | data plus **interventional pairs from a simulator**, whose information content is controlled by D (random pairs) |
| **Computational efficiency** | 1.63× time vs best-of-2 at 2.0×. Peak memory 59 → 77 GB (+18 GB MLLM). Inference-only cost | about 3.6× throughput at matched GenPPL ≤ 50; good quality at fewer steps. Encoder is free at inference (z ~ N(0, I)) | tokenizer training about 2.6× cost per paired example (FLOP-matched in the comparison). Inference cost is the generator's passes only, and revision is compared with forward steps at equal passes |
| **Generalization to video dynamics** | evaluated on T2V-CompBench (action binding, object interactions): semantic composition, not physical law. Corrections are semantic ("is the object present"), judged by an MLLM | text only; no video, no dynamics | aimed directly at dynamics: stochastic events (bounces), physical legality, identity through motion, held-out digit-class pairs, then interacting objects and real video |

**What the comparison establishes.**

- **Fine-to-coarse revision at generation time is not new.**
  - GAZER revises a coarse scale after looking at finer ones, in video next-scale models.
  - Its fine → coarse signal is external and semantic: it comes from an MLLM, and the downstream scales are regenerated.
  - In our terms GAZER is *blind regeneration steered by an external critic*.
  - What GAZER does not test, and our G4 result questions, is whether the generator's own finer tokens carry information that corrects coarse errors (corrective information).
- **"A coarse latent reduces the dependence that hurts parallel decoding" is not new.**
  - RMDM conditions parallel decoding on a learned global latent for exactly this reason, citing the conditional-dependency gap.
  - Its latent is unstructured: one continuous vector from a pretrained semantic encoder, chosen for prior alignment, not dependence.
  - Any learned coarse group (our arm B) is an RMDM-like "plan". So **a gain of C over A alone would not be new**: it could be RMDM's mechanism.

### A10. The remaining architectural hypothesis

**Hypothesis H-EF (event-factorized hierarchy).**

- **Premise.** In a stochastic simulator the future is a deterministic function of the context and the exogenous draws: x_future = f(ctx, ε).
- **The ideal representation** puts each exogenous event ε_k into a small set of coarse tokens. Then the finer tokens are (nearly) deterministic given the coarse tokens and the context.
- **H-EF.** Training a discrete coarse-to-fine tokenizer with **single-intervention swap consistency** moves it toward that ideal, and does so *more than* a learned coarse plan without interventional structure (B, the RMDM-like reference) or with pair losses but no single-event coupling (D).
- **Consequences, each separately testable:**
  1. lower residual entropy of finer groups given coarser ones, and lower within-group total correlation, at equal reconstruction;
  2. better generation validity, identity and coverage at a low decoding budget;
  3. better sample efficiency;
  4. coarse event tokens that are the natural unit of model-internal revision and of local edits.

**Why it is scientifically meaningful.**

- It names the variable a coarse token should hold: an exogenous event, not a semantic summary as in RMDM.
- It names a supervision signal that targets that variable.
- It predicts **differences among arms that share the same architecture**: B, C and D are identical networks.
  - If a coarse plan alone explains the gains, B ≈ C ≈ D.
  - If pairing alone explains them, C ≈ D > B.
  - Only C > D (and C > B) supports H-EF.

**What would not be new even if it works.**

| component | prior work |
|---|---|
| the error theory | Li & Cai; Ben-Hamu et al.; Li & Shen |
| learned queries | FlexTok, VideoFlexTok |
| adaptive pair selection | Locatello et al. 2020 |
| stochastic latents for video | SVG-LP's per-frame z_t; latent action models such as Genie's [M, not re-read] |
| remasking | ReMDM, MaskGIT |
| coarse-scale rewinding | GAZER |

The candidate contribution is the **objective**, plus the **measured link** from it to generation quality and revision. It is not a new architecture component, and it is not a claim to be first to revise coarse tokens.

**Not narrowed to parallel decoding.** Consequence 1 is the mechanistic signature, but the endpoint is generation quality.
- Mechanisms M2–M7 (§B1) can each carry a positive result.
- A flat decoding-step curve rules out only M1.

---

## Part B. Revised architecture (R-NCM v3)

### B1. Objective, mechanisms and hypotheses

**Primary endpoint:** generation quality at matched compute (training FLOPs and generator passes), measured by:
- ILL (share of videos with a transition no legal trajectory explains);
- IDN (share of determinable videos with an identity swap or loss);
- COV / ceiling;
- DET (error on determined frames);
- FVD as secondary.

**Mechanisms through which a representation could improve it.** Each has its own measurement, and none gates the others.

| # | mechanism | measurement | prediction under H-EF (C vs B, D) |
|---|---|---|---|
| M1 | within-level factorization | I_within, TC_g; quality vs steps per level s ∈ {1, 2, 4} | lower TC; the gain is largest at s = 1 |
| M2 | event concentration and uncertainty modelling | residual entropy H(c_{>g} \| c_{≤g}, ctx); \|Ŝ\| and n_eff on held-out pairs; COV / ceiling | lower residual entropy of fine groups; few, event-specific tokens; higher COV / ceiling |
| M3 | sample efficiency | quality at 120k, 240k and 480k generator videos (saved checkpoints) | the gap is largest early |
| M4 | generalization | ILL / IDN on held-out digit-class pairs vs in-distribution pairs | a smaller held-out gap |
| M5 | identity preservation | IDN (swap and loss), per frame and through crossings | lower IDN |
| M6 | revision | corrective information; fine-to-coarse vs blind vs random-block revision at matched passes | fine-to-coarse > blind only if corrective information > 0 |
| M7 | control and locality | swap accuracy; LOC-o and LOC-t of coupled edits | more local edits |

**Hypotheses.**
- **H-EF** (§A10): C > D and C > B on M2 and on the primary endpoint.
- **H-Q:** B ≥ A, i.e. learned queries are no worse than a fair residual tokenizer.
- **H-R:** fine-to-coarse revision > blind > random-block at matched passes, conditional on corrective information.

### B2. Data and pools

**Simulator.** `rncm/simcoupled.py`, to be written; the interface was fixed in v2.
- SM-MNIST dynamics as in `ncm_mac/src/data.py::make_batch`.
- Every exogenous draw (video, digit, bounce index) comes from a counter-based generator keyed on (seed, v, d, k).
- E0 checks marginal equivalence with `make_batch`.

**Pairs.**
- **C (Q-swap):** exactly one draw (d, k) redrawn, with t_k inside the generated window.
- **D (Q-randpair):** the whole noise table redrawn, same context.
- 50% of FLOPs go to pairs, 50% to single videos.

**Held-out digit-class pairs (M4).** 5 of the 45 unordered distinct-class pairs never appear together in any training video, for any arm. They are fixed now, before any data exists: {0,7}, {1,8}, {2,5}, {3,9}, {4,6}. Single digits of every class still appear in training.

**Pools** (`tools/splits.py`, fresh seeds):

| pool | used for |
|---|---|
| metric_cal (7,103,557) | calibrating metric thresholds on simulator videos only |
| dev (3,142,271) | every comparison and decision |
| final | sealed; opened once per stage with a logged token, never featurized before that (FVD's I3D features included) |

Old pools (`ncm_mac` val 1234 and test 4321; `ncm_bidir` util, dev and final) are continuity anchors only.

### B3. Tensor shapes

Batch B. Clips have 15 frames: 5 context (frames 0–4) and 10 generated (frames 5–14). Every arm codes the future with 340 tokens × 10 bits.

**Arm A: residual A\*.**

| stage | shape / setting |
|---|---|
| encoder | conv `tokenizer.Encoder` → h (B, 64, 10, 8, 8) |
| quantizer | `MultiscaleResidualVQ3D`, (T, H, W) = (1,2,2), (1,4,4), (4,4,4), (4,8,8): 4 + 16 + 64 + 256 = 340 codes; VQ 1,024; EMA |
| stochastic quantizer depth | p = 0.5 |
| decoder | conv `tokenizer.Decoder` |
| loss | 10 × BCE + 0.25 × commitment |

**Arm B: learned queries Q.**

| stage | shape / setting |
|---|---|
| features | h → 640 vectors, Linear 64 → 192, plus Fourier space-time position |
| queries | 340 learned queries (B, 340, 192) in groups G0..G3 of 4 / 16 / 64 / 256 |
| query transformer | 2 layers, width 192, 4 heads; block-causal self-attention (group g sees groups ≤ g), then cross-attention to the features |
| quantizer | per-token VQ 1,024; factorized lookup 192 → 32 → 192 |
| nested dropout | p = 0.5: groups > g replaced by [DROP], g uniform |
| decoder | 640 position queries cross-attend to the 340 tokens (2 layers, width 192) → Linear → (B, 64, 10, 8, 8) → conv decoder |
| loss | as A |

**Arm C: Q-swap.** Same network as B. A pair (x^a, x^b) has pre-quantization embeddings z^a, z^b of shape (B, 340, 32).
1. δ_i = ‖z^a_i − z^b_i‖².
2. Ŝ = {i : δ_i > ½(max δ + min δ)}, Locatello's rule.
3. Tokens outside Ŝ are averaged.
4. Losses:
   - L_pair = recon(D(q(z̄ ∪ z^a_Ŝ)), x^a) + recon(D(q(z̄ ∪ z^b_Ŝ)), x^b);
   - L_swap = recon(D(q(z^a with Ŝ taken from z^b)), x^b);
   - total: 0.5 × (single-video loss) + 0.5 × (L_pair + L_swap).
5. Ŝ is a hard selection with no gradient; straight-through VQ elsewhere.

**Arm D: Q-randpair.** Identical to C, except that the partner's whole noise table is redrawn.

**Swap guard and diagnostics** (`tools/swap_select.py`; logged every 5k steps on held-out pairs, never tuned on):

| diagnostic | definition |
|---|---|
| \|Ŝ\| | distribution (5 / 25 / 50 / 75 / 95% quantiles) |
| n_eff | participation ratio (Σδ)² / Σδ², threshold-free |
| leak | share of δ mass outside Ŝ |
| overlap | typical-set Jaccard between digit-0 events and digit-1 events |
| shared dump token | the same token selected in > 90% of pairs of both kinds |

- **Degenerate pair:** \|Ŝ\| = 0, \|Ŝ\| > 85 (N/4), or leak > 0.5.
- **Technical failure:** more than 50% of held-out pairs degenerate at the end of training.
- **Collapse flag:** overlap > 0.8 or a shared dump token. It is a *finding* to report, not a failure: it means interventions were concentrated but not event-specific.
- **Information budget** (an explicit sparsity penalty or a top-k selection): not used in study 1. It becomes a pre-declared fallback (FB2) only if median \|Ŝ\| > 85 or median n_eff > 85 at the end of C's training.
  - It has two concentration controls: reconstruction non-inferiority, and per-group code usage ≥ 50% of B's.

**AO generator (all arms).**

| stage | shape / setting |
|---|---|
| context | frames 0–4 → frozen conv encoder → 320 tokens |
| concepts | 340 positions: code embedding (1,024 + [MASK]) + group embedding + index embedding |
| backbone | 8 layers, width 320, 8 heads, bidirectional over 660 tokens; 9.8M block parameters; 17.4 GFLOP per forward |

Training masks, with probabilities fixed in advance:
- 50% forward pattern: groups < g visible, group g masked at r ~ U(0, 1] (cosine), groups > g masked;
- 35% any-order;
- 15% single group;
- 10% of visible codes corrupted uniformly at random.

Loss: cross-entropy at masked positions.

Checkpoints are saved at 120k, 240k and 480k videos (M3).

### B4. Information diagnostics (M1, M2, M6)

Estimated with one small AO probe per tokenizer: 2 layers, width 192, trained on held-out *real* codes with random masks, so that every conditional below is one masking pattern of the same network. For a token i in group g, with the context always visible:

| term | definition | meaning |
|---|---|---|
| I_within(i) | H(c_i \| c_<g) − H(c_i \| c_<g, c_{g,−i}) | dependence inside the group |
| I_up(i) | H(c_i \| c_<g, c_{g,−i}) − H(c_i \| c_{−i}) | information from finer groups |
| TC_g | Σ_{i∈g} H(c_i \| c_<g) − H(c_g \| c_<g) | the per-draw KL cost of decoding group g fully in parallel. Estimated by the chain rule over a random order within the group (8 orders averaged) |
| R_g | H(c_{>g} \| c_{≤g}, ctx) | residual entropy of everything finer than g; H-EF predicts it is small for g = 1 |

D_g of v2 equals I_within + I_up, and is no longer used.

**Probe error model.** Every entropy above is estimated by a held-out cross-entropy CE = H + gap, gap ≥ 0.
- A difference of two CEs is I + (gap_a − gap_b), so it is **not a bound**, and the bias can have either sign (`tools/info_terms.py`: negative estimates on independent tokens with 200 training samples).
- Mitigations:
  - (1) one network, all conditionals (the gaps are correlated);
  - (2) probe capacity and data fixed across arms;
  - (3) a null calibration: the same probe trained on codes with group members permuted across videos (true I_within = 0), and the arm's estimate reported minus this null;
  - (4) only **between-arm differences** of the same estimate are interpreted, never absolute values;
  - (5) the step-curve check (M1) is the behavioural confirmation, because probe numbers alone do not show an effect on generation.

**Corrective information** (M6; upward predictability ≠ correction):
- On the dev pool's **determined** contexts, draft with forward s = 1.
- For each coarse token where the draft code differs from the tokenizer's encoding of the true future (the oracle code):

  CI = E[ log p(c_oracle | everything else in the draft) − log p(c_oracle | c_<g, ctx) ]

- CI > 0 means the generator's own finer tokens move probability toward the correct coarse code.
- I_up on real codes can be large while CI ≈ 0: finer tokens generated *from* a wrong coarse code tend to agree with it. G4 suggests this is what happened before.

### B5. Revision kernels: what is and is not preserved

**Notation.** A kernel picks a block B by a selection rule, masks it, and resamples it from the model. The model's conditionals are q(c_i | c_{−B}) for i ∈ B.

**Facts** (exact; `tools/gibbs_exact.py`, `tests/test_gibbs_exact.py`):

1. **Single-site resampling** (\|B\| = 1) from exact, consistent conditionals, with a selection rule that does not depend on the current value of the site, leaves the joint invariant.
   - The precise condition: the probability of choosing B may depend on c_{−B} but not on c_B (tested both ways).
2. **Parallel block resampling** (\|B\| > 1, each token from its own marginal) has a one-step error from the target π of exactly E_{c_{−B}} TV(π(c_B | c_{−B}), Π_i π(c_i | c_{−B})).
   - That is at most √(TC_B / 2) by Pinsker, and zero iff the block is conditionally independent.
   - After R steps from μ_0: ‖μ_R − π‖ ≤ ‖μ_0 − π‖ + R·ε.
   - Two-object toy: parallel pair resampling settles at TV 0.63 from π, starting from a parallel draft at 0.70. It barely repairs the very error it is meant to fix. Single-site resampling reaches 0.07 after 16 sweeps.
3. **State-dependent selection that looks at the resampled values** (lowp, ReMDM's confidence schedule) is biased in general: stationary TV 0.21 in the toy.
   - A Metropolis–Hastings correction with acceptance min(1, w_i(x′) / w_i(x)) removes the bias (tested). Its cost is one extra probability evaluation per move.
4. **Learned conditionals need not be consistent** (Goyal et al. 2022). The pseudo-Gibbs chain then has a stationary distribution that depends on the scan order, and it equals neither "the model" nor the data.

So no v3 sampler is claimed to preserve the model's joint. They are approximations whose effect is measured.

**Samplers in study 1** (all at matched generator passes):

| sampler | definition |
|---|---|
| forward(s) | s ∈ {1, 2, 4} steps per group |
| **f2c(R)** | after forward s = 1: R rounds. Each round resamples a random block of b = 2 tokens from G0 ∪ G1, given all other tokens (finer ones included), then resamples a random 1/8 of each finer group given everything. Selection is random (fact 1); b is small (fact 2) |
| **blind(R)** | as f2c, but the finer groups are re-masked *before* the coarse block is resampled, then regenerated forward. No upward information; this is GAZER's structure without a critic |
| **rand(R)** | as f2c, with the block drawn from all groups uniformly. Controls for "more compute anywhere" |

**Empirical distribution-preservation checks** (in every revision evaluation):

1. **Real-code start.** Run the kernel from tokenizer encodings of real dev videos (a sample from the data distribution). Record the drift of ILL, IDN, code-usage histograms and spread over R ∈ {0, 4, 8, 16}. With a perfect model and an exact kernel the drift is 0; the drift bounds model plus kernel error.
2. **Two-start agreement.** The statistics after R rounds from the forward draft and from real codes must converge. Persistent disagreement means slow mixing or a biased kernel.
3. **Diversity guard.** COV / ceiling and the spread ratio must not fall over R.
4. **Block size.** b = 1 vs b = 2 at matched passes. A difference is evidence of parallel-block error.

### B6. Tokenizer diagnostics

| diagnostic | definition |
|---|---|
| influence map | per token, 8 random code replacements: changed-area fraction, temporal extent, share inside the most affected digit's track (from the physics-ordered tracker) |
| swap accuracy | on 4,096 held-out coupled pairs: error of the changed digit after t_k, change of the other digit, change before t_k |
| composition | on held-out quadruples (non-interacting world only) |
| reconstruction | dev PSNR, rFVD, per-group code usage, reconstruction from groups ≤ g |

### B7. Claims by outcome

| outcome | claim |
|---|---|
| H-EF supported (C > D, C > B on M2 and on the endpoint) | interventional event alignment in a discrete hierarchy improves generation, with the mechanism measured. Then confirmation (3 seeds), interacting objects, real video |
| C ≈ D > B | pair supervision helps, but single-event coupling is not the reason. This is a data or regularization effect; report it honestly |
| B ≈ C ≈ D > A | learned coarse groups beat a residual hierarchy. That is an RMDM-like plan effect in video, a useful but modest finding (C4) |
| nothing beats A | negative result, plus the validated evaluation protocol |
| f2c > blind with CI > 0 | model-internal fine-to-coarse correction exists where GAZER uses an external critic |
| f2c ≈ blind | revision reduces to regeneration; GAZER-style critics are the only route, which is not our contribution |

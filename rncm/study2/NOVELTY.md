# Study 2: novelty assessment and the defensible gap

Based on LITERATURE.md (read status is tagged there) and AUDIT.md (Study 1 evidence). "Not found" means not found in the papers read and the searches run on 2026-12-25. It does not mean "does not exist".

## 1. What is not ours, whatever happens

| idea | prior work that already does it |
|---|---|
| level-parallel coarse-to-fine generation, one pass per level | NCM (text); VAR / HMAR (images); ResTok + HAR (level-parallel after an AR prefix, images) |
| learned-query / register tokens with coarse-to-fine order from nested dropout | FlexTok (images), **VideoFlexTok (video, ICML 2026)**, One-D-Piece, DetailFlow; LARP (holistic video queries, no order) |
| variable token budget at generation time | FlexTok, VideoFlexTok (chosen by the user); ElasticTok, AdapTok, EVATok (chosen by the tokenizer) |
| a tokenizer trained so its codes are easy for a generator to predict | LARP (prior NLL), CRT (causal ℓ2 regularizer), RecaP (choosing among codes), EOSTok (NTP loss) |
| decoding the generator's predictions inside tokenizer training | **EOSTok's APR loss** (teacher-forced continuous predictions, images, flat 1D) |
| a decoder made robust to, or aligned with, generator errors | **RobusTok** (neighbour-swap perturbation + decoder post-training on generated latents with paired targets), **SAD** (decoder aligned to generated latents, unpaired, feature space), l-DeTok (latent denoising), HiTokSR (decoder fine-tuned on top-k generator samples) |
| a generator trained so later levels are robust to errors in earlier ones | NCM conditioning corruption, **Infinity BSC** (flip earlier bits, re-quantize the later target), **DetailFlow self-correction** (perturb a group, train later groups to correct), SAR (student forcing across scales) |
| trained revision of already-generated tokens | GRN (random re-masking of any position), Token-Critic (critic-selected re-masking), GAZER (rewind one scale, external critic), ReMDM |
| intervention / swap consistency for disentangled tokens | Locatello et al. 2020; Study 1 C/D (failed) |

**Consequence.** None of these is a contribution by itself. A combination of them is not a contribution either, unless the combination produces an effect that the closest single precedent cannot produce, and an experiment demonstrates that effect.

## 2. What Study 1 adds that the literature does not have

The items below come with Study 1's limitations: one seed, exploratory, dev pool only. Items 1–2 are from AUDIT.md F7 / F8 (audit analyses A2 / A3).

1. **A controlled tokenizer comparison inside one fixed level-parallel video generator.**
   - The learned-query hierarchy (B) roughly halves illegal motion relative to a residual multiscale tokenizer (A) at an equal token count.
   - At matched reconstruction quality, B still generates better (B's 84-token prefix vs A's 340 tokens).
   - The ResTok paper states that no such controlled comparison exists in the image literature. VideoFlexTok's ablations change several factors at once. [S]
2. **A mechanism candidate that no paper reports.**
   - In B, once the fine level is present, the decoded video is almost insensitive to the coarse codes. Substituting the generator's coarse codes, or random codes, into the true code set changes the decoded video by less than 0.01 px in position.
   - In A, coarse errors are additive, and they **accumulate across levels**: A's full generated position error (2.73 px) exceeds any single-level substitution (≤ 1.79 px). B's full error (2.01 px) is close to its level-3 substitution alone (1.90 px).
   - B's actual level-3 generator errors are also far milder than random errors at the same positions (1.90 vs 5.45 px). For A the gap is small (1.79 vs 2.61 px).
   - Hypothesis (H-OVR): **in a hierarchy where the finest level is a complete re-description (override) rather than an additive residual, errors in coarse decisions do not propagate to the output.** The coarse levels then act as a plan the generator conditions on, and finer levels can repair them.
3. **Level-parallel generation with one pass per level is free here** (fwd1 = fwd4 in every arm). This was already known in kind (NCM, VAR).
4. **Cross-entropy ranks tokenizers in the opposite order to generation quality.** Consistent with CRT's observation that validation loss predicts gFID only at fixed steps, and with RecaP's code synonymy.

## 3. Candidate contributions, judged against the closest precedent

### C1 (recommended central direction). Repairable hierarchical video tokens and generation

**Claim to test.** A hierarchical learned-query video tokenizer whose finest level fully re-describes the content (override composition), combined with a level-parallel generator trained to repair upstream errors, produces generations whose validity (motion legality, identity, coverage) is robust to coarse-level mistakes. An additive residual hierarchy cannot do this, even when trained with the best published later-level self-correction (Infinity-BSC-style re-quantized targets for A; DetailFlow-style perturbed-group training). This holds at equal tokens and compute, and the coarse prefix stays usable for early stopping.

**This is how Study 2 can pursue "reconsider earlier decisions using finer information" without repeating H-R.** The finer level repairs the coarse decision in the *output*. An optional explicit upward step (C3) re-writes the coarse codes only where an early stop needs them to be correct.

**Closest precedents and their exact overlap.**

| | Infinity BSC | DetailFlow self-correction | ResTok + HAR | VideoFlexTok | C1 |
|---|---|---|---|---|---|
| composition across levels | additive residual | additive in resolution | residual inside a 1D tokenizer | causal registers; decoder uses the prefix | **override**: finest level complete; coarse levels decodable alone via nested dropout |
| how later levels respond to earlier errors | compensate the residual of a flipped prefix | correct later groups given a noisy group | none | none | **repair**: trained with corrupted coarse conditioning, target = the clean finest level (and decoded validity) |
| can the repair fix *global* errors? | limited by the residual codebooks [I] | authors: later tokens "lack the capacity to rectify global errors" [S] | — | — | yes by construction if H-OVR holds (to be measured) |
| generation | next-scale AR | grouped parallel | level-parallel | AR token by token | level-parallel, one pass per level |
| modality / evaluation | images | images | images | video, FVD | video with exact physical-validity metrics, then BAIR |

**What would show a meaningful advance.**
- (a) A **repair curve**: decoded validity against the magnitude of injected coarse errors, at equal compute, for C1 vs A+BSC vs B-without-repair-training vs DetailFlow-style training.
- (b) A gain in generation validity over the strongest of these, with ≥ 3 seeds per arm.
- (c) Both effects surviving in the harder simulator (STAGES S2-6) and, if approved, on BAIR.

**What would falsify C1.**
- (i) The attribution stage shows that B's gain over A comes from capacity or A's temporal-grid handicap, and an override-vs-residual swap within the same architecture (B_res vs B) makes no difference.
- (ii) Repair training yields no validity gain beyond the 10% corruption training Study 1 already used.
- (iii) A+BSC repairs as well as C1.
- (iv) The effect disappears across seeds or in the harder simulator.

### C2 (complementary). Consequence-aligned decoders and tokenizers for multiple valid futures

**Claim to test.**
- Training the decoder, and optionally the representation, on the generator's *realistic level-wise errors* improves generation beyond what perturbation-based robustness (RobusTok-style) and unpaired alignment (SAD-style) achieve.
- The decoder target is the **nearest physically valid future** from a set of simulated futures, not the recorded future.
- Whether the gain is representational is settled by a *decoder-swap* control.

**Closest precedents and their exact overlap.**
- **RobusTok** already does "decoder post-training on generated latents". It pairs them with the recorded source image, which penalises legitimate alternative futures.
- **SAD** already argues that perturbations do not resemble generator errors, and trains the decoder on generated latents with unpaired, distribution-level targets. It explicitly "cannot repair wrong structure".
- **EOSTok's APR** already decodes generator predictions inside joint training.
- **What would be ours:**
  - a hierarchical, level-parallel error model;
  - set-valued validity targets (synthetic domains only; for real video the target falls back to a SAD-style distribution match, so this part does not transfer to unlabeled video);
  - the representation-vs-decoder-vs-generator-vs-compute attribution.
- Honest assessment: **C2 alone is incremental** over RobusTok + SAD + EOSTok. It becomes a contribution only if (a) set-valued targets beat paired and unpaired targets on legality *and* coverage, or (b) representation-level training beats decoder-only adaptation under the decoder-swap test.

**What would falsify C2.**
- A decoder fine-tuned on clean codes for the same steps matches it (compute control).
- RobusTok-style or SAD-style adaptation matches it.
- The decoder-swap control removes the gain, meaning it is decoder-only and therefore already covered by RobusTok and SAD.

### C3 (conditional, low prior). Learned upward revision

**What is not taken.** No paper read revises **coarser** codes with a mechanism trained on **finer**-level drafts.
- GRN re-masks any position at random, with no levels.
- GAZER uses an external critic.
- Token-Critic is flat.

**Why the prior is low.**
- (a) Study 1's pass curve is flat, so a revision that uses only the model's own conditionals has little parallel-factorization error to remove (ARCHITECTURE.md §4.1).
- (b) The project's own learned value gate failed before (ncm_bidir gate V, AUROC 0.52).
- (c) In an override hierarchy (C1) the coarse codes barely affect the output, so revising them matters only for early stopping.

**When to pursue it.** Only if STAGE S2-1's controlled test, or the best-of-N headroom with a critic that beats AUROC 0.7, shows room for improvement (DECISION_TREE.md).

### C4 (supporting, not a contribution by itself). Attribution and evaluation protocol

These would be a methods section, not the paper's contribution:
- single-difference ablations between residual and learned-query hierarchies at equal tokens;
- a generator-ceiling decomposition;
- metric validity on degraded videos;
- latency measured, not assumed.

### Not recommended as a contribution

- **Adaptive depth.** The oracle bound from Study 1's own samples is small: ILL 0.36 → 0.30 for B, against 0.19 from best-of-2 sampling noise alone, with ≤ 11% compute saved (AUDIT.md F9). ElasticTok, AdapTok and EVATok occupy the tokenizer side. Revisit only if the harder simulator changes the oracle bound.
- **Swap / intervention tokens.** Failed in Study 1 (D-TECH); no new justification.

## 4. The paper this could become, if the evidence comes in

**Working title.** "Repairable hierarchies: why learned-query multiscale tokens make parallel video generation robust, and how to train them to be".

**Claims, conditional on Study 2 outcomes.**
1. In level-parallel discrete video generation, the residual multiscale hierarchy accumulates coarse-level generation errors in the output; an override hierarchy does not (attribution with ≥ 3 seeds, single-difference ablations).
2. Training the generator to repair corrupted coarse conditioning, and the decoder to map realistic finest-level errors to the nearest valid future, improves physical legality and identity at equal tokens and compute. The gains exceed published later-level self-correction (BSC- and DetailFlow-style) and decoder adaptation (RobusTok- and SAD-style) baselines.
3. The coarse prefix remains a usable early-stopping representation.
4. The effects survive a harder physics simulator and, with approval, BAIR.

**Evidence needed before claiming.** See EXPERIMENT_ROADMAP.md §0, "claim gates":
- seeds;
- a fresh confirmation pool;
- baselines reproduced at equal compute;
- measured latency;
- generalization beyond two digits.

# R-NCM v3: possible contributions, kept separate by kind

None of these is established. In v3, novelty is judged separately for the **architecture**, the **training objective** and the **evaluation protocol**. A mechanism is not called novel merely because the exact combination or terminology did not turn up in a search.

## What is not ours, whatever the outcome

| idea | prior work |
|---|---|
| The parallel-decoding error equals the conditional total correlation of the tokens decoded together, with bounds and schedules built on it | Li & Cai 2025; Ben-Hamu et al. 2025 (EB-Sampler); Li & Shen 2026 |
| Masked-model conditionals are not a valid Gibbs sampler; MH correction | Goyal et al. 2022 |
| Conditioning parallel decoding on a learned latent to reduce that dependence | RMDM 2026 (text, global continuous latent) |
| Within-scale masked refinement after next-scale prediction | HMAR 2025 |
| Rewinding and re-sampling a coarse scale after previewing finer ones, in next-scale video models | GAZER 2026 (external MLLM critic) |
| Remasking samplers; confidence-based remasking | ReMDM; MaskGIT; Token-Critic |
| Learned-query tokenizers with nested dropout | FlexTok; VideoFlexTok |
| Adaptive selection of changed latents from weakly supervised pairs | Locatello et al. 2020 |
| Interventional or interchange training of representations | IIT; C-JEPA |
| Stochastic latent variables that carry the randomness of video | SVG-LP; latent action models such as Genie's [M] |

## Candidate contributions

### C1. Objective: interventional event alignment for discrete hierarchical video tokens (H-EF)

**Claim.**
- Single-intervention swap consistency on noise-coupled pairs makes a coarse-to-fine discrete video tokenizer place each exogenous event in a few coarse tokens.
- Finer tokens then become nearly determined by coarser ones: lower residual entropy R_g and lower within-group TC.
- This improves generation quality at matched compute (validity, identity, coverage), beyond what a learned coarse plan (B, RMDM-like) or pairing without single-event coupling (D) gives.

**Kind of novelty.** A **training objective** and its **measured mechanism**. The architecture is not new: learned queries, VQ and an any-order masked generator all exist.

**Evidence needed.**
- Study 1: C promoted over B and D, with the R_1 / TC_1 signature.
- S2: supported with 3 seeds.
- S3: holds with interacting objects.
- Real video: only through exploratory substitutes.

**Risk.**
- **Medium.** The closest work, RMDM, conditions on an unstructured global latent from a pretrained encoder.
- **Unverified ([M]):** SVG-style and latent-action models also isolate stochastic variables. Event-aligned *discrete hierarchical* tokens trained by coupled interventions were not found. Latent-action and object-centric video work must be re-searched before any claim.

### C2. Model-internal fine-to-coarse correction (H-R), conditional

**Claim.** The generator's own finer tokens carry corrective information about wrong coarse codes in its drafts (CI > 0), and fine-to-coarse block revision beats blind regeneration at matched passes.

**Kind of novelty.** At most a **finding about where correction information lives**.
- The mechanism (coarse rewind after a fine preview) is GAZER's, with the critic replaced by the model itself.
- Remasking is ReMDM's.

**Risk: high.**
- Our G4 (full ≈ blind) predicts failure.
- If CI ≈ 0, the claim is dropped and reported as a negative result, complementing GAZER's need for an external critic.

### C3. Evaluation protocol: validity-aware, ceiling-normalized, with measured detection limits

**Claim.** The protocol scores generated futures in stochastic worlds without penalizing valid alternatives, and states the limits of every instrument:
- legality minimax over the simulator's state graph;
- swap-sensitive identity from a whole-frame fit of both glyph assignments;
- physics-ordered tracking;
- coverage normalized by the simulator-vs-simulator ceiling at matched sample counts;
- noise-coupled edit locality.

It also documents three shortcuts that miss real failures:
- an unordered identity classifier is blind to swaps;
- a distance-moved tracker mis-orders 8% of frames;
- raw coverage targets are unreachable at practical K.

**Kind of novelty.** An **evaluation protocol**. The ingredients exist (Twin Rollouts formalism, CausalCascade, energy distance); the measured limits and ceilings are the contribution.

**Risk:** low–medium. The claim is narrow.

### C4. Measurement: residual vs learned-query discrete tokens for video generation at equal bits

B vs A, with fair stochastic depth on both sides. **Kind of novelty:** a careful comparison; FlexTok, VideoFlexTok and InfinityStar are adjacent. **Risk:** high. It is a useful result, not a headline.

## Paper options by outcome

| outcome | paper |
|---|---|
| C1 through S2 and S3 (with C3) | event-aligned discrete hierarchies for stochastic video generation. Main conference, if the real-video substitutes are at least non-inferior |
| C1 at the tokenizer level only (R_1 / TC_1 lower, no generation gain) | representation-learning workshop paper, with the negative generation result reported |
| C2 supported | short paper or a section: internal vs external critics for coarse revision |
| C3 only | datasets and benchmarks track, or a workshop, with our negative results as case studies |

## Remaining limitations, whatever the outcome

- Intervention pairs need a simulator. On real video only weak substitutes exist.
- 64×64 resolution, short clips, 10–20M-parameter models. External anchors (MAGVIT, MaskViT) are out of reach at this scale.
- Validity metrics exist only where a state oracle exists. Morph detection is weak (29%), and faults within about 4 px of a legal trajectory are invisible.

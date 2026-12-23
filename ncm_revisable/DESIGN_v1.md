# Revisable hierarchical NCM: design for a small proof of concept (for review; nothing trained or built)

Written 2026-12-21, after the few-step and PhaseLock experiments (`errorsource/results_fewstep/REPORT.md`, `errorsource/results_phaselock/REPORT.md`).

## 0. What was found locally, and a blocker

**Previous NCM experiments are not on this machine.**
- The repository (local, `origin` and `upstream`, all branches) has no NCM model code, training code or synthetic dataset.
- "NCM" appears only as:
  - the Mac folder name of this repository (`ncm2/`);
  - the name of a Python environment used read-only in `bottleneck/exp1/tiny.py`.
- The I: drive and the user folder have no other NCM folder.

**Needed from you:** where the earlier NCM code and data live, and what "NCM" stands for in them. I have not guessed. Section 3 marks where they would plug in.

**What can be reused from this repository:**

| asset | where | reuse |
|---|---|---|
| Wan 2.1 1.3B loader, official UniPC, CFG loop, clean-latent estimate capture | `errorsource/gen_fall.py`, `step2_predict.py` | Phase 2 (transfer test on the real model); probes of when structure forms |
| VAE encode/decode with verified checks | `errorsource/recon.py` | latent-level experiments; oracle reconstructions |
| Colour-segmentation tracker, event frame, path metrics | `errorsource/measure.py`, `measure_v2.py`, `src/track.py` | exact on synthetic renders (known colours, plain background); partial on real video |
| Physics-IQ real clips (fall, roll, duck), take 1 | `data/videos/` | the real-world check in Phase 2 |
| Restart, permanence, count, identity and event-time measures | `src/motion.py`, `src/outcomes.py`, `PLAN.md` definitions | evaluation definitions, already validated against blind labels |
| Pre-registration and blind-scoring workflow | `fewstep_criteria*.md`, `scores.md` | the same process |
| Few-step / PhaseLock / 50-step generations with saved latents | `errorsource/results_*` | Phase 2 baselines, no regeneration needed |

There is no synthetic dataset to reuse. A procedural one is proposed below. It is cheap: CPU only, seconds per thousand clips.

## 1. Question and hypothesis

**Question.** In a generator that represents a video at three levels, does letting lower levels revise the higher-level concepts during generation reduce physical errors? The comparison is against fixed coarse-to-fine generation **with the same weights, data and compute.**

| level | contents |
|---|---|
| L3, concepts | per object: category, colour, release time and position, initial velocity, and event times (impact, bounce, rest) |
| L2, structure | per frame: low-resolution object masks / boxes (layout) |
| L1, appearance | per frame: pixels |

- **H1 (primary):** at equal model calls, revisable generation has fewer physical violations than fixed coarse-to-fine generation.
- **H2:** the gain comes from feedback, not from the extra randomness of re-sampling. Revisable generation beats a control that re-samples L3 equally often but cannot see L2/L1.
- **H3 (secondary):** a three-level model reaches a given violation rate with fewer model calls than a flat pixel model. This is the efficiency claim.

**Why this is not already settled.** Revision with feedback has precedents:
- re-noising and resampling to repair inconsistencies (RePaint; Restart sampling);
- layout-then-image generation with self-correction (SLD, LLM-grounded video diffusion);
- a model's own motion prediction used as guidance (VideoJAM);
- independent noise levels per token, which allow any schedule (Diffusion Forcing).

Our own results so far:
- **Few-step generation** (`results_fewstep/REPORT.md`): it already produces the same failures (objects appearing, ball becoming block), and 2-step output is unreadable at our schedule.
- **PhaseLock** (`results_phaselock/REPORT.md`): it removed one seed's failure that the compute-matched run kept. With 3 seeds, and a prior that is visually empty, we cannot say whether this is motion guidance or just an early perturbation.

Both point the same way. Any revision method needs a control that applies the same amount of change *without* the information, which is why H2 and S-revise-blind are in this design.

None of these, to my knowledge, compares feedback-driven revision of a concept level against fixed coarse-to-fine generation at matched compute, on physics errors. That is a recollection, not a search result: the citations are from memory and must be checked before any claim of novelty. Our measurements so far say structure is fixed in the first ~20% of steps and never repaired. PhaseLock's own limitation note says the same for an implausible prior. Both say revision is the missing ingredient worth testing.

## 2. Smallest meaningful proof of concept

### 2.1 Data: procedural "drop world" (new; CPU; unlimited; exact ground truth)
- **Image:** 64x64 px, 16 frames at 15 fps; plain grey wall, white cushion floor, side view.
- **Objects:** 1–3 per clip. Categories ball or block; colour from 4. Each released at a random time (frame −4 to 6), height and small horizontal velocity.
- **Physics:**
  - gravity in pixel units, matched to the real clip's scale (a 6.7 cm ball, real fall speed);
  - bounce with restitution 0.3–0.7;
  - friction; settling;
  - blocks do not bounce;
  - object–object contact, solved with a small 2D rigid-body step.
- **Optional occluder bar** in 30% of clips, for permanence.
- **Ground truth saved per frame:** each object's id, category, colour, position, velocity, contact flag and mask. That fills L3 and L2 exactly.
- **Conditioning text:** a structured scene description, e.g. "ball, orange, left, dropped; block, blue, right, dropped". One-hot fields are used rather than a text encoder, to stay small.
- **Splits:** train 200k clips (generated on the fly); validation 2k; test 2k, plus a held-out **composition** test (object combinations and release orders not seen in training).

### 2.2 Model: one joint transformer, three token streams
- **Tokens:** L3 ~3 objects x 8 values → 3 tokens; L2 16 frames x 4x4 patches of 16x16 masks → 256 tokens; L1 16 frames x 8x8 patches of 64x64 RGB → 1024 tokens. Total about 1,300.
- **Model:** about 20M parameters, 8 layers, width 384. Full attention with level and time embeddings. Fits a TITAN RTX in FP16 mixed precision with a batch of about 32.
- **Training: flow matching** (as Wan uses), with an **independent noise level per level**, as in Diffusion Forcing applied per level rather than per frame. One trained model can then run any schedule: cascade, simultaneous or revisable. **The comparison between schedules is therefore at identical weights.**
- **Level noise sampling:** 1/3 of examples independent uniform; 1/3 ordered (L3 least noisy, L1 most noisy, as a cascade sees); 1/3 equal. This prevents the model from learning only one regime.
- **Loss:** velocity MSE per level. Weights are set by token-count normalisation and fixed before training. No auxiliary physics loss in the PoC, so that any gain is attributable to the schedule.

### 2.3 Inference schedules (same weights, same number of model calls N, e.g. N = 24)

| name | schedule | allows revision |
|---|---|---|
| **S-cascade** (fixed coarse-to-fine) | L3 denoised fully first (N/3 calls), then frozen; then L2 given L3; then L1 given both | no |
| **S-joint** (horizontal) | all levels denoised together on one schedule | only implicitly |
| **S-revise** (proposed) | as cascade, but after each L2/L1 block, L3 (and L2) are partly re-noised to sigma_r and denoised again while seeing the current lower levels | **yes, via feedback** |
| **S-revise-blind** (control for H2) | same re-noising and number of calls, but L2/L1 are masked (set to pure noise) when L3 is re-denoised | re-sampling without feedback |
| **S-oracle-L3** (upper bound) | ground-truth L3, then L2, L1 | – |
| **Flat** (separate model for H3) | pixel-only model with the same parameter count and the same training FLOPs, run at N and 2N calls | – |

- sigma_r and the re-noise period are fixed before training at one value: sigma_r = 0.5, every N/6 calls. **No sweep.**
- An optional pre-registered sensitivity check at 2 more values is reported only as a robustness check.

### 2.4 Evaluation (fixed before training)
All measurements come from the generated **pixels** (L1), read by the exact colour tracker. The model's own L3/L2 output is not trusted.

| measure | definition | the tracker check |
|---|---|---|
| spontaneous appearance / disappearance | an object appears or vanishes, other than at a frame edge or behind the occluder | `src/outcomes.py` count / permanence |
| identity change | category (ball/block shape test) or colour class changes | |
| free-fall violation | residual of a quadratic fit to y(t) between release and contact > 0.5 px RMS, or fitted g outside ±25% of the true g | |
| penetration / hovering | bottom edge below the floor by > 2 px, or unsupported and still for ≥ 3 frames | |
| event completion | fall, impact, bounce (balls with restitution > 0.4), rest within the clip | from ground-truth timings of the conditioning |
| condition adherence | the requested objects present with the right category and colour | |
| level consistency | the tracker's L1 path vs the model's own L3 trajectory (reported, not a success criterion) | |
| quality | per-frame MSE to the clean render of the tracked states; sharpness | |
| cost | model calls, FLOPs, wall clock | |

- **Primary metric:** the share of clips with ≥ 1 physical violation (appearance, disappearance, identity, free fall, penetration, hovering), on the 2k test set and the composition test set.
- **H1 is supported if** S-revise minus S-cascade ≤ −5 points on the composition test, with the bootstrap 95% interval below 0, in all 3 training seeds' direction.
- **H2 is supported if** S-revise also beats S-revise-blind by ≥ 3 points, interval below 0.
- **Negative result:** the interval includes 0 or favours the cascade. It is reported as such. A null H1 still tells us whether this toy world needs revision at all; the oracle bound shows how much a perfect L3 would help.

### 2.5 Compute budget (TITAN RTX, 20 GiB cap)
- Data generation: CPU, about 1 minute per 100k clips (numpy renderer).
- Training: 20M-parameter joint model, about 1,300 tokens, batch 32, FP16. My estimate is about 0.25 s per step, so 30k steps is about 2 hours. A flat model at matched FLOPs takes about 2 hours.
- **The smallest meaningful run is 1 seed of each model: about 4 GPU hours.** Then 2 more seeds for the H1/H2 tests: 8 more hours.
- Evaluation: 2k clips x 6 schedules x 24 calls, about 20 minutes.
- **Before any training, a 90-minute go/no-go pilot** (5k steps, one seed), to check:
  - the model learns all three levels (validation loss falls on each);
  - S-cascade produces trackable clips;
  - the tracker is exact on ground-truth renders (precondition: 0 errors on 500 clean clips).

### 2.6 Phase 2 (only if H1 holds): transfer to Wan 2.1 1.3B, inference only
No training of Wan. Represent L3 by per-object trajectories extracted from the model's own early clean-latent estimates, with the existing decoding and tracker. Revise by re-noising the latent at the frames where tracked pixels and the trajectory disagree, a RePaint-style step with the existing UniPC loop. Compare with the 50-step baseline, PhaseLock and compute-matched unguided runs on the falling-ball prompt (more seeds), using the same blind rubric. This connects the toy result to the failures we measured.

## 3. Risks and confounds

| risk | effect | mitigation |
|---|---|---|
| The toy world is too easy, so all schedules are near zero violations | no signal | composition split; up to 3 objects; occluder; check S-cascade's rate in the pilot (needs ≥ 10%) |
| Re-noising helps only through extra randomness | false H1 | S-revise-blind control (H2) |
| Unequal compute | false H1/H3 | equal model calls; FLOPs counted per schedule |
| The model ignores L3 (learns to generate L1 alone) | revision has nothing to act on | report the L3 → L1 consistency; oracle-L3 bound must beat S-joint |
| Errors in the tracker | wrong metric | exact on synthetic renders; precondition test |
| Overfitting the schedule to the test set | optimistic result | sigma_r and the period fixed before training; one optional pre-registered sensitivity check |
| Earlier NCM work changes the design | wasted effort | **blocked until you point me to it** (section 0) |

## 4. Decisions needed from you
1. Where the earlier NCM experiments are, and whether their concept representation should replace L3/L2 here.
2. Approval of the drop-world dataset (new code, CPU only) and of the 90-minute pilot.
3. Whether H3 (efficiency vs a flat model) is in the first round or later; it adds about 2 GPU hours per seed.

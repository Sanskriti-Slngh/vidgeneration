# PhaseLock baseline: plan and criteria (recorded before any PhaseLock or compute-matched video was generated)

**Evaluation:** the same rules as the few-step experiment, unchanged:
- `fewstep_criteria.md` (SHA-256 643F6324…), with
- `fewstep_criteria_amendment1.md` (SHA-256 5C301476…).

Those cover readability, object count and persistence, identity, motion, the verdict, prompt mismatches, visual quality, cost, and event completion (I).

## Conditions (3 seeds each, the same initial noise per seed)

| condition | transformer calls | source |
|---|---|---|
| 50-step baseline | 100 | existing `results_gen_fall` (not rerun) |
| 2-step | 4 | `results_fewstep/n2` (also the PhaseLock prior) |
| PhaseLock (2-step prior + 50 guided steps) | 104 | `results_phaselock/phaselock` |
| Unguided, compute-matched: complete 52-step run | 104 | `results_phaselock/matched52` |

## Published parameters, fixed
- K_few = 2, K_full = 50, λ0 = 0.05, k_start = 0, k_end = 25.
- λ decays linearly to zero at k_end.
- No normalisation of the delta, and the prior is not re-noised.

No sweep, and no change after seeing results.

## Applicability check (recorded, not tuned)

| aspect | status |
|---|---|
| model | The paper uses Wan 2.1 14B image-to-video; we use Wan 2.1 1.3B text-to-video. Both use the same Wan 2.1 VAE, so a latent frame and λ0 have the same scale. |
| conditioning | The paper anchors frame 0 to a real image; ours is generated. The update leaves frame 0 alone either way, but here frame 0 is not fixed by anything. This is a **deviation**: T2V performance under PhaseLock is not reported in the paper. |
| solver | The paper does not name its solver for Wan ("official defaults"). We use the official UniPC. The guidance is applied to the latent after each solver step, so the multistep corrector treats the guided latent as part of the trajectory. |
| guidance (CFG) | The paper does not say how classifier-free guidance interacts with PhaseLock. CFG 6 is used in every run, prior included, exactly as in the baseline. |

## Technical validation (stop on failure)
- Correct transformer and VAE hashes.
- The prior is the 2-step run of the same seed and settings.
- The step-0 estimate matches the 50-step run's (relative difference ≤ 1e-4).
- Finite latents.
- Memory under the 20 GiB cap.

## Comparisons, per seed and pooled (descriptive: 3 seeds give no statistical power)
| comparison | question |
|---|---|
| PhaseLock vs matched 52-step | the effect of the guidance at equal compute |
| PhaseLock vs 50-step | the published comparison |
| PhaseLock vs 2-step | does the final video keep the prior's motion, and does it fix or keep the prior's errors? (PhaseLock's own limitation: an implausible prior propagates) |

The 52-step vs 50-step comparison shows how much a different schedule alone changes the outcome. It is the noise floor for "a different video".

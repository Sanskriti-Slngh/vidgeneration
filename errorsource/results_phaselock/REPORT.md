# PhaseLock vs compute-matched vs 50-step vs few-step, falling-ball prompt, Wan 2.1 T2V 1.3B

**Plan and criteria fixed before generation:** `../phaselock_criteria.md`, `../fewstep_criteria.md`, `../fewstep_criteria_amendment1.md`. Blind scores: `scores.md` (SHA-256 e4c7b5be…), written before unblinding.

**Implementation:** `../phaselock_fall.py`, following Algorithm 1 of arXiv 2606.06361v2 with its published parameters and no tuning:
- prior: latent frame differences of the 2-step output;
- after each of steps 0–24, frames 1–4 move toward the prior by λ = 0.05·(1 − k/25);
- no normalisation.

**Deviation, not avoidable:** the paper is image-to-video (frame 0 from a real image); ours is text-to-video.

**Technical validation: passed.**
- All 6 noise checks are exactly 0.
- Latents are finite.
- Peak memory 6.1 GiB.
- GPU time 36 min (PhaseLock and matched runs together).

## Results (unblinded; 50-step and few-step from `../results_fewstep/scores.md`)

| seed | 50-step (100 calls) | matched 52-step, unguided (104 calls) | **PhaseLock** (4 + 100 = 104 calls) | 2-step prior (4 calls) | 10-step (20 calls) |
|---|---|---|---|---|---|
| 0 | **incorrect**: large ball appears from nothing | **incorrect**: same scene, same failure (L2 to 50-step 0.08) | **valid, complete**: a brown ball enters from the top edge, falls, dents the cushion, rests; the block stands and never falls | unreadable | incorrect (ball appears) |
| 1 | ambiguous (slow fall), complete | ambiguous, complete (L2 0.04: almost the same video) | ambiguous, complete (same scene, L2 0.27) | unreadable | incorrect |
| 2 | **incorrect**: ball becomes block | ambiguous, complete: two balls fall, **no transformation**; one appears to slow down | **valid, complete**: one ball falls, lands at frame 1, rests | unreadable | valid |

| condition | physically valid | ambiguous | incorrect | motion planning success | transformer s per video | sharpness (oracle 46) | late wall speckle |
|---|---|---|---|---|---|---|---|
| 50-step | 0 | 1 | 2 | 1 / 3 | 339 | 193–201 | 3 / 3 |
| matched 52-step | 0 | 2 | 1 | 2 / 3 | 356 | 171–207 | 3 / 3 |
| **PhaseLock** | **2** | 1 | **0** | **3 / 3** | 354 (341 + 13 for the prior) | 186–310 | 3 / 3 (one strong) |
| 2-step | – | 3 undetermined | – | 0 / 3 | 13 | 1 | – |
| 10-step | 1 | 0 | 2 | 1 / 3 | 68 | 53–154 | 0 / 3 |

No condition produced the requested bounce, and none produced a falling block.

## What this does and does not show

1. **PhaseLock had no physically incorrect video (0/3)**, against 2/3 for 50 steps and 1/3 for the compute-matched run. On the scorer's reading, this is the best result of any condition.
2. **Only seed 0 is attributable to the guidance.** Matched 52-step and 50-step give the same failure there, and PhaseLock does not.
   - Seed 2's failure disappears with the matched 52-step run too. Changing the schedule by 2 steps is enough to remove it, so PhaseLock's credit on seed 2 is not separable from schedule change.
   - Seed 1 is unchanged by every method.
   - **Net: 1 seed of evidence. With 3 seeds this is no statistical support either way.**
3. **The mechanism is unclear in our setting.**
   - The prior comes from a 2-step video that is an unreadable haze.
   - Its frame differences differ from the run's own by about 100% (relative norm 1.02–1.04) at every guided step.
   - The applied change is about 7% of the latent norm at step 0, falling to 0 by step 25.
   - So the improvement may come from the *perturbation of early steps* rather than from a meaningful motion prior. This experiment cannot tell those apart.
   - The control that could: the same guidance with another seed's prior or a time-shuffled prior. It was **not run**, because it is a new experiment.
4. **Cost is matched:** PhaseLock costs 1.04x the 50-step time, the same as the unguided 52-step run.
5. **Visual quality is not visibly reduced.** Sharpness is equal or higher. The late wall speckle is still present in every condition, and in PhaseLock seed 2 it is the strongest of all videos. PhaseLock does not address it, as expected: it only acts in steps 0–24.
6. **Event completion improved but is shallow.** PhaseLock seed 2 lands within one frame and then sits still for 15 frames. "Complete" here means fall, contact and rest, not the requested scene: no block falls in any condition, and nothing bounces.

## Limits
- 3 seeds, one prompt, one scorer.
- Partial blinding: the matched runs reproduce scenes I had seen.
- Text-to-video, not the paper's image-to-video setting.
- Shift 8 and CFG 6 are kept, not Wan's defaults.
- Positions were read from thumbnails.

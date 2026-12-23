# Few-step (2, 5, 10) vs 50-step generation, falling-ball prompt, Wan 2.1 T2V 1.3B

**Setup.** Complete N-step schedules: official UniPC, shift 8, CFG 6, float32, 832x480, 17 frames. Same prompt and initial noise per seed as the 50-step runs. Criteria were fixed before generation: `../fewstep_criteria.md` plus `../fewstep_criteria_amendment1.md`. Scores were written blind in `scores.md` (SHA-256 06968c9b…) before the key was opened.

**Technical validation: passed.**
- All 9 latents are finite.
- The noise check is exactly 0 in all 9 runs: the step-0 estimate is identical to the 50-step run's.
- Peak memory 6.1 GiB.
- GPU time 431 s (7.2 min), including model loading and decoding.

## Results (unblinded)

| seed | steps | code | readable | verdict | failures | fall / impact / bounce / settle | motion planning success | sharpness (oracle 46) | transformer s | L2 to 50-step |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2 | V10 | no | undetermined | – | undetermined | no | 1 | 13 | 0.94 |
| 0 | 5 | V03 | yes | ambiguous | ball grows ~2x without moving | **nothing falls** | no | 38 | 33 | 0.69 |
| 0 | 10 | V07 | yes | **incorrect** | **large ball appears from nothing (frame 4)** | no fall / no / no / yes | no | 154 | 68 | 0.38 |
| 0 | 50 | V05 | yes | **incorrect** | **large ball appears from nothing (frame 5)** | yes / yes / no / yes | no | 193 | 335 | – |
| 1 | 2 | V02 | no | undetermined | – | undetermined | no | 1 | 13 | 0.87 |
| 1 | 5 | V11 | yes | **incorrect** | balls appear mid-air, one vanishes, merges into an object | yes / yes / no / yes | no | 95 | 34 | 0.63 |
| 1 | 10 | V12 | yes | **incorrect** | balls appear near the surface, one vanishes | **no fall** / – / no / yes | no | 101 | 68 | 0.55 |
| 1 | 50 | V08 | yes | ambiguous | slow, accelerating fall (borderline) | yes / yes / no / yes | **yes (ambiguous)** | 201 | 340 | – |
| 2 | 2 | V04 | no | undetermined | – | undetermined | no | 1 | 13 | 0.87 |
| 2 | 5 | V01 | partly | **incorrect** | vanish/appear, **blob becomes block**, hovering | yes / yes / no / yes | no | 45 | 34 | 0.62 |
| 2 | 10 | V09 | yes | **valid** | none | yes / yes / no / yes | **yes** | 53 | 68 | 0.52 |
| 2 | 50 | V06 | yes | **incorrect** | **ball becomes block**, ball disappears | yes / yes / ? / yes | no | 194 | 341 | – |

| steps | readable | physically valid | ambiguous | incorrect | successful motion planning | transformer s per video |
|---|---|---|---|---|---|---|
| 2 | 0 / 3 | – | 3 (undetermined) | – | 0 / 3 | 13 |
| 5 | 3 / 3 (one partly) | 0 | 1 | 2 | 0 / 3 | 33 |
| 10 | 3 / 3 | 1 | 0 | 2 | 1 / 3 | 68 |
| 50 | 3 / 3 | 0 | 1 | 2 | 1 / 3 | 339 |

## Findings

1. **The 2-step videos are unreadable.** At shift 8 they are a grey-white haze with no objects (sharpness 1). Whether 2-step generation plans motion is therefore **undetermined** in our setting. This differs from PhaseLock's report for Wan 2.1 14B image-to-video with official defaults. That paper conditions on a real first frame, and its schedule and guidance are not reported, so this is not a contradiction of the paper.
2. **Few steps already produce the same failure types as 50 steps.** Objects appear from nothing in 5 of the 6 readable 5- and 10-step videos that are not valid. A blob/ball becomes a block in seed 2 at 5 steps, the same failure the 50-step seed 2 shows.
3. **Seed 0's 10-step and 50-step videos share the failure.** Both have the same scene and the same extra large ball appearing at frame 4 vs frame 5. On the comparison rules this is "present at few steps". It is consistent with the decoded estimates of the 50-step run, where the extra ball was already fixed by step 10–20.
4. **Seed 2: 10 steps physically valid, 50 steps incorrect.** By the rules fixed beforehand, this is consistent with longer sampling adding the ball → block error, but it **does not prove it**, because the two schedules follow different paths. The 5-step run of the same seed also changes a blob into a block.
5. **Seed 1: few steps worse.** Its 5- and 10-step videos have objects appearing; the 50-step video is the only ambiguous-but-complete one.
6. **Event completion is poor at every step count.** At most 1 of 3 per step count plans the fall successfully. Several few-step videos are motionless for 10 or more frames, or have no fall at all: they are physically valid-looking only because nothing happens. No video at any step count shows the requested bounce.
7. **Cost.** Transformer time scales with steps: 13 / 33 / 68 / 339 s. Fewer steps also lower visual quality (sharpness 1 / 38–95 / 53–154 / ~195).

**Overall.** On 3 seeds there is no consistent advantage for few-step generation. The incorrect object structure (spontaneous appearance, identity change) is already present at 5–10 steps. With this schedule, "coarse motion first" is not obtained for free from fewer steps. This finding is inconclusive about whether PhaseLock's mechanism would help, which is tested separately.

**Limits.**
- 3 seeds, one prompt, one scorer.
- The 50-step videos were recognisable, so their scores are not blind.
- Positions were read from thumbnails.
- Shift 8 and CFG 6 are kept from the earlier runs; they are not Wan's defaults.

# Pilot: can one step's error tell us what happens to the final video?

2026-12-20. Wan 2.1 1.3B with trained weights on a MacBook Pro M5 (16 GB). 832x480, 17 frames, 12 plain first-order steps, shift 8, guidance 6. **One clip** (a cartoon cat above a rainbow): the stop rule ended the pilot before the second.

## Answer

**The larger experiment is not justified as designed.** Measuring a whole schedule works. Predicting it from single steps is not accurate enough to pick the best one, and nothing here shows that different clips need different schedules. A much smaller test of that point should come first (last section).

![Error propagation](../../figures/error_propagation.png)

## Checks

| check, fixed beforehand | result | |
|---|---|---|
| 1. Repeatable | identical in one process, across processes, and with the guidance branches run separately | pass |
| 2. Proportional, random 1% and 3% within 20% | magnified 1.8 to 2.6 times more at 1% than at 3%, at every step | **fail** |
| 3. Second random direction within 20% | within 18% | pass |
| 4. Real caching errors within 1.5x of random | 2.7 to 7.0 times more damage | **fail** |
| 5. Two skips within 25% of the sum | within 21%, all four pairs | pass |
| 6. Latent error ranks video error | 0.99 over 66 cases (0.97 against 1 - SSIM) | pass |
| 7. Signals at least 5x the floor | passes only because the planned floor was zero. Against the real floor: random 1% is 1.0 to 1.2x, a skip is 9.0, 6.1, 4.8 and 4.3x at steps 2, 4, 8, 11 | **fail in substance** |
| 8a. Error at the step predicts the damage | rank -0.40 | **fail** |
| 8b. Same, corrected with random-noise magnification | rank 0.40 | **fail** |
| 8c. Schedules: rank at least 0.8 and choice within 10% of the best | rank 0.95, but the predicted best is 29% worse than the real best | **fail** |

## Numerical noise against real errors

- The Mac itself is repeatable to the last bit. There is no random numerical noise.
- The process is sensitive, though. A 0.001% change at step 2 moves the final latent by 5.9%; at step 11, by 1.1%. Smaller effects mean nothing in 16-bit arithmetic.
- **Cause: mostly 16-bit rounding.** With all arithmetic in 32 bits the same change gives 0.30% at step 2 (instead of 5.9%) and 0.15% at step 8 (instead of 1.7%). A 32-bit step took 16 s against about 8.
- Whole schedules are far less affected: with the starting noise changed by 0.001%, three times, the errors of four schedules varied by 0.7 to 3.2% and kept their order. A 10% difference between schedules can be seen in 16 bits.

## Random noise against real caching errors (all scaled to 3%)

| error added at | step 2 | 4 | 8 | 11 |
|---|---|---|---|---|
| plain random noise | 10% | 7% | 2.7% | 1.4% |
| reused velocity (skipped step) | 52% | 49% | 16% | 3.9% |
| reused blocks (as TeaCache does) | 52% | 50% | 16% | 3.7% |
| same frequencies, scrambled pattern | 55% | 22% | 4.4% | 1.5% |

- The model removes plain noise but keeps caching errors. **Tests with random noise understate caching damage.**
- Frequency content explains the whole gap at step 2 and only part of it later.
- Reusing the velocity and reusing the blocks are practically the same error here.

## Do single-step errors predict the final video?

- The error made at a step says nothing useful alone: late skips make the larger error and do less damage (step 12: 5.2% made, 5.2% at the end; step 2: 3.1% made, 53% at the end).
- How much the velocity changes between steps ranks the damage at 0.99. So does the step number alone. This is therefore **no evidence** that the signal knows anything about a particular clip.
- The real final change of each single skip, added up, ranks whole schedules at 0.95. It fails for runs of skips: it picked 9+10+11+12 (real error 16.3%) over 7+9+11+12 (12.6%). Good for a shortlist, not for the final choice.
- Skipping late is best: errors of the ten schedules run from 12.6% (7+9+11+12) to 53.7% (2+5+8+11) with the same 8 calls. The best two differ by only 3%.

## Inputs

- **Weights:** all names and shapes match; 26 million sampled values equal the official file rounded to 16 bits.
- **Decoder:** 44 of its 72 larger tensors were located in the sampled part of the official file, all identical. The other 28 were not checked.
- **Text encodings:** made with the official encoder code, weight file name and 16-bit precision (by the [rCM authors](https://huggingface.co/worstcoder/Wan)). Token counts match the official tokenizer for 16 prompts and for the negative prompt (126 tokens); the padding is exactly zero. A second, 32-bit source differs by 3 to 7% (another prompt: about 130%). Swapping it in moved the final latent by 5.6%, no more than the floor.
- **Not proven:** bit-for-bit equality. That needs a run of the 11.4 GB text encoder, which was outside the approved download. The negative prompt has only one source.
- **Baselines**, judged by eye before any error was measured: both 12-step clips (cat, cottage) show the right subject, coherent motion and no obvious artefacts. The 40-step versions show white specks in their last frames.

## Cost

| part | time | peak GPU memory |
|---|---|---|
| baselines, 104 calls and 6 decodes | 24 min | 4.3 GB; decoder 11.1 GB |
| decoder settings test | about 7 min | 10.9 GB |
| main run, 402 calls | 58 min | 4.6 GB |
| decoding 70 videos | 45 min | 5.5 GB |
| 32-bit check, 56 calls | about 14 min | 5.6 GB |
| schedule repeat test | about 9 min | 4.5 GB |

About 2.6 hours, against the 25 minutes planned for one clip. Reasons: more checks, other jobs on the Mac (8.4 s per call; 5.7 s before they started), and decoding while memory was short (39 s per video instead of 12.5). Swap reached 11 GB. Downloads: 3.2 GB.

## Failed hypotheses

1. Random errors grow in proportion (expected to fail at step 2 only): fails at every step.
2. Random noise can stand in for caching errors: no, as expected.
3. Noise with the right frequencies can stand in: only at step 2.
4. Adjacent early skips do not add up: wrong, they do (within 7%).
5. Magnification measured with random noise corrects the error made at a step: no, as expected.
6. Single-skip results pick a near-best schedule: no, 29% off.
7. Repeating a run shows the noise floor: no, the repeats were identical and the real floor only appears with a tiny change.

## Limits

One clip, one starting noise, one sampler, 17 frames (the model was trained on 81). "Error" is distance from the normal run, not quality. The 0.001%, 32-bit and schedule-repeat tests were added after the first results and are exploratory. Prompt and noise effects were not tested.

## What I would do instead (not started)

**Do different clips prefer different schedules at all?** 2 prompts x 2 starting noises, crossed; 8 schedules of 8 calls that skip late; run each one in full, without predictions, in 16 bits; compare final latents, decode only a few.

- About 200 model calls: 20 to 30 minutes. Nothing new to download.
- **Stop** if the best shared schedule is within 10% of each clip's own best. Then a good fixed schedule is enough here, and the 8-hour experiment is not worth running.
- **Go on** if it is more than 10% worse in at least two of the four cases. Then run the larger experiment with three changes: no random-noise stand-ins, single-skip predictions for the shortlist only, and a 0.001% repeat for every clip.

Files: `PREREGISTRATION.md` (with the log of changes), `results.txt`, `runs_cat.json`, `video_cat.json`, `precision_cat.json`, `wobble_cat.json`, `src/`.

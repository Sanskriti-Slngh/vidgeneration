# Pilot: does measuring one step's error tell us about the final video?

Written before any perturbed or skipped run. Wan 2.1 1.3B, trained weights, 832x480, 17 frames, 12 plain first-order steps, shift 8, guidance 6.
Clips: `cat` (prompt 5, noise 1), `cottage` (prompt 2, noise 2). The second runs only if checks 1 and 2 pass on the first.

**Words.** Error = ||changed - normal|| / ||normal||, on the final latent or the decoded video. Amplification = final latent error / error put in, both relative to the latent at that point.
*Skip step i* = reuse the last computed velocity. *Reused blocks* = run only the input and output layers and add the previous step's block contribution (TeaCache's mechanism).

**Gate.** The normal 12-step videos must show the prompt's subject, coherent across frames, without obvious artefacts, next to a 40-step version. If not: switch the sampler, note it, start again.

**Runs per clip**
- Floor: same run twice; run from a separate process; same arithmetic in a different order (guidance branches one by one). Also an error of 0.001%.
- Also: the other pipeline's 32-bit text encoding (how much encoder precision matters; not part of the floor).
- Errors at steps 2, 4, 8, 11: random at 0.1, 1, 3, 10%; a second random at 3%; skip error at natural size and scaled to 3%; reused-blocks error at natural size and scaled to 3%; skip error with its spectrum kept but its pattern scrambled, 3%.
- Every single skip, steps 2 to 12. Pairs 3+4, 4+8, 6+7, 8+11. Ten schedules with 8 model calls.

| check | pass |
|---|---|
| 1 Repeatable | same run, in and across processes: identical |
| 2 Proportional | random 1% and 3%: amplification within 20%, at every step |
| 3 Direction | second random error within 20% of the first |
| 4 Realistic | skip and reused-blocks errors at 3% amplify within 1.5x of random at 3% |
| 5 Combining | size of the sum of the single-skip changes within 25% of the real two-skip error, all four pairs |
| 6 Final video | latent error and decoded-video error rank all cases alike, Spearman >= 0.9 |
| 7 Above the floor | every single skip and every random 1% error at least 5x the floor (largest of the floor runs) |
| 8a Local error predicts | over the 11 single skips, Spearman >= 0.9 between the error made at the step and final video error |
| 8b Corrected local error | same, after multiplying by the random-error amplification (interpolated between measured steps) |
| 8c Schedules | over ten schedules, Spearman >= 0.8 between predicted (sum of single-skip changes) and real error; picking by prediction costs <= 10% over the best |

**What I expect.** 1, 3, 6, 7 pass. 2 passes except perhaps at step 2. 4 fails: random noise looks like what the model removes, a skip error does not, so random is damped and skip errors amplify at least 2x more. 5 fails for adjacent early skips. 8a fails, 8b fails too if 4 fails, 8c passes.

**Does it justify the larger experiment?** Yes if 1, 2 and 7 hold for the errors that will be used and 6 holds. 8c decides whether the search can use predictions or must run schedules. As a first look only: how much worse is clip A's best schedule on clip B than B's own best? Two clips differ in prompt and noise together, so this cannot separate the two.

## Changes (logged before any perturbed run)
- Gate passed on 2026-12-19 by looking at frames 0, 8, 12 and 16: both 12-step videos show the prompt's subject, coherent motion and no obvious artefacts. The 40-step videos show white specks in their last frames.
- Decoder runs in 16-bit (float16) instead of 32-bit: 5.5 GB instead of 11, which made the Mac swap. Difference from the 32-bit video: 0.2% (cat) and 0.4% (cottage); the same for every case.
- `run.py` also logs the machine's load with each model call, because other jobs of the user run at the same time.
- 2026-12-20 00:20, added after seeing the first six cases of `cat` (repeats and reordering identical; 0.001% at step 2 already gives 5.9% at the end, 0.1% gives 5.5%): the planned floor (largest of the three repeats) is zero and useless. The planned check 7 is still reported, but **the floor that counts is the 0.001% error**, per step. Also added: `precision.py`, the same small errors with all arithmetic in 32 bits, to see whether 16-bit rounding or the model itself causes this. Both are exploratory.
- 2026-12-20 01:08: check 2 fails on `cat` at step 2 (amplification 6.1 at 1%, 3.4 at 3%). By the rule above, `cottage` is not run.
- 2026-12-20 01:56, added after the main results: `wobble.py` (exploratory) repeats four schedules with the starting noise changed by 0.001%, three times, to see whether a 10% difference between schedules can be told from this sensitivity.

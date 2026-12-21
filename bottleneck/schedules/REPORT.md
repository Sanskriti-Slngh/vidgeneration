# Do different clips prefer different skip schedules?

2026-12-20. Exploratory: 2 prompts x 2 starting noises, 17 schedules, one small model. Design and rules were fixed before the run (`DESIGN.md`, checksums in `sha256.txt`).

## Answer

**No meaningful difference at this scale, so the stop rule is met: stop investigating adaptive timestep scheduling here.** One shared schedule (skip steps 7, 9, 10, 12) is the best for both cat clips and within 1.9% and 5.6% of the best for both cottage clips. The limit was 10%.

Choosing a schedule per clip with perfect knowledge would lower the error by at most 5.3% on one clip, 1.9% on another and nothing on the other two. A real adaptive method could only get less.

## Result

Error = relative distance of the final latent from the clip's normal 12-step run. Every schedule uses 8 model calls.

| clip | its own best schedule | error | shared 7+9+10+12 | shared is worse by | repeat: shared against own best |
|---|---|---|---|---|---|
| cat, noise 1 | 7+9+10+12 | 0.123 | 0.123 | 0% | same schedule |
| cat, noise 2 | 7+9+10+12 | 0.121 | 0.121 | 0% | same schedule |
| cottage, noise 1 | 8+9+11+12 | 0.188 | 0.192 | 1.9% | 0.9% better |
| cottage, noise 2 | 8+10+11+12 | 0.189 | 0.200 | 5.6% | 3.7% worse |

The repeat changes the starting noise by 0.001%. Individual errors then moved by up to 5.4%, so the cottage differences are about as large as the numerical noise.

**The test could have failed.** The 17 schedules are not all alike: within one clip the worst is 43 to 85% worse than the best, and only 1 to 8 of the 17 are within 10% of a clip's best. Only one schedule, 7+9+10+12, is within 10% in all four clips (next: 8+9+11+12, worst case 10.7%).

All schedules, worse than the clip's best by:

| skipped steps | cat 1 | cat 2 | cottage 1 | cottage 2 | worst case |
|---|---|---|---|---|---|
| **7+9+10+12** | 0% | 0% | 1.9% | 5.6% | **5.6%** |
| 8+9+11+12 | 5.9% | 10.7% | 0% | 3.0% | 10.7% |
| 7+9+10+11 | 7.0% | 11.7% | 2.5% | 9.2% | 11.7% |
| 7+9+11+12 | 2.4% | 12.6% | 7.1% | 11.5% | 12.6% |
| 8+9+10+12 | 9.6% | 13.4% | 5.9% | 6.4% | 13.4% |
| 8+10+11+12 | 21.4% | 15.9% | 2.2% | 0% | 21.4% |
| 7+8+10+11 | 8.6% | 21.2% | 13.8% | 22.8% | 22.8% |
| 7+10+11+12 | 19.8% | 22.9% | 24.1% | 23.1% | 24.1% |
| 7+8+10+12 | 9.0% | 19.2% | 15.8% | 24.4% | 24.4% |
| 7+8+11+12 | 16.8% | 30.2% | 21.9% | 29.7% | 30.2% |
| 9+10+11+12 | 32.5% | 31.6% | 14.9% | 18.7% | 32.5% |
| 8+9+10+11 | 21.2% | 35.5% | 22.1% | 20.3% | 35.5% |
| 7+8+9+11 | 24.8% | 37.5% | 29.5% | 32.7% | 37.5% |
| 7+8+9+12 | 31.4% | 40.2% | 34.4% | 36.2% | 40.2% |
| 6+8+10+12 | 5.6% | 45.4% | 18.5% | 22.4% | 45.4% |
| 7+8+9+10 | 42.6% | 61.9% | 45.3% | 44.1% | 61.9% |
| 5+8+10+12 | 42.2% | 85.0% | 32.4% | 36.6% | 85.0% |

## What else the numbers show

- **The shared schedule holds when chosen without the clip it is judged on.** Chosen on any three clips it is the same schedule.
- **It must be chosen on more than one prompt.** The best compromise for the two cottage clips (8+10+11+12) is 21% and 16% worse than the best on the cats, also in the repeats (18% and 18%). The best for the cats costs the cottages only 1.9 and 5.6%.
- **Transfer across noise** was to be examined only if preferences were substantial; they are not. For the record: the other noise's best schedule costs 0 and 0% (cat), 2.2 and 3.0% (cottage). That hints at a weak prompt effect, but two prompts cannot establish it.
- **The size of the error differs between prompts far more than the best schedule does:** about 0.12 for the cats against 0.19 for the cottages with the same 8 calls. This test held the number of calls equal, so it says nothing about giving some clips more calls than others.

## Checks and cost

- Three schedules of cat 1 and the normal run of cottage 2 equal the pilot's files bit for bit.
- Normal runs judged by eye from a rough linear preview (`previews.png`): all four show the right subject and movement. No video was decoded.
- 26.1 of 30 minutes, 200 model calls, 7.7 s per call (median), 4.6 GB peak GPU memory. Other jobs were using the Mac's processor.
- 17 schedules instead of the 8 proposed: schedules with a common beginning share calls, so the cost stayed the same. More candidates make it easier for adaptation to win.
- All step outputs and final latents are kept (`latents/`, 550 MB), so nothing needs to be run again.

## Limits

- Two prompts, two noises, 17 frames, one 1.3B model, one sampler, one budget (8 of 12). Not evidence that fixed schedules are enough in general.
- Only skips from step 7 on were searched fully; two schedules started at 5 and 6. Earlier skips were left out because they were 2 to 4 times worse in the pilot (one clip).
- Error is distance from the normal run, not quality. A 0.001% change of the noise alone moves the normal run by 6 to 9%, so about half of a good schedule's error is the size of numerical noise.
- One kind of reuse (repeat the last velocity). Better reuse could change which schedules win.

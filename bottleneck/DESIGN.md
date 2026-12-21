# Computational bottlenecks in video diffusion: literature and proposed experiments

2026-12-19. Reading and design only. No model was downloaded or run. About 40 papers were downloaded; I searched their full text for limits, overheads and baselines, and read StudentProbe's main text closely. Most are unreviewed preprints, so treat the numbers as the authors' claims.

> **Update, 2026-12-19 evening:** experiment 1 is done, see [exp1/REPORT.md](exp1/REPORT.md). It also holds the design of a smaller pilot (about 3.1 GB, under an hour) that now comes before experiments 2 and 3, and a stronger design for experiment 3.

> **Update, 2026-12-20:** the pilot is done, see [pilot/REPORT.md](pilot/REPORT.md). Experiment 3 is not justified as designed; a 20 to 30 minute test of whether clips prefer different schedules should come first.

> **Update, 2026-12-20, later:** that test is done, see [schedules/REPORT.md](schedules/REPORT.md). One shared schedule is within 5.6% of every clip's best, so adaptive timestep scheduling is stopped at this scale.

> **Update, 2026-12-20, evening:** new direction: reproduce the published attention bottleneck on a TITAN RTX. Prepared, not run: [titan/DESIGN.md](titan/DESIGN.md), [titan/LITERATURE.md](titan/LITERATURE.md).

## Recommendation

Test this question: **does a video model need a different compute schedule for each prompt, or does one fixed schedule do as well?** Papers disagree, it decides whether "adaptive computation" is worth building, and it fits on this Mac. Two cheaper experiments come first, because they calibrate the third.

## What is documented

| area | limitation | evidence |
|---|---|---|
| Step caching | The skip signal measures local change and misses how later steps amplify an error | [ALLOT](https://arxiv.org/abs/2610.29441): early against late error differs by up to several hundred times in the final video, far less in one-step error. [StudentProbe](https://arxiv.org/abs/2612.10628): First-Block Cache orders 6 of 15 skip pairs correctly on LTX. [EpaCache](https://arxiv.org/abs/2608.29264) agrees |
| Step caching | "Adaptive" signals hardly differ between prompts | [ACID](https://arxiv.org/abs/2607.12358): nearly the same curve for 98 prompts, 7 method-model pairs |
| Step caching | Predictive caches need very large memory | [LRQ-Cache](https://arxiv.org/abs/2611.32345): 109 to 346 GiB per video |
| Sparse attention | Less attention does not give equal speed | [GlanceAttn](https://arxiv.org/abs/2612.08952), Wan 2.1 1.3B: 15 to 24% density gives only 1.07 to 1.67x. [TASC](https://arxiv.org/abs/2612.09221): one setting gives 1.37 to 2.77x depending on video size |
| Sparse attention | Keeping more attention mass does not guarantee a closer video | StudentProbe: even ideal block selection drifts further than running one step fewer at equal time |
| Token pruning | Pruning by attention alone damages consistency over time | [TAPE](https://arxiv.org/abs/2605.17837): flicker score 99.4 to 95.1, background 97.8 to 93.3 |
| Fewer steps | Few-step models lose motion and amplify early errors | StudentProbe: motion falls 7 to 18% on all four students going to two calls |
| Whole system | Once denoising is fast, the decoder dominates | StudentProbe: 3% of the time at 50 steps, 26 to 35% in few-step 1.3B models |
| Combining methods | Errors can be stored in the cache and carried forward | [LoSA](https://arxiv.org/abs/2608.12032); a [2026 survey](https://arxiv.org/abs/2604.15911) lists this as open |
| Evaluation | Distance to the original output is not quality | [HSA](https://arxiv.org/abs/2605.06892): 30 instead of 40 steps gives only 10.9 dB PSNR, yet VBench is 82.9 against 83.1 |

### The disagreement

- **Fixed is enough:** ACID (above); ALLOT (step and layer rankings agree across inputs, correlation 0.80 to 1.00); StudentProbe (choosing per video gains 0 to 8% on few-step models).
- **Adapt per prompt:** [OnCache](https://arxiv.org/abs/2611.29480) reports that its learned policy beats its own fixed schedule on Wan 2.1 1.3B: LPIPS 0.113 against 0.175, lower is better.
- **But in the same table another fixed schedule, [BudCache](https://arxiv.org/abs/2606.13496), scores 0.107 with the same 20 calls.** So much of the gain may come from a better schedule, not from adapting. This is my reading, not a claim by either paper.
- In what I read, no test separates the **prompt** from the **random starting noise**. If the best schedule changes as much between two seeds of one prompt as between prompts, there is little about the prompt to adapt to.

### Already well covered, so not proposed

Step sensitivity alone, teacher against few-step student, cache compression, and new sparse patterns. StudentProbe covers the few-step questions I would otherwise have suggested.

## What is available locally

- **Activation traces:** I found no public activations for video models. The closest are per-step residual ratios in the [MagCache](https://github.com/Zehong-Ma/MagCache) code for several Wan models, and TeaCache's fitted coefficients.
- **Model:** Wan 2.1 1.3B, the model most of these papers use. [mac16-video](https://github.com/Shailendrawilliam/mac16-video) reports a 16 GB M5 MacBook Air running it at 13.1 GB peak: 220 s for 832x480, 33 frames, 10 steps.
- **My time estimate:** that is at most 19 s per step, so about 6 to 10.5 s per step at 17 frames. Experiment 1 will replace this guess.
- **Download:** about 17 GB (model 5.7, text encoder 11.4, small decoder); 123 GB is free. Text encodings are made once, then that model is unloaded.

## Proposed experiments

### 1. Where does the time go on this Mac? (about 20 minutes, no download)

- **Reproduces:** less attention does not give equal speed.
- **Method:** one transformer block with Wan 1.3B's shapes and random weights; timing does not depend on their values. Time self-attention, cross-attention and feed-forward layers at 3,600 to 32,760 tokens, then attention on 10, 20 and 50% of the blocks, including the cost of gathering them.
- **Prediction:** self-attention takes less than half the time at 7,800 tokens. On an H200 at 32,760 tokens, GlanceAttn's speedup implies a share of about 50% or more (my calculation).
- **Useful if:** it gives the size at which sparse attention starts to pay. If the best possible gain at 7,800 tokens is under 1.3x, sparse attention is dropped from the local work.

### 2. Does local change predict final damage? (about 1 to 1.6 hours)

- **Reproduces:** the cache signal misses error amplification.
- **Method:** 4 prompts x 2 seeds, 12 steps, 832x480, 17 frames. Skip each step once by reusing the previous residual, then finish the run. Compare the local signals (TeaCache, first block, output change) with the final error.
- **Controls:** repeat one run unchanged; change only the numerical precision, to get the noise floor; inject random errors of equal size at each step, to separate error size from amplification.
- **Reproduced if:** the median rank correlation between signal and final error is at most 0.5, and equal-sized errors do at least 5 times more damage in the first third than in the last. **Not reproduced if** the correlation is at least 0.8.

### 3. Is the best schedule a property of the prompt, the seed or the model? (one night: about 3 to 6 hours more)

- **Method:** extend experiment 2 to 8 prompts x 2 seeds, half with strong motion and half nearly static. Then run the same 8 schedules, each skipping 4 of 12 steps, on all 16 cases.
- **Main test:** choose the best schedule for a prompt on seed A and score it on seed B. Compare it with one fixed schedule chosen from the other prompts.

| result on the unseen seed | meaning |
|---|---|
| per-prompt choice at least 10% better, 95% interval above 0 | prompts really differ; adapting is worth studying |
| gain below 10% with the whole interval below 10% | one fixed schedule is enough here |
| better on seed A only | the apparent gain was noise |
| anything else | undecided: 8 prompts are too few |

- **Also measured:** appearance error and motion error separately, and quality scores that do not use the reference.

### Not now

Whether errors from caching and sparse attention add up or multiply. It needs experiments 1 and 2 first, and sparse attention must prove worth keeping.

## Limits

- 17 frames and 12 steps are smaller than the published settings. Rankings may not carry over to 81 frames and 50 steps.
- Timings on Apple hardware do not predict NVIDIA timings. Experiment 1 is about this Mac.
- One model. A result here shows a mechanism, not a general law.
- Experiment 3 could end in "undecided". That risk is real with 8 prompts.

## Decisions needed

1. Is the fixed-against-adaptive question the right target?
2. Start with experiment 1 only, or approve 1 and 2 together? Experiment 2 needs the 17 GB download.

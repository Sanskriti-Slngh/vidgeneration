# Experiment 1: where does the time go?

2026-12-19. MacBook Pro M5 (10 GPU cores, 16 GB). Real Wan 2.1 1.3B code with random weights; nothing from Wan downloaded, no video made. Rules and predictions fixed first: [PREREGISTRATION.md](PREREGISTRATION.md).

## Answer

1. **No single operation dominates at small sizes.** At 7,800 tokens (832x480, 17 frames) the feed-forward layers take 36% of a block's time, self-attention 25%, and position, norm and add steps 22%.
2. **Counting arithmetic misleads.** It gives self-attention 36% and the position, norm and add steps about 0%.
3. **Running fewer steps is the largest lever.** Halving the model calls gives up to 1.9x. Sparse attention gives at most 1.15x here, so it is dropped from the local work, as decided beforehand.
4. **One free gain:** fusing small operations makes the whole model 1.17x faster with identical output.

![shares](../../figures/where_time_goes.png)

## Predicted against measured

Analytical = operation counts. Measured = wall-clock medians.

| tokens (clip at 832x480) | self-attention, analytical | self-attention, measured | position, norm, add: measured | one block |
|---|---|---|---|---|
| 3,600 (576x320, 17 frames) | 20% | 13% | 25% | 49 ms |
| 7,800 (17 frames) | 36% | 25% | 22% | 116 ms |
| 14,040 (33 frames) | 50% | 39% | 18% | 254 ms |
| 32,760 (81 frames) | 70% | 61% | 11% | 1,008 ms |

Self-attention passes half the time at about 22,000 tokens, not 14,000 as counted.

**Why they differ:** attention and matrix layers all run at 5 to 7 trillion multiply-adds per second, near the chip's measured 7.6. The position, norm and add steps do almost no arithmetic but move a lot of 32-bit data, so they are limited by memory. Rotating positions alone takes 14% of a block at 7,800 tokens.

## What could be accelerated

| operation | share at 7,800 tokens | realistic? | evidence |
|---|---|---|---|
| Position, norm, add | 22% | **yes, now** | fusing them: block 1.18x, whole model 1.17x, output identical. Removing them entirely would give 1.28x |
| Self-attention | 25% | only for longer clips | 20% of it, chosen per frame: 2.5x faster, not 5x. Chosen in small tiles, as better-quality methods do: **slower** than full attention (0.43x) |
| Feed-forward | 36% | not by a trick found here | already near the chip's limit; 8-bit and 4-bit weights are 3 to 4% slower |
| Text attention, projections | 17% | little | small, near the limit; text keys are already reused |
| Video decoder | 3% at 50 steps, 29% at 4 | **yes, for few-step runs** | 12.5 s against 0.3 s for a small decoder, with some loss of quality (not tested here) |

## Effect on a whole run, 7,800 tokens

Estimated from measured parts. Measured directly: the 4-step run (42.7 s, within 1% of the sum of parts) and the fused model.

| change | 50 steps (386 s) | 12 steps (103 s) | 4 steps (43 s) |
|---|---|---|---|
| Fuse small operations, same output | 1.16x | 1.14x | 1.11x |
| Sparse attention at 20%, as measured | 1.15x | 1.14x | 1.11x |
| Sparse attention at 20%, ideal | 1.22x | 1.19x | 1.15x |
| Small decoder | 1.03x | 1.13x | 1.39x |
| Fuse + small decoder | 1.21x | 1.32x | 1.62x |
| **Skip half the model calls** | **1.93x** | **1.77x** | 1.52x |
| No guidance in half the steps | 1.32x | 1.28x | 1.21x |

- Operation counts alone suggest 1.40x per step for ideal sparse attention; measured time allows 1.22x on the whole run.
- Sparse attention improves with length: 1.27x at 33 frames and 50 steps, about 1.6x per step at 81 frames (estimated from one block).
- These are speeds only. Only fusing keeps the video identical; all the others change it, and quality was not measured.

## Predictions

| | result |
|---|---|
| P1 attention under half at 7,800 tokens | held (25%) |
| P2 half is reached between 10,000 and 20,000 | **failed** (about 22,000) |
| P3 low-arithmetic steps over 5% | held (22%) |
| P4 sparse attention at 20% under 3x | held (2.45x) |
| P5 under 1.3x for the whole pipeline | held (1.15x) |
| P6 decoder over 25% at 4 steps, under 10% at 50 | held (29%, 3%) |
| P7 parts predict a full run within 10% | held (0.8%) |

## Can these timings be trusted?

Parameters match the published file (1.419 billion). Parts add up to the block within 3%. Timing does not depend on the weight values. Sparse attention equals masked full attention. Heat slowed 12 steps by 2%.
A [published run](https://github.com/Shailendrawilliam/mac16-video) on an M5 MacBook Air took 220 s for 33 frames and 10 steps; my parts add up to about 191 s without loading the text encoder.

**Limits:** one Mac and one software library; NVIDIA results will differ. Loading the text encoder was not timed. A purpose-written kernel could improve sparse attention, up to the "ideal" row. Combined speedups assume the gains add.

---

# Proposed pilot: does our error measurement work? (not started)

**Question:** if one denoising step is slightly wrong, can we measure reliably how much that changes the final video?

**Setup:** Wan 2.1 1.3B with trained weights, 832x480, 17 frames, 12 steps, fixed sampler without added noise. First one clip, then a second only if the first passes.
**Download: about 3.1 GB**, not 17: 16-bit weights 2.84 GB, decoder 0.25 GB, and a few ready-made text encodings from a [public data set](https://huggingface.co/datasets/FastVideo/Wan-Syn_77x448x832_600k) instead of the 11 GB text encoder. Still to confirm: a ready-made encoding for the empty or negative prompt, which guidance needs.

**Method:** save the normal run. At steps 2, 4, 8 and 11, change the latent by a known amount and finish the run from there. Amplification = relative change at the end / relative change put in.

| check | test | pass |
|---|---|---|
| 1. Repeatable | same run twice | identical |
| 2. Proportional | random errors of 1%, 3%, 10% | amplification at 1% and 3% within 20% of each other; report where it breaks |
| 3. Direction | a second random error at 3% | within 20% of the first |
| 4. Realistic | the real error from reusing the previous step, at natural size and scaled to 3% | within 1.5x of random errors. If not, only real errors may be used later |
| 5. Combining | skip two steps in one run | within 25% of the value predicted from single skips. If not, schedules must be run, not predicted |
| 6. Final video | decode every result | latent error and decoded video error rank the cases alike (correlation at least 0.9) |

**Cost:** 172 steps, about 18 minutes, plus about 5 minutes of decoding per clip: under 25 minutes for the first clip, about 50 for both.
**Stop rule:** if check 1 or 2 fails, the larger experiments do not run. Two clips validate the method; they say nothing about prompts in general.

# Design for fixed against adaptive scheduling (not started)

**Same budget for every method:** exactly 8 model calls out of 12 steps. Any time a method spends deciding counts against it, and measured time is reported too.

**Strong fixed schedule:** searched on separate development clips (6 prompts x 2 noises) by direct search on the final error, as in [BudCache](https://arxiv.org/abs/2606.13496), then frozen. It also supplies 10 candidate schedules for the test.

**Test:** 8 new prompts x 3 starting noises, every combination, with the same three noises used for all prompts. All 10 schedules are run on all 24 cases.

| method | how its schedule is chosen | shows |
|---|---|---|
| Fixed | development clips only | the bar to beat |
| By prompt | same prompt, the *other* noises | effect that belongs to the prompt |
| By noise | same noise, the *other* prompts | effect that belongs to the noise |
| By exact case | the test case itself | upper limit only; it has seen the answer |
| References | evenly spaced skips; TeaCache; simply 8 steps | common baselines |

**Reading the result**

- *By prompt* beats *Fixed* by at least 10%, interval above 0: prompts matter, adapting is worth building.
- *By noise* wins instead: the starting noise matters, not the prompt.
- Only *By exact case* wins: the effect belongs to one prompt-noise pair, or is selection luck. Only a method that watches the run could use it.
- No gain, whole interval below 10%: a good fixed schedule is enough.

Variation is also split into prompt, noise and their combination. Intervals resample whole prompts. Quality scores without a reference are reported, because distance from the original is not quality.
**Cost:** about 4 hours for development and 4 for the test. The pilot decides whether predicted errors can shorten the search, and whether 8 prompts are enough.

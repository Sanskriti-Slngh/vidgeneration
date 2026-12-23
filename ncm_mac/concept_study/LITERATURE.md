# What is already known, and what is not

Reviewed 2026-12-19. **How far each paper was read** is marked: [T] = text of the method and main results read, later sections partly through a
summary; [A] = abstract or search excerpt only. Nothing here rests on memory. An [A] entry needs a full read before it is cited in a paper.

## Already taken: do not claim these

| idea | closest work | what it does |
|---|---|---|
| Predict scales coarse to fine with discrete codes, for video | [InfinityStar](https://arxiv.org/abs/2511.04675) [A], [VideoAR](https://arxiv.org/abs/2601.05966) [A] | discrete autoregressive video; about 10x faster than leading diffusion (its claim) |
| Coarse to fine with flow matching | [Pyramidal Flow Matching](https://arxiv.org/abs/2410.05954) [A], [FlowAR](https://arxiv.org/abs/2412.15205) [A] | pyramid stages in one flow (video); per-scale flow matching (images) |
| Discrete coarse part + continuous rest | [HART](https://arxiv.org/abs/2410.10812) [T] | next-scale codes + 8-step residual diffusion (images); better FID, less compute |
| Discrete plan + diffusion renderer, for video | [LanDiff](https://arxiv.org/abs/2503.04606) [T], [ARLON](https://arxiv.org/abs/2410.20502) [T] | language model writes coarse tokens, diffusion renders; ARLON reports 5-10 steps instead of 30 |
| A few discrete latents make denoising easier | [DisCo-Diff](https://arxiv.org/abs/2407.03300) [T] | 10 codes lower the diffusion loss at high noise; argues lower ODE curvature |
| Semantics first, texture second | [Semantic-First Diffusion](https://arxiv.org/abs/2512.04926) [T], [Re2Pix](https://arxiv.org/abs/2604.11707) [T] | semantic latents lead; Re2Pix does it for video prediction |
| In next-scale video models, motion is decided at coarse levels | [Hierarchy in Motion](https://arxiv.org/abs/2611.35268) [T] | token transplants: camera and subject motion decided in levels 1-3 of 14; control there uses 0.7% of the tokens |
| Coarse tokens capture identity, geometry, motion | [VideoFlexTok](https://arxiv.org/abs/2604.12887) [A] | reported for a different coarse-to-fine video tokenizer |
| Train the tokenizer so that codes are easy to predict | LARP and EOSTok ([2410.21264](https://arxiv.org/abs/2410.21264), [2605.00503](https://arxiv.org/abs/2605.00503)) [A] | an autoregressive prior shapes the tokenizer. This is the "predictability-aware hierarchy" idea raised earlier |
| Counting the bits of a latent with a diffusion prior | [Unified Latents](https://arxiv.org/abs/2602.17270) [A] | bounds and controls the bitrate of ONE latent; no concept stage |

**Consequence.** "NCM plans, flow matching renders" is an architecture others have built. It is not a contribution by itself, even on video.

## The gap

Four of these papers were questioned about exactly this (HART, DisCo-Diff, SFD, NCM), and four more on the video side (Hierarchy in Motion, LanDiff, Re2Pix,
ARLON). In the text that could be read, **none**:

1. **charges the model for predicting the concept.** The evidence is FID, FVD, loss or step counts for the second stage. DisCo-Diff trains the prior over its
   discrete latents but never reports its loss; SFD reports no rate for its semantic latent.
2. **uses an equal-size control** (are coarse codes better than any other codes of the same number?). Hierarchy in Motion has a placement control for
   *steering*, and DisCo-Diff compares with a continuous latent without measuring its information.
3. **separates real uncertainty from model error.** Oracle against predicted concepts appears only through FID-type scores (DisCo-Diff Table 3, Re2Pix Table 4).

Why 1 matters: a concept taken from the true future leaks the future, so a lower second-stage error is guaranteed and says nothing. By the chain rule,
splitting the problem cannot lower the total for perfect models. Any real benefit must come from model limits, and shows up only when the concept is paid for.

The notion that limited models can gain from intermediate computation exists as *usable information* ([Xu et al. 2020](https://arxiv.org/abs/2002.10689) [A]); no
application to generation was found.

## Candidate contribution, stated narrowly

> A test of when predicting a concept first makes continuous generation easier: total codelength, concept included, against direct generation, with an
> equal-size control and an exact oracle from the simulator.

Not covered by the search: papers behind paywalls, work after mid-December 2026, and full appendices of the [T] papers. Before claiming novelty, read
DisCo-Diff, Hierarchy in Motion and Unified Latents completely.

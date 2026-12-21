# A systematic failure in image-to-video models: they restart an event that is already under way

2026-12-19. Existing videos only, CPU only, nothing trained. Definitions were fixed in `PLAN.md` before measuring; later changes are listed there. All numbers: `results/tables.txt`, `results/checks.txt`.

## Main finding

A ball has left a pipe and is rolling away. That is the starting image. In **half of the generated clips (72 of 144) the ball first rolls backwards into the pipe, and the event starts again.** Real recordings: 0 of 24.

![examples](figures/restart_examples.jpg)
![rates](figures/restart_rates.png)

| evidence | result |
|---|---|
| models | 11 of 12 labs' best models do it in at least 25% of rolling-ball clips. Kling 4.0 never did (0 of 12) |
| clips not seen when the rule was written | 49% [39, 60], against 58% in the clips that suggested it |
| separate generations (Rapidata v1, 10 models) | 61% [54, 70]; Grok, Pixverse and Cosmos 3 Nano restart every time (16 of 16) |
| measurement | my blind labels of 56 clips: no false alarms in 31, 21 of 25 restarts found, so the rates are slightly low |
| better models | no clear link with human realism votes (rank correlation -0.33, p = 0.29) |
| human raters | do not mark it down: win share +0.03 [0.00, 0.06] without and +0.01 [-0.05, 0.08] with the real clip beside it |

**One cause: the model does not reliably take the motion from the image.** Cosmos 3 (Nano and Super) has been published on the same scenes from one image and from several seconds of real video:

| input | clips that restart |
|---|---|
| one image | 24 of 48 |
| real video | **0 of 48** (difference 50 points [27, 73]; blind check 28 of 28) |

The one-image prompts already say that the ball is "already outside" or "already clear of" the pipe and rolling right.

> **Corrected 2026-12-19.** This section first concluded that the text is not the main cause. That was wrong: with other wordings the same model restarts in 88% or in 0% of clips. See
> [validation/REPORT.md](validation/REPORT.md), which also finds the failure only partly general.

## All failures examined

Rule set in advance: real clips flagged at most 5%; at least 25% of clips in at least 9 of 12 models; 3 scenes and all cameras; holds on unseen clips.

| area | failure | generated | real | systematic? |
|---|---|---|---|---|
| motion | restart, all 7 moving-object scenes | 32% [21, 43] | 0 of 42 | **No by the rule**: 8 of 12 models. Falling objects only 7% |
| motion | restart, the 4 rolling scenes | 50% [41, 59] | 0 of 24 | Yes, but this group was chosen after seeing the results |
| motion | at least 2x too slow (restart time excluded) | 74% [67, 80], median 3.5x | 0 of 24 | **Yes**, all 11 models that could be measured. **Already published** |
| physical consistency | fall slower than gravity allows (exploratory) | 38 of 66 | 0 of 12 | probably; same cause as above |
| physical consistency | foam cup not crushed / mug broken by a 30 lb weight | 50% / 28% | never | both right in only 11 of 36 pairs. One scene each |
| event progression | dominoes fall across a gap that stops them in reality | 21 of 33 | never | one scene. Very consistent: 7 models in all cameras, 4 models in none |
| permanence | ball hidden under a basket is not revealed properly | 11 of 36 | never | no, spread over many kinds of error |
| identity | a still duck changes | 36% | 0 | unclear: the two real takes are the same recording |
| number of objects | a second ball appears | - | - | **dropped**: the measurement failed its check (21 false alarms in 43) |

VideoPhy-2 (3,397 rated clips, 7 older models) agrees only in general: motion and force rules are the ones most often broken (29% of violations), event order 20%, permanence 4%, with similar shares in every model. It has no starting
images or real clips, so it cannot show restarts.

## Is it new?

Slow motion is not: see [Objects in Generated Videos Are Slower Than They Appear](https://arxiv.org/abs/2512.02016) and [The Pulse of Motion](https://arxiv.org/abs/2603.14375). For the restart, no report was found. The closest paper,
[Motion Without State](https://arxiv.org/abs/2610.05135), starts from objects at rest. Four papers were checked, partly through summaries, so this is not yet a novelty claim.

## Limits

- **Narrow scenes.** All four rolling scenes use the same pipe, tennis balls and room. Nothing here shows the failure for people, cars or other objects.
- **The prompts of the 12 models describe the event from its start** ("rolls out of the tube"). Only Cosmos 3 was tested with prompts that match the image. For the others the text may contribute.
- A single image does not contain speed, so "too slow" is partly a guess the model must make. Direction is different: blur, pipe and text all give it.
- Real video gives Cosmos more than motion (several seconds of history), and its prompts are worded differently in the two modes.
- It may not end with the start: in 7 of 14 Cosmos clips made from real video, the ball came back into view after it had left (by eye, small sample).
- One rater (me, Claude), blind to model names. Clips are 5 s, one generation per model, scene and camera in v2.

## Most promising failure to investigate

**Given an image of something already moving, image-to-video models replay the event instead of continuing it.** It is yes-or-no, never happens in reality, repeats across labs and samples, goes unpunished by human raters, and disappears when the model sees
real motion. What is missing is breadth (other objects and scenes) and cause (image, text or training data). No solution is proposed here.

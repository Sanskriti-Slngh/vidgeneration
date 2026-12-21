# Event restart: general, and immune to simple prompting? No, on both counts as stated

2026-12-19. Public videos only, CPU only, nothing generated or spent. Rules, scenes and predictions were fixed before opening the clips concerned (`PREREGISTRATION.md`, hashes in `sha256.txt`).

## Answer

| claim | verdict |
|---|---|
| The failure occurs beyond rolling balls | **Partly general** by the frozen rules. It appears when an object is in mid-motion (dropping, toppling), hardly ever in pouring or cutting |
| Simple prompting cannot resolve it | **Not supported.** Telling the model the current state helps but does not fix it. Wording that never mentions the completed stage gave no restarts at all, in the one model where this can be tested |

![summary](../figures/validation.png)

## Experiment 1: other events

12 models, one clip each, 8 one-way scenes picked by a rule from real recordings. Labelled blind, with 15 hidden real clips.

| event | restarts | what happens |
|---|---|---|
| dropping (potato into water, domino into juice) | 8 of 23 | the falling object rises and is back in the gripper |
| toppling (block row, dominoes with a gap) | 6 of 23 | the tipped block stands up again |
| pouring (glass filling, glass overflowing) | 1 of 24 | the glass is less full again |
| cutting, tearing (orange, paper) | 1 of 24 | the tear closes |
| **all** | **16 of 94 = 17% [6, 29]** | 13 of the 16 then replay the stage |
| hidden real clips | 0 of 15 | |

| frozen rule | needed | found | |
|---|---|---|---|
| real controls flagged | at most 5% | 0% | pass |
| rate | at least 20%, interval above 10% | 17% [6, 29] | fail |
| event families at 15% or more | 3 | 2 | fail |
| models restarting in 2 or more scenes | 6 of 12 | 5 | fail |

- An independent automatic score (is the clip closer to the real *past* than to the real present and future?) agrees with the labels (area under the curve 0.92); no real clip comes near its threshold.
- Trajectory errors were kept apart and are more common: 35 of the 94 clips stall, dissolve or fall wrongly without going back. 1 was a legitimate alternative, 3 were ambiguous.
- Two of the dropping cases are objects that are gripped again without rising. Without them: 15% [5, 26].
- Tool-driven scenes, reported separately as planned: in 8 of 12 clips of a jar lowered over matches the dying flame burns again; the cloth over a teapot is pulled back up in 6 of 12, which a hand could do.
- **Everyday footage** (exploratory, Physion-Eval, 5 other models): 27 randomly drawn clips starting with an open door, open drawer or running stream. None closed and reopened. No real controls; first 5 frames missing.

## Experiment 2: prompts

Cosmos 3 Nano exists with several independently written prompt sets on identical starting images (rolling balls, 4 clips per image).

| prompt says | restarts |
|---|---|
| the completed stage will happen: "the ball begins to emerge from the pipe" | 42 of 48 (88%); another set: 22 of 24 |
| the current state: "already clear of the pipe, the ball continues right" | 24 of 48 (50%) |
| only what comes next: "the ball rolls steadily to the right" | **0 of 24** |

- State against event wording, same 12 images: 38 points fewer restarts [19, 58]. Real, but half the clips still restart, so this does **not** resolve it by the frozen rule.
- The zero was unexpected. A prediction was fixed before testing it on a third prompt set: on the same 6 images event wording gives 19 of 24, 79 points more than forward-only wording [54, 96]. A blind check agrees with the measurement on all 30 clips.
- So **naming the completed stage, even to say it is over, seems to invite it back.** This is a hypothesis: the prompt sets also differ in author, length and settings, and forward-only wording exists for only 2 of the 4 scenes.
- Other models, only with mixed prompts (they add "already underway" but keep "rolls out of the tube"): Seedance 2.5 18 of 48 (38%) against 17 of 28 with plain event prompts; MiniMax H3 0 of 48 against 10 of 28, but that version also has an added training module.

**Correction to the earlier report.** It said that for Cosmos the text is not the main cause. That was wrong. The text alone moves the rate from 0 to 88%. What remains true: one image plus a correct description of the state still fails half the time, and real video input never does.

## Related work

| paper | overlap | not covered there |
|---|---|---|
| [MoPlan](https://arxiv.org/abs/2612.10531) | closest: models ignore prompts that ask for the opposite motion in about half of the cases | undoing or replaying a stage; starting in mid-event |
| [PhysResponse](https://arxiv.org/abs/2611.24419) | response to gravity, friction, initial speed; causal order | same |
| [StateBench](https://arxiv.org/abs/2609.03673) | continuing from an earlier state; explicit state text helps actions but not consistency | repeated stages; a rate of restarts |

Parts of all three were read only as summaries. Practitioners already know the problem: the published [prompt instructions for FLUX 3](https://github.com/felifri/flux3-physics-iq-prompts) say "never let anything return to an earlier state".

## Limits

One laboratory, one clip per model and scene, 8 scenes, so the interval is wide. One rater (me, Claude), blind to model names. The clean prompt comparison covers one model and rolling balls only. I had seen some block-domino clips before.

## What it would take to settle the prompt question

Three models that restart often (PixVerse V5.6, Grok Imagine Video 1.5, Vidu Q3 Pro), 6 starting images (4 rolling, 2 dropping), 3 wordings of equal length by one author (event, state, forward-only), 2 clips each: 108 clips.

| model | list price, 5 s | clips | cost |
|---|---|---|---|
| PixVerse V5.6, 720p, no sound | $0.20 | 36 | $7.20 |
| Grok Imagine Video 1.5, 480p | $0.40 | 36 | $14.40 |
| Vidu Q3 Pro, 540p | $0.35 | 36 | $12.60 |
| **total** | | **108** | **$34.20** |

Prices from fal.ai on 2026-12-19; its overview page lists a different figure for Grok, to be checked first. About $60 at 720p. Not run.

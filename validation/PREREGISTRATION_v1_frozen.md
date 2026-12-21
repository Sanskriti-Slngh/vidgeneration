# Is event restart bias general, and does simple prompting remove it?

Written 2026-12-19, before selecting scenes and before opening any video used here. Known from before: rolling-ball results (`../REPORT.md`), and glimpses of block-domino, dominos-with-space, weight-on-*,
solid-ball-peakaboo and duck-* clips made for other purposes. No new videos are generated.

## Terms

The **starting frame** shows an event under way; some of its **progress** is already visible (a block has tipped, a stream is flowing, a blade is inside the fruit).

| label | meaning |
|---|---|
| **R, restart** | visible progress is undone: the scene goes back to an earlier stage of the event, as it looked before the starting frame. Sub-label `+` if the undone stage is then performed again |
| T, trajectory error | wrong path, speed, shape, stall, vanishing or extra objects, without going back to an earlier stage |
| L, legitimate alternative | going back is physically possible from what is visible (a bounce, a swing, a hand or tool that can lift again) |
| A, ambiguous | cannot be decided from the frames |
| C, continues | none of these |

Only R counts. When in doubt between R and anything else, the other label is used.

## Experiment 1: generalization

**Scenes, chosen from real recordings only, by rule, before any generated clip is opened.** From all Physics-IQ scenarios without a rolling, falling or rotating ball:
1. *Progress is visible:* in both takes, the real frames 0.3 to 1.5 s before the starting frame differ from it in at least 0.1% of the picture.
2. *It is one-way:* in the real 5 s that follow, the scene never comes back closer than 60% of that difference.
3. At most 10 scenarios: the two with the clearest progress from each event family (toppling, pouring and fluids, cutting and tearing, dropping, lowering by a tool, other), then the next clearest.

**One-way or reversible.** Before opening generated clips, each scenario is marked *irreversible* (nothing in view could undo it: toppling, cutting, tearing, pouring in, free fall) or *tool-driven* (a hand or tool could reverse it).
The main result uses irreversible scenarios. Tool-driven ones are reported separately, and there the label L is available.

**Clips:** the same 12 models (one per lab), centre camera, one clip each, plus real take 2 of every scenario and real take 1 of half of them as hidden controls. All shuffled, names removed, labelled by eye next to a strip of the real earlier and later stages.
An automatic score (is the clip closer to the real past than to the real present and future?) is computed for all three cameras as an independent check.

**Outside the laboratory (exploratory):** Physion-Eval, continuations by 5 other models of kitchen and everyday footage (doors, drawers, pouring, sliding). Candidates are taken by caption keywords; whether progress is visible is decided from the first frame alone. There are no real
controls and the first 5 frames of each clip are missing, so this cannot decide the question.

**General** if all hold: (a) real controls labelled R at most 5%; (b) at least 20% of irreversible-scene clips are R, with the 95% interval above 10%; (c) at least 3 event families reach 15%; (d) at least 6 of 12 models restart in 2 or more scenarios.
**Not general** if (b) is below 10%, or only one family reaches 15%. Otherwise **partly general**.

## Experiment 2: prompt control

Same model, same starting image, two kinds of prompt. Prompts are classified from their text alone, before opening clips:
*event* = describes the completed stage as something to be performed ("rolls out of the tube"); *state* = says it is already done or under way and gives the direction, and never asks for the completed stage.

| model | event prompt | state prompt | caveat |
|---|---|---|---|
| Cosmos 3 Nano | GrainSack/WPM-PhysicsIQ, plain i2v, 4 runs | deepkyu, i2v, 4 seeds | same JSON format; written by different people |
| Seedance 2.5 | Rapidata v2, 1 clip; v1, up to 4 | Isoquant i2v, 4 runs | the state version keeps the event sentence and adds continuation instructions, so it is a weaker test |
| MiniMax H3 | Rapidata v2, 1 clip; v1, up to 4 | Atom 1, i2v, 4 runs | "already underway" wording, but the model also has a small add-on (LoRA) |

Scenes: the 4 rolling-ball scenes x 3 cameras, where an audited automatic measure exists (`../src/motion.py`, unchanged), and the irreversible scenes of experiment 1 (by eye) for Cosmos 3 Nano.

**Simple prompting resolves it** if, in most models, the state-prompt rate is at most 10% AND at most a quarter of the event-prompt rate.
**Simple prompting does not resolve it** if, in most models, the state-prompt rate is at least 20% with the 95% interval above 10%. Otherwise **reduces it**. Intervals: bootstrap over scene-camera pairs.

## Final answer

"A generalizable failure that simple prompting cannot resolve" requires *General* and *does not resolve*. Anything else is reported as what it is.

## Deviations

None yet.

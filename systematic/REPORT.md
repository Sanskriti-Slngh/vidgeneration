# Does the wording result hold elsewhere, and is another failure stronger?

2026-12-19. Existing public clips, CPU only. Nothing bought, generated or submitted. Rules were fixed first: [PREREGISTRATION.md](PREREGISTRATION.md).

## Answers

1. **The wording result is not replicated in other labs' models. That direction is paused.** No public data set allows a clean test outside Nvidia's Cosmos family, and the one new clean test (Cosmos 3 Super) was inconclusive.
2. **No failure type is at once general, unpublished and shown to be independent of wording.** Slow motion is the most widespread, but it is already published and my wording test of it turned out weak.
3. **The best lead is narrower: events that do not stop where the set-up stops them.** Domino chains cross a gap or pass a duck, even when the prompt says the far dominoes stay standing (30 of 48 clips). It did not pass my general rule.

![examples](../figures/blocked_examples.jpg)

## Part A: wording and restarts

| test | result |
|---|---|
| Cosmos 3 Super, same 12 images, 4 seeds | "rolls out of the pipe" 32 of 48; "already clear of the pipe" 24 of 48. Difference +17 points [-8, 42]. **My prediction (at least +20, interval above 0) failed** |
| 12 models, two scenes with no pipe in the prompt or picture | 4 of 72 restart (6%), against 50% in the pipe scenes. Predicted at most 15%. Supporting only: the scenes differ too |
| Wan 2.2, two sizes, wording not recorded | 19 of 48 and 21 of 48. Restarts occur there too, but this says nothing about wording |

The earlier zero (0 of 24 with forward-only wording) was not tested again: no other model has public clips with such prompts.

**What was searched:** about 250 Hugging Face data sets, the benchmark's submissions and the known uploads. Wan 2.1 (Morpheus), Wan 2.2, CogVideoX, Kandinsky and Cosmos 3 Edge clips exist, but with one wording, unknown wording, or two wordings that both describe the event from its start. GitHub code search was not available.

## Part B: other failures, same five conditions

| condition | restart (rolling balls) | too slow (2x or more) | blocked event happens, 7 new scenes |
|---|---|---|---|
| 1. real clips at most 5% | 0 of 24, yes | yes in 4 scenes; 3 of 18 recordings disagree by 2x over all scenes | 0 of 32, yes |
| 2. at least 50% of clips | 50%, yes | 73% [64, 81], yes | 17% [7, 27], **no** |
| 3. three quarters of models | 11 of 12, yes | 12 of 12, yes | 4 of 12, **no** |
| 4. three quarters of scenes | **no**: pipe scenes only | yes | 2 of 7, **no** |
| 5. survives correct wording | **no** for Cosmos Nano | passes the rule, but weak test | see below |
| already published | not found | **yes** | partly |

### Too slow

- With prompts that give a time, clips are still at least 2 times too slow in 47 of 60 (Seedance 2.5) and 48 of 61 (MiniMax H3).
- **But those prompts allow more time than reality needs.** The real ball passes the mark in a fraction of a second; the prompts allow 1.2 to 2.5 s, and most clips meet that. So the models did not disobey a correct instruction. No public prompt set gives the true speed.
- Wording does change speed: Cosmos 3 Nano is too slow in 89% of clips with one careful prompt set and in 47% with another.
- [Objects in Generated Videos Are Slower Than They Appear](https://arxiv.org/abs/2512.02016) already reports this and found that prompts with explicit heights and distances do not help. [The Pulse of Motion](https://arxiv.org/abs/2603.14375) reports the same kind of error.

### Events that should not happen

Ordinary prompts, 12 models (11 for dominoes), 3 cameras. No ordinary prompt asks for the event.

| scene | it happens anyway |
|---|---|
| dominoes fall beyond a gap (seen before) | 21 of 33 |
| dominoes fall beyond the duck | 17 of 33; 17 of the 23 clear clips in which the chain ran |
| closed tap pours into the glass | 20 of 36; in 6 of these a hand comes in and opens it |
| two balls that should pass hit each other | 4 of 36 |
| parked balls, plastic domino at a magnet, stable blocks, protected duck | 0 of 141 |

So models do not simply add whatever event is likely. The failure sits in triggered chains and the tap. Gemini, Grok, Pixverse, Vidu and Seedance cross in all 6 domino clips each. Four models never do (AlayaWorld, Dream-X-World, Happy Wan, MiniMax H3), but in three of them the duck chain never ran at all.

**When the prompt states the correct outcome** (blind, 2 seeds):

| scene | Seedance 2.5 | Cosmos 3 Nano (2 prompt sets) | Cosmos 3 Super | total |
|---|---|---|---|---|
| gap | 6 of 6 | 8 of 12 | 1 of 6 | 15 of 24 |
| duck | 5 of 6 | 7 of 12 | 3 of 6 | 15 of 24 |

- Seedance: 6 of 6 with ordinary prompts, 11 of 12 when told the far dominoes stay. Wording does not fix it there. Cosmos has no ordinary-prompt clips to compare with.
- The tap is mostly a wording problem: 10 of 36 when the prompt says nothing flows, and 0 of 6 for Seedance.
- Wording can also cause it: MiniMax H3 goes from 0 of 6 to 10 of 12 with a prompt that says "the chain carries on until it runs out" (that version also has an added training module).

Closest papers: [CausalCascade](https://arxiv.org/abs/2610.15562) (weak response to changed scenes, includes domino chains) and [CRONOS](https://arxiv.org/abs/2605.23699). In the parts I searched, neither reports chains running past a physical stop, or that failure with the outcome written in the prompt. I did not read them in full.

## Limits

- Two domino scenes from one laboratory. That is too few to call it a general failure.
- One rater (me, Claude), blind to model names; one clip per model and camera with ordinary prompts.
- The automatic restart measure matched my blind labels on 33 of 36 new clips. All 3 errors were false alarms on Wan, so the Wan rates are slightly high.
- Prompt sets differ in author, length and settings, not only in the point tested.
- Half of the "already clear" clips for Cosmos 3 Super had been measured before.

## Suggested next step, not started

Test whether "does not stop at a barrier" exists outside these two domino scenes, again with public clips and no cost: other Physics-IQ scenes in which something must halt, and the CausalCascade or CRONOS clips if they are public. If it appears only with dominoes, drop it.

Numbers: `blocked.txt`, `speed_wording.txt`, `window.txt`, `extra.txt`. Scripts are in this folder.

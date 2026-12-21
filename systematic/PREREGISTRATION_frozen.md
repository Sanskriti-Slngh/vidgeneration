# Can public clips replicate the wording result, and is any other failure stronger?

Written 2026-12-19, before downloading or opening any clip named as new below. Existing public clips only, CPU only, nothing generated, nothing bought.
Already seen: everything in `../REPORT.md` and `../validation/REPORT.md`. Prompts and real recordings were read and viewed first; generated clips of the new sets were not.

## Part A. Wording and restarts in other models

A **clean contrast** needs the same model, the same starting images, and two prompt sets of which one asks for the completed stage ("rolls out of the pipe") and the other says it is done or never mentions it.

| set | models | contrast | use |
|---|---|---|---|
| A1 akashgokul `superi2v` against deepkyu `cosmos3-super-i2v` | Cosmos 3 Super (larger sibling of Nano) | event against "already clear of the pipe"; 4 rolling scenes x 3 cameras x 4 seeds each | the only new clean contrast. Same family as Nano, and the two packages may use different checkpoints |
| A2 yongyizang `physicsiq-candidates` | Wan 2.2 A14B, Wan 2.2 5B | none: wording not recorded | only shows whether restarts occur; seeds 0 to 3 |
| A3 Rapidata v2, ball-rolls-on-glass and rolling-reflection | the same 12 models | these prompts never mention a pipe ("rolls from the wooden table over the glass", "rolls slowly towards the kettlebell") | across labs, but the scene differs too, so it is supporting evidence only |

Rejected from their text: Morpheus (Wan 2.1 plain and enhanced: both describe the event from its beginning), Cosmos 3 Edge (both sets "out of the pipe"), rockislp Wan 2.2 5B and CogVideoX (one wording), Kandinsky-WM (one prompt set).

Measure: A1 and A2 use `../src/motion.py` unchanged. A3 is labelled by eye, blind, with hidden real clips.
Predictions: A1 event minus state at least +20 points with the 95% interval above 0. A3 at most 15% restarts (pipe scenes: 50%).
**Replicated across other models** needs a clean contrast, interval above 0, in at least two models from labs other than Nvidia. If no such data exist, the direction is paused and that is written down.

## Part B. Is there a stronger, more systematic failure that wording cannot explain?

Same five conditions for every failure type:
1. real recordings show it in at most 5% of clips;
2. at least 50% of generated clips show it, 95% interval above 35% (restart on its best scenes: 50%);
3. at least 25% of clips in at least three quarters of the models;
4. at least 25% of clips in at least three quarters of the scenes where it can be measured, and at least 3 scenes;
5. **wording:** with prompts that state the right outcome or timing, at least 25% of clips still show it and at least half the same model's rate with the ordinary prompt, in at least 2 model families.
Whether it has been published is reported next to it, not used as a condition.

**B1 Too slow.** Moving-object scenes, at least 2 times slower than the real object (as in `../src/analyze.py`). The ordinary prompt already says "constant framerate in real-time". Prompt sets that state timing: Isoquant on Seedance 2.5 ("Complete the described motion by 1.5 seconds"),
Atom 1 on MiniMax H3 ("0s-1.5s ... completion at real-world speed within this window"), deepkyu on Cosmos 3 Nano and Super (a timed script in which the ball has gone by 0:02). Cosmos with akashgokul's prompts is the opposite: its script gives the ball until about 0:03 to 0:05.
Rolling scenes are measured already; the three falling scenes are new clips. Gravity cannot be changed by wording, so falling scenes are also reported alone.

**B2 An expected event happens although the set-up prevents it.** No ordinary prompt asks for it.

| scene | must not happen | status |
|---|---|---|
| dominos-with-space | dominoes beyond the gap fall | seen before |
| weight-on-ceramic | mug breaks or is crushed | seen before |
| duck-static | duck moves or changes | seen before |
| ball-hits-nothing | the parked balls are hit or move | new |
| two-balls-pass | the balls hit or deflect each other | new |
| glass-stays-same | liquid flows or a level changes | new |
| magnet-domino | the plastic domino is pulled to the magnet or leaves the disc | new |
| weight-protects-duck | the duck moves | new |
| stable-blocks | the structure falls | new |
| duck-and-dominos | dominoes beyond the duck fall | new |

12 models x 3 cameras, one clip each, plus real take 2 (all) and real take 1 (half) as hidden controls; shuffled, names removed, labelled E (it happens), N (it does not), U (cannot tell). When in doubt, N. The decision uses the 7 new scenes only.
Wording: prompts that state the correct outcome, for scenes in which at least 25% of ordinary clips fail: GrainSack and deepkyu on Cosmos 3, Isoquant on Seedance 2.5, Atom 1 on MiniMax H3.

Predictions: B1 meets all five. B2 fails condition 2 or 4: I expect it to be mainly a domino problem.
Intervals: bootstrap over scene-camera pairs (2000 draws). Nothing is added after the results except under "Deviations".

## Deviations


# Finding one systematic failure in modern video models

Written 2026-12-19, after looking at contact sheets of 12 scenarios (centre camera, models FLUX 3 Max, Gemini Omni 1.1 Flash, Wan 3.0, Cosmos 3 Nano)
and before measuring anything. Those 4 models on the centre camera are the **discovery set**. The other 9 models, the other two cameras, and the separate 4-sample
generations of Rapidata v1 are the **confirmation set**. No training, no cluster, CPU only. The analysis stops at a report.

## Material

| source | used for |
|---|---|
| Physics-IQ, real recordings, both takes, 5 s after the starting frame | ground truth (take 1) and **control (take 2)**: whatever take 2 is flagged for is a fault of the measurement |
| Rapidata World Models Physics v2: 1 clip per model, scenario and camera | main analysis; human votes |
| Rapidata v1: 4 clips per model and scenario | does the failure repeat across samples of the same model? |
| VideoPhy-2: 3,397 rated clips of 7 older models, text prompts only, no real recordings | do human raters report the same kind of failure elsewhere? |

Models: the best-voted participant of each of 12 labs (`src/select_models.py`). Starting image and prompt are the same for all.

## Scenarios (13), chosen for what they isolate

| question | scenarios |
|---|---|
| motion state at the start | roll-front-box, roll-behind-box, ball-train, ball-rolls-off (ball already rolling); ball-and-block-fall, ball-in-basket (already falling) |
| object permanence | roll-behind-box (hidden on the way) against roll-front-box (never hidden); solid-ball-peakaboo (ball under a basket) |
| cause and effect | dominos-with-space (the gap stops the chain) against block-domino (no gap) |
| material | weight-on-paper (cup is crushed) against weight-on-ceramic (mug holds) |
| identity | duck-static (nothing should happen), teapot-rotates |

## Measurements

Clips are brought to 640 x 360, 30 fps, aligned to the real starting frame. Objects are found by difference from the real empty background and followed from their known starting
position. Distances are in object diameters.

| name | definition | failure if |
|---|---|---|
| restart | largest move AGAINST the real direction before the object first gets 1 diameter ahead, or it disappears back into where it came from | at least 1 diameter |
| event time | time until the object reaches a point downstream that both real takes reach, divided by the real time | at least 2x |
| never happens | the object never reaches that point in 5 s | - |
| permanence | after being hidden, exactly one matching object comes out on the correct side | none, or more than one |
| count | number of matching objects in view at any time | more than in the real clip |
| gap crossed | a domino beyond the gap falls | any |
| outcome | cup crushed / mug intact, as in both real takes | differs |
| identity drift | change of the object's size and colour from start to end, beyond the real change | over 25% in area, or a colour change over 10 (CIELAB) |
| spontaneous change | change of a scene in which nothing happens | over 3x the real one |

Automatic labels are audited against my own labels from contact sheets, made before seeing the automatic ones.

## What counts as a systematic failure

1. **The control passes:** flagged in at most 5% of real clips.
2. **Across models:** flagged in at least 25% of clips for at least 9 of the 12 models.
3. **Across scenes:** at least 3 scenarios and all 3 cameras.
4. **Holds on the confirmation set** at no less than half its discovery rate.

Ranked afterwards by rate, by how clear-cut it is (no reasonable alternative reading), and by whether better models have it less. Intervals: bootstrap over scenario-camera pairs.

## Deviations

1. *Before any measurement:* `ball-in-basket` replaced by `ball-in-sand` and `duck-falls-in-box` (now 14 scenarios). The basketball is too large in the frame for a one-diameter rule, and it
   really bounces back up. The two new scenes show a small object in mid-fall.
2. *After the main analysis, before this test:* duplicates are dropped (21 false alarms among 43 clips I had checked by eye). Domino gap, cup, mug and hidden ball use my blind labels of every clip, because the automatic
   gap measure had 4 false alarms among 12. Event time is judged only in the 4 scenes whose real takes agree within a factor of 2 (in the others the real event lasts 1 to 4 frames).
3. *Extra test on existing videos, fixed before looking:* Cosmos 3 Nano and Super, the same 4 rolling scenes and 3 cameras, seeds 0 and 1, generated from one image (i2v) and from several seconds of real video (v2v), published by
   deepkyu on Hugging Face. Reading: restart rate with video at most a quarter of the rate with one image = the models fail to infer motion from the still image; at least three quarters = the prompt text is the likelier cause; in between = both.

# Falling ball: three generations vs the real clip

Prompt: A brown tennis ball and an orange block fall from two clamps onto a white cushioned surface in front of a plain grey wall. The ball bounces once and comes to rest. Static camera, real footage.

Settings (identical for every seed): 832x480, 17 frames, 50 UniPC steps, shift 8, guidance 6, float32.

## Technical validation

| seed | exit | seconds | passed | failed checks |
|---|---|---|---|---|
| 0 | 0 | 397 | yes | - |
| 1 | 0 | 403 | yes | - |
| 2 | 0 | 403 | yes | - |

## Raw latent distance to the real clip's latent (relative L2; not a failure measure)

| latent | overall | per latent frame 0 / 1 (landing, bounce) / 2 / 3 / 4 | std vs real |
|---|---|---|---|
| real, mirrored (valid alternative) | 0.628 | 0.726 / 0.705 / 0.611 / 0.589 / 0.608 | - |
| real, started 2 frames (0.13 s) later (valid alternative) | 0.205 | 0.440 / 0.342 / 0.135 / 0.119 / 0.109 | - |
| generated, seed 0 | 1.207 | 1.455 / 1.328 / 1.205 / 1.111 / 1.163 | 1.41 |
| generated, seed 1 | 1.043 | 1.183 / 1.148 / 1.020 / 0.980 / 1.027 | 1.40 |
| generated, seed 2 | 1.081 | 1.243 / 1.127 / 1.052 / 1.021 / 1.099 | 1.41 |

## Ball motion (existing colour tracker, ball colour from the original; y in pixels, 480 high)

| video | followed | lowest point frame | impact frame | largest jump (diameters) | size range (x median) | moved in last 6 frames px | y at frames 0, 1, 2, 3, 4, 8, 16 |
|---|---|---|---|---|---|---|---|
| original | 17 / 17 | 2 | 3 | 1.92 | 0.71-1.01 | 0.2 | 134, 235, 338, 324, 324, 324, 324 |
| oracle | 17 / 17 | 2 | 3 | 1.94 | 0.70-1.13 | 0.1 | 134, 235, 338, 325, 327, 324, 324 |
| seed 0 | 0 / 17 | - | - | - | - | - | - |
| seed 1 | 0 / 17 | - | - | - | - | - | - |
| seed 2 | 0 / 17 | - | - | - | - | - | - |

## Categories (automatic, provisional until the pictures are checked)

| video | tracker failures | physical flags | category |
|---|---|---|---|
| original | - | ['jump of 1.9 diameters in one frame'] | physical flags: check visually |
| oracle | - | ['jump of 1.9 diameters in one frame', 'size changes 0.70-1.13 of median'] | physical flags: check visually |
| seed 0 | ['no ball-coloured region in the first frame'] | - | undetermined (tracker failure): check visually |
| seed 1 | ['no ball-coloured region in the first frame'] | - | undetermined (tracker failure): check visually |
| seed 2 | ['no ball-coloured region in the first frame'] | - | undetermined (tracker failure): check visually |

## How the scene forms (clean-latent estimate vs final latent and vs the real latent)

| seed | step (sigma): estimate-to-final / estimate-to-real |
|---|---|
| 0 | 0 (1.00): 1.79 / 2.93; 10 (0.97): 0.43 / 1.17; 20 (0.92): 0.23 / 1.19; 30 (0.84): 0.17 / 1.19; 35 (0.77): 0.15 / 1.20; 40 (0.67): 0.11 / 1.20; 43 (0.57): 0.09 / 1.20; 45 (0.47): 0.07 / 1.20; 47 (0.34): 0.04 / 1.20; 48 (0.25): 0.02 / 1.20; 49 (0.14): 0.00 / 1.21 |
| 1 | 0 (1.00): 1.74 / 2.88; 10 (0.97): 0.45 / 1.02; 20 (0.92): 0.22 / 1.03; 30 (0.84): 0.17 / 1.03; 35 (0.77): 0.14 / 1.03; 40 (0.67): 0.11 / 1.03; 43 (0.57): 0.09 / 1.03; 45 (0.47): 0.07 / 1.04; 47 (0.34): 0.04 / 1.04; 48 (0.25): 0.02 / 1.04; 49 (0.14): 0.00 / 1.04 |
| 2 | 0 (1.00): 1.69 / 2.84; 10 (0.97): 0.39 / 1.01; 20 (0.92): 0.29 / 1.09; 30 (0.84): 0.20 / 1.06; 35 (0.77): 0.15 / 1.06; 40 (0.67): 0.12 / 1.07; 43 (0.57): 0.09 / 1.07; 45 (0.47): 0.07 / 1.07; 47 (0.34): 0.04 / 1.08; 48 (0.25): 0.02 / 1.08; 49 (0.14): 0.00 / 1.08 |

## Visual review (by eye, comparison.png and x0hat.png; written after the automatic tables)

**Tracker failures, all three seeds.** The colour tracker uses the real ball's brown. Every seed made a differently coloured ball (seeds 0 and 1 orange, seed 2 yellow-green), so it found nothing in any frame. This is a colour mismatch, not evidence about motion. The physics of all three seeds is judged by eye only, with no measurements.

**The automatic physical flags are not usable on this clip.** The "jump > 1.5 diameters" flag fires on the real video (1.9 diameters/frame in a real free fall at 15 fps). The size flag fires on the oracle (motion blur). Neither threshold separates real behaviour from failure here.

None of the three is a physically valid alternative outcome. Each has at least one failure that a real-world variant of the scene could not produce:

| seed | scene | genuine failures (by eye) | prompt mismatches (not physics) |
|---|---|---|---|
| 0 | small orange ball sits on the far edge of a mattress, motionless for all 17 frames | a second, large orange ball **appears from nothing** at frame 6 (blurred at first) and then rests on the mattress | no fall, no block, no bounce, no clamps above the scene |
| 1 | orange tennis-style ball in mid-air, descends to the mattress by frame 12 | ball **hangs almost still, unsupported**, for about the first 8 frames (~0.5 s), far too slow for free fall; its seam is visible only at frame 0 (**identity/texture change**) | no block, no clamps above the scene; the bounce is not visible |
| 2 | two yellow-green tennis balls in mid-air, an orange cube on the mattress | the left ball **turns into the orange block** while falling (frames 1–3: a ball with an orange smear, then a cube); the right ball **falls very slowly** (~12 frames to land) | two balls instead of one ball and one block |

**Shared artifact.** The final frames of every seed show speckle or blockiness on the plain wall. Horizontal gradient in the wall band rises toward the end: seed 2 goes from 0.24 to 0.46 between frames 12 and 16, seed 0 from 0.27 to 0.34. On the real latent, the same decoder adds no such increase (oracle vs real stays 0.15–0.18 per frame). The speckle is already faintly visible in the step-40 estimate (sigma 0.67). It is therefore in the generated latent, not added by the decoder.

**When the scene is decided.** By step 10 (sigma 0.97) each estimate is 0.39–0.45 (relative L2) from its own final latent. Its distance to the real latent is already at its final value (1.0–1.2) and stays there. Layout and objects are fixed in the first ~10 of 50 steps, and the later steps refine them.

## When the failures form (all 11 saved clean-latent estimates decoded per seed; VAE only, no transformer)

Files: `seed<k>/x0hat_all/step<NN>.npy`, `sheet.png` (rows = steps, columns = frames); `crops_seed0_extra_ball.png`, `crops_seed2_ball_to_block.png`, `crops_seed1_fall.png`. Re-decoding the final latent reproduces the saved `generated.npy` exactly. Saved estimates are sparse (steps 0, 10, 20, 30, …). A change between 10 and 20 or between 20 and 30 cannot be placed more precisely without re-running the transformer. Estimates are CFG-guided posterior means, so the high-noise ones are blurred averages. All timings are by eye.

| event | first visible | after that |
|---|---|---|
| seed 0: extra large ball | **step 10 (sigma 0.97)**: dark blob on the mattress at the right place, from frame 5 on | step 20: a sharp ball that appears in mid-air at frame 5, drops ~1 diameter and rests. Identical timing and position at every later step; only sharpened |
| seed 1: slow fall | landing spot (frames 10+) is a faint smudge at step 10; **whole trajectory set at step 20 (sigma 0.92)** | positions at steps 30–49 match step 20. The seam appears only at frame 0, from step 40 (late texture) |
| seed 2: ball becomes block | step 20: an orange ball falls and lands at frame 3 *as a ball* (trajectory set). **The ball/block split appears at step 30 (sigma 0.84)**: yellow-green ball in frames 0–1, smear at frame 2, orange block from frame 3 | unchanged through step 49. The frame-2 transition is never resolved, and from step 40 an orange streak trails under the frame-1 ball (worse late) |
| seed 2: slow right ball | set at step 20 | unchanged |
| wall speckle, last frames | step 35–43 (seed 1 from 35, seed 0 from 43) | grows to the final step |

**Correction to the earlier visual review.** Seed 1's ball does not hang still. It descends at a nearly constant, slow speed and lands around frame 9–10. Rough reading from the crops: with a ~37 px ball (6.7 cm), the acceleration is about 1/20–1/30 of g. Seen alone, that could be slow motion. In seed 2, though, the left object lands by frame 3 while the right ball takes ~12 frames in the same shot, so the two objects have inconsistent fall speeds.

**Summary.** Where and when objects appear, and their trajectories, are fixed in the first 20 of 50 steps (sigma ≥ 0.92). Object identity/category could still change up to step 30 (sigma 0.84). From step 30–35 on, no structural change occurs. Later steps sharpen texture and add late artifacts (wall speckle, the seed-2 streak). No physical error is corrected at any later step.

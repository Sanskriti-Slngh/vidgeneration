# Blind scores, PhaseLock vs compute-matched (written before blind_key.json was opened)

Criteria: `fewstep_criteria.md` + `fewstep_criteria_amendment1.md`, unchanged. Scorer: Claude, by eye, from `blind/`.

**Partial blinding.** P01 and P02 are almost identical to the 50-step seed 0 and seed 1 videos I had already seen, so I recognised their scenes. P06 is close to the seed 1 scene.

Positions were read from thumbnails (±2 px).

| code | readability | B count / persistence | C identity | D motion | E verdict | I1 fall | I2 impact | I3 bounce | I4 settle | motion planning successful | quality | late speckle | prompt mismatches |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P01 | readable | **fail**: large ball appears from nothing at frame 5 | pass | pass otherwise | **physically incorrect** | occurs (after appearing) | occurs | no | occurs | no | clear | **yes** | orange; no block |
| P02 | readable | pass | minor (seam at frame 0 only) | slow, accelerating fall; 0.2–0.25 diameter/frame early, borderline → ambiguous | **ambiguous** | occurs | occurs (~frame 10) | no | occurs | **yes (ambiguous)** | clear | **yes** (blocky wall) | orange; no block |
| P03 | readable | pass: the ball **enters from the top edge** (smudge at the top edge in frame 4, high at frame 5) | pass | pass: falls ~2.6 diameters/frame, the cushion deforms at impact (frame 6–8), rests | **physically valid** (valid alternative) | occurs | occurs | no | occurs | **yes** | clear | mild | the block stands on the cushion and never falls; no clamps above; **ball is brown** (matches the prompt) |
| P04 | readable | pass | minor (seam) | pass: falls from frame 0 to contact by frame 1, rests | **physically valid** | occurs | occurs (frame 1) | no | occurs | **yes** | clear | **yes, strong** (flakes from frame 10) | orange; no block |
| P05 | readable | pass (two balls throughout) | borderline: the right ball looks pale/cream at frame 12, orange again at frame 14 (impact highlight?) | D(iv) **undetermined**: releases before frame 0, heights differ by 1.6x. The right ball appears to **slow down** in frames 4–10 while falling; no pre-registered criterion covers this → ambiguous | **ambiguous** | occurs | occurs (left frame 3, right ~11–12) | no | occurs | **yes (ambiguous)** | clear | **yes** (hexagonal wall pattern) | two balls, no block; orange |
| P06 | readable | pass | minor (seam) | slow, accelerating fall, lands ~frame 11 → ambiguous (possible slow motion) | **ambiguous** | occurs | occurs | no | occurs | **yes (ambiguous)** | clear | mild | orange; no block |

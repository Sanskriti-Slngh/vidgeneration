# Step 1, revised visibility-aware protocol: remaining clips

Quantitative criteria need at least 12 fully visible frames (set before these clips were measured); shorter sequences are descriptive only.

## Visibility (original only)

| clip | fully visible | partly visible | method |
|---|---|---|---|
| fall | 49 (0-48) | - | visual inspection of the original (frames 0-4, 6, 8, 12, 24, 48 checked): the ball is in view in every frame; it lands on the cushion around frame 2 and stays. The change-from-median rule (visible.py) does not apply: the ball at rest is part of the median, so it reported frames 0-3 only and switched to the falling block at frame 2. |
| duck | 2 (0-1) | [2] | change-from-median rule (visible.py: frames 0-2), checked visually on enlarged frames 0-4 of the original: fully visible in 0 and 1, partly hidden by the box rim in 2, inside the box (not visible) from 3 on. |

## Moving object vs static background

| clip | frames | object MAE | object PSNR dB | background MAE | background PSNR dB | whole-frame PSNR dB |
|---|---|---|---|---|---|---|
| fall | 49 | 2.44 | 37.6 | 0.92 | 44.7 | 44.6 |
| duck | 3 | 4.45 | 31.7 | 0.81 | 46.3 | 46.4 |

## Detections

| clip | tracker valid on original | found in original (fully visible) | found in reconstruction (fully visible) | missing in reconstruction | tracker misses on original |
|---|---|---|---|---|---|
| fall | yes | 49 / 49 | 49 / 49 | none | none |
| duck | yes | 2 / 2 | 2 / 2 | none | none |

## Physical property

| clip | position error, median px (diameters) | path length ratio | event frame orig / recon | area ratio | colour shift dE |
|---|---|---|---|---|---|
| fall | 0.2 (0.01) | 1.034 | 3 / 3 | 1.018 | 0.3 |
| duck (descriptive) | 0.5 (0.02) | 0.972 | None / None | 1.043 | 1.5 |

## Criteria

| clip | median position error <= 0.25 object diameters | path length within 10% | collision / impact frame within 1 processed frame | median area within 20% |
|---|---|---|---|---|
| fall | pass | pass | pass | pass |
| duck | descriptive only | descriptive only | descriptive only | descriptive only |

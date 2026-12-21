# Step 1: VAE round trip of real Physics-IQ clips

## Pixels

| clip | scene | PSNR mean (min) dB | SSIM mean (min) | PSNR by chunk position 0 / 1 / 2 / 3 / 4 | temporal error | sharpness | brightness |
|---|---|---|---|---|---|---|---|
| roll | roll-front-box | 42.7 (41.9) | 0.969 (0.961) | 42.1 / 42.7 / 42.7 / 42.7 / 42.7 | 31.7% | 0.95 | 0.998 |

## Detections (counted separately; missed frames are never folded into the errors)

| clip | tracker valid on original | found in original | found in reconstruction | missing in reconstruction (frames) | only in reconstruction (frames) |
|---|---|---|---|---|---|
| roll | NO: the tracker follows the object in under 80% of the original's frames | 9 / 49 | 9 / 49 | 0  | 0  |

## Physical property (tracker set up on the original only; errors over frames found in both)

| clip | property | position error, median px (diameters) | path length ratio | event frame orig / recon (shift) | area ratio | colour shift dE |
|---|---|---|---|---|---|---|
| roll **(INVALID: for inspection only)** | motion: a ball rolls across, in front of a box | 1.0 (0.05) | 0.998 | 1 / 1 (0) | 1.065 | 0.6 |

## Provisional criteria

| clip | median position error <= 0.25 object diameters | path length within 10% | collision / impact frame within 1 processed frame | median area within 20% |
|---|---|---|---|---|
| roll | **INVALID** (no verdict) | **INVALID** (no verdict) | **INVALID** (no verdict) | **INVALID** (no verdict) |

Check <clip>/tracks.png first (frames 0, 6, 12, 18, 24, 30, 36, 42, 48): green = track on the original, magenta = on the reconstruction, cyan = object outline found, MISSED = not found. A wrong object in the original column makes that clip's physical rows meaningless.

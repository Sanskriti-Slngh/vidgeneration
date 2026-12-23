# Follow-up experiments (validation, FVD on 1024 videos, real-vs-real floor 19.4; lower is better)

## 1. Overfit 128 fixed videos

Teacher-forced loss per level: [0.0, 0.001, 0.004, 0.01, 0.016, 0.024, 0.037, 0.068]. Reconstruction PSNR vs ground truth: 25.8.

| decoding | generated codes equal to the true codes, per level | PSNR vs ground truth | PSNR vs reconstruction |
|---|---|---|---|
| greedy | 100% / 100% / 100% / 100% / 100% / 100% / 100% / 100% | 25.81 | 99.6 |
| T=1 | 100% / 100% / 100% / 99% / 98% / 98% / 96% / 94% | 25.4 | 35.84 |

## 2. Decoder sensitivity: corrupt the true codes, then decode

| codes replaced | multiscale, random | single-scale, random | multiscale, near | single-scale, near |
|---|---|---|---|---|
| 5% | 23 | 27 | - | - |
| 25% | 42 | 25 | 23 | 24 |
| 50% | 154 | 74 | 27 | 21 |
| 85% | 470 | 340 | 56 | 32 |
| 100% | - | - | - | 48 |

What fills the fine levels when the coarse levels are true:

| fine levels | levels 4-7 (4 true levels) | levels 6-7 (6 true levels) |
|---|---|---|
| left out | 87 | 30 |
| near-miss codes (100% wrong) | 44 | 25 |
| uniformly random codes | 379 | 160 |
| NCM, greedy | 117 | 43 |
| NCM, T = 1 | 216 | 77 |

## 3. Matched training videos

| model | T = 1 | T = 0.4 | greedy |
|---|---|---|---|
| NCM, 72k videos | 308 | 155 | 146 |
| NCM, 160k videos | 196 | 145 | 131 |
| MaskGIT, 72k videos | 166 | 109 | 143 |
| MaskGIT, 160k videos | 91 | 93 | 112 |

## 4. MaskGIT refinement inside NCM's levels

| steps per level | T = 1 | T = 0.4 | greedy |
|---|---|---|---|
| 1 | 351 | - | 195 |
| 2 | 344 | - | - |
| 4 | 307 | - | - |
| 8 | 282 | 195 | 189 |

Is the gain from codes informing each other, or only from keeping confident guesses? In the blind control the model
keeps confident guesses as usual but never sees them (T = 1):

| model | 1 step | 8 steps, blind | 8 steps |
|---|---|---|---|
| NCM, refinement inside levels | 351 | 282 | 282 |
| MaskGIT (160k videos) | 230 | 201 | 91 |

Loss on hidden codes (nats) when a fraction of the same level's true codes is revealed:

| revealed | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 | single-scale MaskGIT |
|---|---|---|---|---|---|---|---|---|---|
| 0% | 2.26 | 4.29 | 4.33 | 4.40 | 5.51 | 5.59 | 5.83 | 4.76 | 3.96 |
| 25% | 2.26 | 4.25 | 4.35 | 4.43 | 5.52 | 5.60 | 5.83 | 4.73 | 2.06 |
| 50% | 2.26 | 4.24 | 4.38 | 4.46 | 5.53 | 5.61 | 5.83 | 4.73 | 1.89 |
| 75% | 2.26 | 4.18 | 4.44 | 4.48 | 5.56 | 5.62 | 5.85 | 4.74 | 1.82 |
| 90% | 2.26 | 4.26 | 4.47 | 4.53 | 5.58 | 5.65 | 5.87 | 4.76 | 1.81 |

## 5. Spatial-only hierarchy

| hierarchy | reconstruction | T = 1 | T = 0.4 | greedy | soft |
|---|---|---|---|---|---|
| time and space | 23 | 308 | 155 | 146 | 130 |
| space only | 22 | 250 | 252 | 260 | 150 |

## 6. Deterministic bounces (validation videos with reflecting walls, 72k training videos each)

| model | T = 1 | T = 0.4 | greedy |
|---|---|---|---|
| NCM | 316 | 160 | 135 |
| MaskGIT | 175 | 118 | 132 |

Repeat last frame: 198; reconstruction: multiscale 23, single-scale 28

## 7. Does longer training help NCM? (72k vs 160k training videos)

Validation (1024 videos):

| model | T = 1 | T = 0.4 | greedy | soft | greedy, stop after 6 levels |
|---|---|---|---|---|---|
| NCM, 72k videos | 308 | 155 | 146 | 130 | 110 |
| NCM, 160k videos | 196 | 145 | 131 | 72 | 98 |

Test (2048 videos, floor 10.2):

| model | T = 1 | T = 0.4 | greedy | soft | greedy, stop after 6 levels |
|---|---|---|---|---|---|
| NCM, 72k videos | 303 | 148 | 136 | 130 | 106 |
| NCM, 160k videos | 195 | 133 | 126 | 69 | 97 |
| MaskGIT, 72k videos | 156 | 104 | 135 | - | - |
| MaskGIT, 160k videos | 81 | 85 | 108 | - | - |

Soft decisions for both methods (validation). MaskGIT's decoder gets the expected code vector from the step that fixed each code:

| model | NCM, 8 levels | MaskGIT, 1 step | MaskGIT, 8 steps, T = 1 | MaskGIT, 8 steps, T = 0.4 | MaskGIT, 8 steps, greedy |
|---|---|---|---|---|---|
| 72k videos | 130 | 249 | 213 | 174 | 178 |
| 160k videos | 72 | 229 | 107 | 117 | 133 |

MaskGIT, 160k videos, more settings (test): T = 0.7 74, 16 steps 70, 32 steps 69, soft 1 step 219, soft 8 steps T = 1 97, soft 8 steps T = 0.4 110

Do the generated fine levels help? (validation, true coarse levels given)

| fine levels | levels 4-7 (4 true levels) | levels 6-7 (6 true levels) |
|---|---|---|
| left out | 87 | 30 |
| NCM, 72k videos, greedy | 117 | 43 |
| NCM, 160k videos, greedy | 80 | 33 |
| NCM, 72k videos, T = 1 | 216 | 77 |
| NCM, 160k videos, T = 1 | 123 | 41 |

Held-out loss per level (nats per code, true coarser levels given):

| model | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
|---|---|---|---|---|---|---|---|---|
| NCM, 72k videos | 2.25 | 4.12 | 4.13 | 4.16 | 5.22 | 5.27 | 5.60 | 4.58 |
| NCM, 160k videos | 2.05 | 3.72 | 3.62 | 3.50 | 4.46 | 4.28 | 4.66 | 3.85 |

## 8. Random coarse levels, soft decisions for the rest (NCM, 160k videos, T = 1)

| method | val FVD | test FVD | SSIM best@10 | SSIM mean | spread, pixels | correlation with true spread |
|---|---|---|---|---|---|---|
| NCM, random levels: none (fully soft) | 72 | 69 | 0.666 | 0.666 | 0.00 | - |
| NCM, random levels: first 1 | 71 | 66 | 0.684 | 0.660 | 2.74 | 0.33 |
| NCM, random levels: first 2 | 69 | 64 | 0.689 | 0.646 | 4.72 | 0.44 |
| NCM, random levels: first 3 | 68 | 66 | 0.683 | 0.640 | 5.08 | 0.43 |
| NCM, random levels: first 4 | 78 | 71 | 0.679 | 0.636 | 5.22 | 0.44 |
| NCM, random levels: first 6 | 106 | - | - | - | - | - |
| NCM, random levels: all 8 (plain sampling) | 196 | 195 | 0.669 | 0.626 | 5.37 | 0.44 |
| NCM, 72k videos, random levels: first 3 | 96 | 93 | 0.659 | 0.612 | - | - |
| MaskGIT, 8 steps, T = 1 | 91 | 81 | 0.663 | 0.621 | 5.16 | 0.28 |
| MaskGIT, 8 steps, T = 0.7 | 83 | 74 | 0.677 | 0.641 | 5.04 | 0.34 |
| MaskGIT, 32 steps, T = 1 | 76 | 69 | 0.668 | 0.621 | 6.55 | 0.19 |
| true futures (a second, independent set) | - | - | - | - | 4.22 | 0.94 |

## Test results

| method | sampler | NFE | ms / video | FVD (N=2048) | SSIM best@10 | PSNR best@10 | SSIM mean | PSNR mean |
|---|---|---|---|---|---|---|---|---|
| recon (multiscale tokenizer) | - | - | - | 19.2 | 0.960 | 26.04 | 0.960 | 26.04 |
| recon (single-scale tokenizer) | - | - | - | 24.7 | 0.965 | 26.43 | 0.965 | 26.43 |
| NCM (160k videos) | temperature=1.0, soft=True, soft_from=2 | 8 | 8.29 | 64.0 | 0.689 | 14.47 | 0.646 | 13.65 |
| NCM (160k videos) | temperature=1.0, soft=True, soft_from=3 | 8 | 8.24 | 65.8 | 0.683 | 14.38 | 0.640 | 13.55 |
| NCM (160k videos) | temperature=1.0, soft=True, soft_from=1 | 8 | - | 66.3 | 0.684 | 14.33 | 0.660 | 13.86 |
| MaskGIT | steps=32, temperature=1.0 | 32 | 86.27 | 68.5 | 0.668 | 13.79 | 0.621 | 12.90 |
| NCM (160k videos) | soft=True | 8 | 8.37 | 69.4 | 0.666 | 13.96 | 0.666 | 13.96 |
| MaskGIT | steps=16, temperature=1.0 | 16 | 43.66 | 70.5 | 0.667 | 13.80 | 0.619 | 12.95 |
| NCM (160k videos) | temperature=1.0, soft=True, soft_from=4 | 8 | - | 71.2 | 0.679 | 14.28 | 0.636 | 13.46 |
| MaskGIT | steps=8, temperature=0.7 | 8 | 22.53 | 74.3 | 0.677 | 13.93 | 0.641 | 13.19 |
| MaskGIT | steps=8, temperature=1.0 | 8 | 22.27 | 80.8 | 0.663 | 13.82 | 0.621 | 13.09 |
| MaskGIT | steps=8, temperature=0.4 | 8 | 22.33 | 84.8 | 0.689 | 14.03 | 0.655 | 13.26 |
| NCM | temperature=1.0, soft=True, soft_from=3 | 8 | 8.26 | 93.4 | 0.659 | 14.20 | 0.612 | 13.40 |
| NCM (160k videos) | temperature=0, max_levels=6 | 6 | 3.50 | 96.9 | 0.662 | 13.83 | 0.662 | 13.83 |
| MaskGIT | steps=8, temperature=1.0, soft=True | 8 | 23.15 | 97.0 | 0.668 | 14.20 | 0.626 | 13.45 |
| MaskGIT | steps=1, temperature=0 | 1 | 3.41 | 102.5 | 0.670 | 14.15 | 0.670 | 14.15 |
| MaskGIT (72k videos) | steps=8, temperature=0.4 | 8 | 22.69 | 104.1 | 0.678 | 13.74 | 0.648 | 13.06 |
| NCM | temperature=0, max_levels=6 | 6 | 3.43 | 105.7 | 0.643 | 13.25 | 0.643 | 13.25 |
| MaskGIT | steps=8, temperature=0 | 8 | 20.45 | 107.8 | 0.695 | 14.08 | 0.663 | 13.34 |
| MaskGIT | steps=8, temperature=0.4, soft=True | 8 | 23.20 | 110.4 | 0.691 | 14.31 | 0.658 | 13.54 |
| NCM (160k videos) | temperature=0 | 8 | 7.59 | 126.2 | 0.664 | 13.58 | 0.664 | 13.58 |
| NCM | soft=True | 8 | 8.25 | 130.4 | 0.645 | 13.82 | 0.645 | 13.82 |
| NCM (160k videos) | temperature=0.4 | 8 | 8.14 | 132.8 | 0.687 | 14.20 | 0.657 | 13.52 |
| MaskGIT (72k videos) | steps=8, temperature=0 | 8 | 20.92 | 135.4 | 0.683 | 13.80 | 0.657 | 13.15 |
| NCM | temperature=0 | 8 | 7.47 | 135.8 | 0.642 | 12.95 | 0.642 | 12.95 |
| NCM | temperature=0.4 | 8 | 8.02 | 147.8 | 0.669 | 13.69 | 0.639 | 13.03 |
| MaskGIT (72k videos) | steps=8, temperature=1.0 | 8 | 22.65 | 155.7 | 0.649 | 13.62 | 0.612 | 12.99 |
| copy-last-frame | - | - | - | 179.6 | 0.570 | 11.90 | 0.570 | 11.90 |
| NCM (160k videos) | temperature=1.0 | 8 | 8.13 | 194.7 | 0.669 | 14.21 | 0.626 | 13.42 |
| MaskGIT | steps=1, temperature=0, soft=True | 1 | 3.59 | 219.2 | 0.656 | 14.86 | 0.656 | 14.86 |
| NCM | temperature=1.0 | 8 | 8.03 | 303.2 | 0.639 | 13.80 | 0.596 | 13.09 |

## References

| reference | FVD | SSIM | PSNR |
|---|---|---|---|
| copy_last  | 179.6 | 0.570 | 11.90 |
| recon tok_joint | 19.2 | 0.960 | 26.04 |
| recon tok_single | 24.7 | 0.965 | 26.43 |

## Teacher-forced CE per level (nats/code): NCM vs within-level AR (two-stream)

| level | grid | codes | NCM | within-level AR | NCM minus AR, per code | per level (nats) |
|---|---|---|---|---|---|---|
| 0 | (1, 1, 1) | 1 | 2.246 | 2.281 | -0.035 | -0 |
| 1 | (2, 2, 2) | 8 | 4.121 | 4.148 | -0.027 | -0 |
| 2 | (3, 3, 3) | 27 | 4.129 | 4.328 | -0.199 | -5 |
| 3 | (4, 4, 4) | 64 | 4.160 | 4.491 | -0.331 | -21 |
| 4 | (5, 5, 5) | 125 | 5.225 | 5.689 | -0.464 | -58 |
| 5 | (6, 6, 6) | 216 | 5.267 | 5.720 | -0.453 | -98 |
| 6 | (8, 7, 7) | 392 | 5.599 | 5.943 | -0.344 | -135 |
| 7 | (10, 8, 8) | 640 | 4.583 | 4.692 | -0.109 | -70 |

## Oracle coarse levels

| model | GT levels | FVD (N=1024) | SSIM mean | PSNR mean |
|---|---|---|---|---|
| NCM {'temperature': 0} | 0 | 146.3 | - | - |
| NCM {'temperature': 0} | 2 | 125.3 | 0.693 | 14.05 |
| NCM {'temperature': 0} | 4 | 117.4 | 0.772 | 16.33 |
| NCM {'temperature': 0} | 6 | 43.4 | 0.866 | 19.77 |
| NCM {'temperature': 0} | 7 | 26.6 | 0.901 | 21.52 |
| NCM {'temperature': 1.0} | 0 | 308.2 | - | - |
| NCM {'temperature': 1.0} | 1 | 324.0 | 0.611 | 13.25 |
| NCM {'temperature': 1.0} | 2 | 314.4 | 0.660 | 14.08 |
| NCM {'temperature': 1.0} | 3 | 296.3 | 0.701 | 14.99 |
| NCM {'temperature': 1.0} | 4 | 216.2 | 0.757 | 16.45 |
| NCM {'temperature': 1.0} | 5 | 136.8 | 0.810 | 17.96 |
| NCM {'temperature': 1.0} | 6 | 77.2 | 0.856 | 19.61 |
| NCM {'temperature': 1.0} | 7 | 39.2 | 0.892 | 21.19 |
| NCM-AR {'temperature': 0} | 0 | 258.8 | 0.614 | 12.22 |
| NCM-AR {'temperature': 1.0} | 0 | 459.2 | 0.571 | 12.80 |
| NCM-AR {'temperature': 1.0} | 4 | 343.1 | 0.728 | 15.84 |
| NCM-AR {'temperature': 1.0} | 6 | 132.6 | 0.834 | 18.88 |
| recon-trunc  | 4 | 87.4 | 0.798 | 18.59 |
| recon-trunc  | 5 | 51.0 | 0.858 | 20.33 |
| recon-trunc  | 6 | 30.3 | 0.899 | 21.84 |
| recon-trunc  | 7 | 24.4 | 0.920 | 22.91 |

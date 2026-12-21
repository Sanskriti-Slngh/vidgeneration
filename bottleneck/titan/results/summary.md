# Result: NO CONCLUSION: failed: repeats within 5% of the median (7,800 tokens and more)

NVIDIA TITAN RTX, PyTorch 2.9.1+cu126, random weights, 1.9 minutes.

| video | tokens | one block | attention kernel | self-attention, all of it | with text attention | feed-forward | norms etc. | speedup if the kernel were free | peak memory |
|---|---|---|---|---|---|---|---|---|---|
| 480p, 9 frames | 4,680 | 13 ms | 33% | **52%** | 65% | 21% | 14% | 1.5x | 2.9 GiB |
| 480p, 17 frames | 7,800 | 28 ms | 40% | **55%** | 65% | 22% | 12% | 1.7x | 3.1 GiB |
| 480p, 33 frames | 14,040 | 62 ms | 56% | **67%** | 75% | 16% | 10% | 2.3x | 3.4 GiB |
| 448p, 61 frames (VSA) | 23,296 | 149 ms | 66% | **74%** | 80% | 13% | 7% | 3.0x | 3.9 GiB |
| 480p, 81 frames | 32,760 | 260 ms | 75% | **82%** | 86% | 8% | 6% | 4.0x | 4.4 GiB |
| 720p, 49 frames | 46,800 | 506 ms | 81% | **86%** | 89% | 7% | 4% | 5.2x | 5.1 GiB |
| 720p, 81 frames (DSA, Google) | 75,600 | 1292 ms | 88% | **91%** | 93% | 4% | 3% | 8.1x | 6.5 GiB |

Self-attention passes half of the block at below 4,680 tokens; its kernel alone at about 11,300.

At 75,600 tokens: attention with text / feed-forward / other = 93% / 4% / 3%. DSA, same model, H100 and FlashAttention: 79 / 13 / 8. It does not say which parts it counts as attention.

## Published claims

| claim | measured | |
|---|---|---|
| R1. Self-attention is at least 70% of a block at 75,600 tokens (DSA: 79%) | 91% | holds |
| R2. Its share grows with every size, and is over half at 32,760 tokens | 52% 55% 67% 74% 82% 86% 91% | holds |
| R3. Attention kernel grows as tokens^1.8 to 2.1 (from 23,296), feed-forward as tokens^0.9 to 1.1 | 2.09, 0.99 | holds |
| R4. Still at least half at 75,600 tokens if the kernel were 2.19 times faster | 83% | holds |
| R5. Decoder under 10% of a 50-step run at every size, over 20% of a 4-step run at 7,800 tokens | 50 steps: up to 8%; 4 steps: 67% | holds |

## Can the timings be trusted?

| check | measured | |
|---|---|---|
| repeats within 5% of the median (7,800 tokens and more) | largest 6.7% | **fail** |
| time marks change the total by at most 3% | largest -1.1% | pass |
| 30 x one block within 10% of the whole transformer | 7,800: -7.1%, 32,760: -6.6% | pass |
| same size measured again later within 5% | +4.3% | pass |
| FP16 finite and within 2% of 32 bits | 0.06% (random weights) | pass |

## Decoder against transformer (calculated from the measured parts; text encoder left out)

| video | one pass, 30 blocks | decoding | decoder share, 50 steps with guidance | 4 steps without |
|---|---|---|---|---|
| 480p, 9 frames | 0.4 s | 4 s | 8% | 69% |
| 480p, 17 frames | 0.8 s | 7 s | 7% | 67% |
| 480p, 33 frames | 1.9 s | 13 s | 7% | 64% |
| 448p, 61 frames (VSA) | 4.5 s | 22 s | 5% | 56% |
| 480p, 81 frames | 7.8 s | 32 s | 4% | 51% |

Per 4 video frames: 480p FP32 1575 ms, 7.0 GiB; 480p FP16 693 ms, 11.1 GiB.

Rotary positions in 64 bits, as in the official code: 17 ms instead of 11 ms per block at 32,760 tokens.

Skipped: [['decoder 720p torch.float32', 'exceeded available memory and runtime budget: GPU memory saturated (24,068 of 24,576 MiB used, 100% utilization) with no output for ~99 min after the 480p FP16 step at 114 s; Windows driver spilled to system memory instead of raising out-of-memory; process stopped by hand'], ['decoder 720p torch.float16', 'out of memory under a 20 GiB PyTorch cap (5-min wall-clock timeout not reached): tried to allocate 17.80 GiB with 6.36 GiB already allocated'], ['whole transformer 720p, 81 frames (DSA, Google)', 'not run: no additional experiments after the decoder stall']]

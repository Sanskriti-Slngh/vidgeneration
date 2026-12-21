# Experiment: is attention the bottleneck in Wan 2.1 1.3B, and from what video length?

Written 2026-12-20, before any run on the TITAN RTX. It reproduces a published measurement; it proposes no solution.

**Main target:** DSA, Figure 1: for this model at 720p and 5 seconds, attention 79%, feed-forward 13%, other 8%.

## What is measured

One transformer block in single forward passes, one guidance branch, FP16, no video generated.

| video | tokens | why this size | memory, calculated |
|---|---|---|---|
| 480p, 9 frames | 4,680 | short end | 3 GiB |
| 480p, 17 frames | 7,800 | same as the Mac measurements | 3 GiB |
| 480p, 33 frames | 14,040 | near SVG's 17k | 4 GiB |
| 448p, 61 frames | 23,296 | VSA's setting | 4 GiB |
| 480p, 81 frames | 32,760 | the model's normal length | 5 GiB |
| 720p, 49 frames | 46,800 | near SVG's 45k | 5 GiB |
| 720p, 81 frames | 75,600 | DSA and Google | 7 GiB |

- **Parts:** attention kernel; its projections; query/key norm and rotary positions; text attention; feed-forward; norms, modulation and residual adds.
- **How:** time marks inside the GPU's own command queue, so the pass is never interrupted. The same pass is also timed without marks. 3 to 8 repeats of each, alternating, after warm-up.
- **Whole transformer** (30 blocks) at 7,800 and 32,760 tokens, to show that one block represents the model. Once at 75,600 if time allows.
- **Decoder:** 5 latent frames at 480p and 720p, in 32 bits (official) and FP16. Time for a full video is calculated from the steady time per latent frame.
- **Random weights by default.** Speed does not depend on their values (checked on the Mac). Real weights are optional and make the FP16 check meaningful.

## Allowing for the TITAN RTX

| issue | what is done |
|---|---|
| FlashAttention-2 needs Ampere or newer; PyTorch's own version refuses this card | PyTorch's memory-efficient kernel, forced; the program stops if it is unavailable rather than falling back silently |
| That kernel is slower, which makes attention look worse than on an H100 | rule R4 repeats the calculation with a 2.19x faster kernel, the best case reported for a [FlashAttention written for Turing](https://github.com/ssiu/flash-attention-turing) |
| No native BF16 | FP16 for matrix layers and attention. The running state, norms and modulation stay in 32 bits, as in the official code, which avoids overflow |
| 64-bit arithmetic runs at 1/32 speed, and the official code rotates positions in 64 bits | 32 bits by default (same output to 5 parts in a million); the 64-bit version is timed once |

## Hypotheses, fixed now

| | prediction | from |
|---|---|---|
| R1 | self-attention is at least 70% of a block at 75,600 tokens | DSA: 79% |
| R2 | its share grows with every size and is over half at 32,760 tokens | SVG's trend; VSA suggests about 50% at 23,296 |
| R3 | the kernel grows as tokens^1.8 to 2.1, feed-forward as tokens^0.9 to 1.1 | theory |
| R4 | still at least half at 75,600 with a 2.19x faster kernel | separates the bottleneck from this card's slow kernel |
| R5 | decoder under 10% of a 50-step run, over 20% of a 4-step run at 7,800 tokens | Mac: 3% and 29% |

"Self-attention" means the kernel, projections, query/key norm and positions. Shares with text attention are reported too, because DSA does not define its category.

I expect R1 to R4 to hold, with attention above DSA's 79%, because the kernel is slower here. I am least sure of R5: decoding speed on this card is a guess.

## Success and failure

**First, the timings must be trustworthy.** If any of these fails, the result is "no conclusion":
- repeats within 5%; time marks change the total by at most 3%
- 30 x one block within 10% of the whole transformer
- the same size measured again later within 5% (heat, clock changes)
- FP16 output finite and within 2% of 32 bits

**Then:**

| result | when |
|---|---|
| **Reproduced** | R1, R2 and R3 hold. If R4 fails: "reproduced, but only because of this card's slower kernel" |
| **Partly reproduced** | attention is at least half at 75,600 tokens, but R1, R2 or R3 fails |
| **Not reproduced** | self-attention is under half at 75,600 tokens |

R5 is reported separately and does not change the verdict. `analyze.py` applies these rules.

## Time and memory

- **GPU time: about 4 to 10 minutes**, calculated from operation counts and assumed speeds (attention 10 to 40 trillion operations per second). `check_gpu.py` replaces the assumption with measured speed. **Hard stop at 25 minutes.**
- **Memory:** about 7 GiB for the transformer, 9 for the FP16 check. The decoder at 720p needs about 16 GiB in 32 bits plus working space, so it should fit in 24 but is the only step at risk. Running out of memory is recorded and the run goes on.

## Limits

One model, one GPU, one kernel. PyTorch without `torch.compile`, as in the official code; VSA's baseline was compiled. No text encoder, no multi-GPU communication, no video quality. A share is a property of model, kernel and hardware together, so agreement with DSA means the pattern holds here, not that the numbers must match.

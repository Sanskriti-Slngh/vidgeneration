# Experiment 1: where does the time go on this Mac?

Written 2026-12-19 before any timing. MacBook Pro, M5 (10 GPU cores), 16 GB, mains power, MLX 0.33. Real Wan 2.1 1.3B code (mlx-video, mac16-video) with **random weights**; nothing from Wan is downloaded.
Timings start only after the other project's CPU jobs have ended by themselves.

**Analytical** = operation counts (`analytic.py`, `predictions.json`), assuming every multiply-add costs the same. **Measured** = wall-clock medians of at least 5 repeats after 2 warm-ups, conditions in random order.

## Predictions

| | prediction |
|---|---|
| P1 | self-attention proper is under half of a forward pass at 7,800 tokens (analytical: 36%) |
| P2 | it reaches half between 10,000 and 20,000 tokens (analytical: about 14,000) |
| P3 | steps with almost no arithmetic (position rotation, norms, scaling, adds) take more than 5% of the time at 7,800 tokens |
| P4 | computing 20% of attention blocks runs less than 3x faster than full attention at 7,800 tokens (ideal: 5x), gathering included |
| P5 | so sparse attention gives under 1.3x on the whole pipeline at 7,800 tokens |
| P6 | the full video decoder is over 25% of a 4-step run and under 10% of a 50-step run |
| P7 | adding up separately timed parts predicts a full run within 10% |

**Decision fixed earlier:** if the best realistic gain from sparse attention at 7,800 tokens is under 1.3x, it is dropped from the local work.

## Checks that can invalidate a timing

Parameter count must match the published weight file; parts timed one by one must add up to the uninstrumented block within 10%; timing must not depend on the weight values (two scales compared); each faster variant must give the same output as the original within rounding, or be labelled as changing the result;
sparse attention at 100% must equal full attention, and at lower density must equal full attention with a mask; a 12-step run shows whether heat slows it down; the machine's other load is recorded.

## Deviations


# Branching-intent environment: design, evaluator and validation (CPU-only development)

**Status:** development, approved 2026-12-29 ("You may develop and validate the branching-intent dataset on CPU.
Ensure its evaluation does not automatically favour explicit planning architectures"). No GPU was used, nothing was
downloaded, and no model was trained on it.

**Files:**

| File | Contents |
|---|---|
| `bi_sim.py` | simulator and renderer |
| `bi_metrics.py` | evaluator |
| `bi_validate.py` | validation |
| `results/branchintent/validation.json`, `validation_log.txt` | validation results |

## 1. Why this environment

SM-MNIST futures branch only at wall bounces, and its "concepts" (velocity redraws) are low-level. The CGC question
needs futures with these three properties:
- they branch on a **discrete, hidden intent**;
- each intent has **many pixel-different but equivalent realizations**;
- the conditional distribution p(future | context) is **known exactly**, so precision, coverage and calibration can be
  measured against it.

## 2. The environment (`bi_sim.py`)

**Layout:**
- 64 × 64 grayscale frames on an 8 × 8 grid of 8-px cells.
- 3 to 5 random wall segments (intensity 0.3), with connected free space.
- 3 distinguishable static landmarks (filled square, plus sign, ring; intensity 0.6), pairwise geodesic distance ≥ 3.
- 1 agent: an anti-aliased disk of radius 2.5, intensity 1.0.
- Frames 0–4 are context and frames 5–14 the future. This is the SM-MNIST layout, so the existing tokenizer and
  generator code applies once retrained.

**Dynamics:**
1. **Context.** The agent walks toward a random non-landmark waypoint at a per-episode speed s ~ U(2.5, 4.0) px/frame.
   The context therefore carries no information about the coming intent beyond position, speed and layout.
2. **Branch (frame 4).** The agent draws a landmark goal with P(g) ∝ exp(−d_geo(cell, g) / τ), τ = 3. This uses visible
   quantities only.
3. **Future:**
   - shortest-path walking; at each cell centre the next cell is drawn uniformly among the neighbours that reduce
     the geodesic distance, so there are many equivalent paths;
   - per-frame speed noise of 10%;
   - a non-accumulating rendering jitter of ≤ 0.6 px;
   - a switch hazard of 0.06 per future frame, which redraws the goal and excludes the current one;
   - the agent stays put once it reaches its goal.

**Exact references.** Reference futures are drawn from the true frame-4 physical state (position, segment target,
speed) with fresh intent, path and noise randomness. This is the same convention as SM-MNIST, whose references are drawn
from the true frame-4 state.

**Data generation:**
- Training data are generated on the fly from a seed: no storage is needed, and the throughput is in §5.
- Stored as uint8, 100k episodes would take 6.1 GB. Storing positions and layouts and rendering on the fly takes
  < 50 MB.

## 3. The evaluator (`bi_metrics.py`): what it sees, and why it does not favour planning architectures

**Inputs** are generated frames, the context index and the environment's true layout. That is the same access the
SM-MNIST evaluator has to its laws. The evaluator never receives:
- a model's plan, latent or slot;
- any "intent" variable.

**Detection:**
- the agent is the only content above intensity 0.75;
- the centroid is taken over a 4-px neighbourhood of the 5 × 5 box-filter peak;
- a second-blob score is computed outside a 6-px radius.

**Laws** (per video; any violation makes the video illegal):

| Law | Rule |
|---|---|
| exists-once | in every frame, the agent's mass is ≥ 4 and the second-blob score is ≤ 8 |
| wall clearance | the agent centre is ≥ 2 px from every obstacle and from the border |
| no tunnelling | the same clearance at 9 points along every step from frame 4 to frame 14 |
| speed | every step is ≤ 8 px. From the dynamics, at most 4.0 × 1.3 + 2 × 0.6√2 = 6.9 px; the rest is detection margin. |
| static scene | in every 8 × 8 cell, the mean deviation from the true background is ≤ 0.10, over pixels > 6 px from the agent |

**Distributional metrics:**
- Precision: a sample is precise if its trajectory RMSE to some reference is ≤ EPS. EPS is calibrated on a separate
  calibration set as the 95th percentile of held-out simulator samples' nearest-reference RMSE, after rendering and
  detection.
- Coverage: the fraction of the 100 references that some sample covers within EPS.

**Intent calibration:**
- Goal readout: the landmark with the largest geodesic progress from frame 4 to frame 14, with ties broken by distance
  at the end.
- The same readout is applied to references and to samples, so readout errors affect both alike.
- Per context, the score is the total-variation distance between the sample histogram and the reference histogram. The
  simulator's own value at K = 16 is the sampling-noise floor.

**Why this does not favour explicit planning:**
- The intent variable exists only inside the simulator.
- Every metric is a function of decoded frames.
- A flat generator whose frames match the true conditional distribution scores exactly like the simulator.
- A planning architecture gains only if its frames are better.
- Calibration rewards matching the **frequency** of intents, not representing them.
- Mode-seeking is penalized through coverage and calibration; precision alone would favour it (§5, MODE_GOAL).

## 4. Development changes (recorded honestly)

The first full validation run showed two weaknesses. Both were fixed before the second run, and the expectations in
`bi_validate.py` were not loosened.

1. **The static-scene law used a global mean deviation.** It caught a fully erased wall layout only 33% of the time,
   because walls cover ~15% of the frame. It now checks each 8 × 8 cell. The test was also made harder: one erased
   wall cell per video.
2. **Goal readout agreed with the true final intent in 73% of samples** (development target 80%). Paths to different
   landmarks often share their first cells. Agent speed was raised from U(2, 3.5) to U(2.5, 4.0) px/frame so that 10
   frames separate the branches more. VMAX followed from the dynamics (7 → 8). Agreement rose to 75.6%.
3. **The per-cell static law then flagged blurred simulator frames** (SIM_BLUR 100% illegal): blur spreads wall edges
   across cell borders. A learned tokenizer blurs too, so the law now compares each cell's **mean** intensity with the
   true background, which blur preserves and erasure or a spurious blob does not.
4. **The readout agreement check still fails, and is left failing.**
   - Two alternative readouts were tried on 3,200 simulator samples:
     - net geodesic progress (the current readout): 0.753;
     - transition consistency: 0.753;
     - the last descending run: 0.797.
   - All of them sit at the same ceiling, so the limit is the environment, not the readout. When landmarks lie in
     similar directions, 10 frames do not reveal which one is the goal, and a switch late in the window is invisible.
   - The 0.8 target was not lowered.
   - Consequence: intent calibration (goal-TV) is a coarser instrument than it would be with a perfect readout.
   - Because the readout is applied identically to references and samples, it neither favours nor penalizes any
     architecture, and it still separates a 1/3-uniform intent distribution from the true one (below).
   - If a sharper instrument is needed: a longer future window, or landmarks placed in well-separated directions.

## 5. Validation results

Dev set:
- 256 contexts, 100 exact references each, K = 16 samples per generator.
- EPS = 4.07 px, calibrated on a separate 256-context set.
- Detection error on rendered frames: clean 0.13 px mean (0.32 max); blurred 0.07 (0.33); noisy 0.13 (0.35).

| generator | illegal | precision | coverage | goal-TV | caught by |
|---|---|---|---|---|---|
| SIM (the environment itself) | 0.000 | 0.960 | 0.822 (ceiling) | 0.127 (noise floor) | n/a |
| STATIC (agent frozen) | 0.000 | 0.148 | 0.035 | 0.438 | precision, coverage |
| LINEAR (constant velocity, ignores walls) | 0.637 | 0.289 | 0.038 | 0.678 | wall / tunnel laws |
| MODE_GOAL (always the most likely intent, no switches) | 0.000 | **1.000** | 0.550 | 0.428 | coverage, calibration (precision rewards it) |
| UNIFORM_GOAL (wrong intent frequencies) | 0.000 | 0.926 | 0.821 | 0.199 | calibration only |
| STRAIGHT_LINE (to the right goal, through walls) | 0.347 | 0.437 | 0.312 | 0.227 | wall / tunnel laws |
| TELEPORT (one jump) | 0.974 | 0.127 | 0.323 | 0.127 | speed law |
| DOUBLE_AGENT | 1.000 | 0.004 | 0.000 | 0.682 | exists-once law |
| ERASED_ONE_WALL | 1.000 | 0.960 | 0.822 | 0.127 | static-scene law |
| SIM_BLUR (σ = 0.8 px) | 0.000 | 0.960 | 0.822 | 0.128 | robust, as required |
| SIM_NOISE (σ = 0.03) | 0.000 | 0.960 | 0.822 | 0.127 | robust, as required |

**Result:** 13 of 14 checks pass. The failing one is readout agreement (0.756 against 0.80); see §4.4.

Reading of the table:
- Every broken generator is caught by the metric meant for it.
- No single metric suffices:
  - MODE_GOAL has perfect precision;
  - UNIFORM_GOAL is visible only in calibration;
  - ERASED_ONE_WALL is visible only in the static law.
- This is why the evaluation reports all three families together.

**Throughput:** about 280 training episodes per second on one CPU core, rendering included. A 4-worker on-the-fly loader
gives about 1,000 per second, more than a TITAN RTX generator step needs.

**Before any model is trained on this environment (not approved yet):**
- recalibrate the static-scene and detection tolerances against the tokenizer's reconstructions of true futures, as
  Study 1 did for SM-MNIST (`metric_validation.json`);
- preregister the dev / confirm split seeds.

## 6. External real-video check: BAIR robot pushing (assessment only; not downloaded)

| item | estimate | basis |
|---|---|---|
| data | 43,264 training clips + 256 test clips; 30 frames, 64 × 64 RGB, 10 Hz | TFDS `bair_robot_pushing_small` |
| download | ≈ 30 GiB (TFDS download size); ≈ 21 GiB prepared | TFDS catalogue; RAIL dataset index lists ≈ 30 G |
| local storage after conversion | ≈ 16 GB as uint8 arrays (43k × 30 × 64 × 64 × 3) | arithmetic; disk I: has ≈ 160 GB free |
| tokenizer | must be retrained (RGB textures; ours is a grayscale digit tokenizer): ≈ 5–10 GPU-h on the TITAN RTX | our tokenizer runs, scaled by 3 channels and harder texture |
| generator | with 8 × 8 tokens/frame and the standard 1 → 15 (or 2 → 14) protocol, ≈ 1,000 tokens per future, about 3× our sequence length and roughly 5–10× our per-step cost: ≈ 10–20 GPU-h per arm to reach a usable FVD | our PPL-4 arms took ≈ 1–2 GPU-h each |
| evaluation | no law readout. FVD needs an I3D network, which is a second download needing approval. Published 64 × 64 FVDs: DVD-GAN 109.8, Video Diffusion ≈ 67, using 100 × 256 samples | Rolling Diffusion and Video Diffusion Models papers |
| compute reference | RaMViD trained its BAIR model on 8 A100s for ≈ 3 days | RaMViD paper |

**Assessment:**
- A minimal BAIR comparison (one tokenizer plus 3 arms × 1 seed) would need about 40–70 GPU-h. That is several times
  the whole CGC study budget.
- Its evaluation can show only distribution-level quality (FVD), not law-level precision or intent calibration.
- It is feasible on this machine, but only as a final external check after the architecture is settled.
- It requires approval for two downloads: about 30 GiB of data and the I3D weights.

Sources: [TFDS bair_robot_pushing_small](https://www.tensorflow.org/datasets/catalog/bair_robot_pushing_small),
[RAIL datasets](https://rail.eecs.berkeley.edu/datasets), [Rolling Diffusion](https://arxiv.org/pdf/2402.09470),
[Video Diffusion Models](https://arxiv.org/pdf/2204.03458), [RaMViD](https://arxiv.org/pdf/2206.07696).

# Next-Concept Modeling for video: does it work?

Question: does Stanford/Hazy Research's **Next-Concept Modeling** (NCM, arXiv 2610.14162: a multiscale
residual VQ-VAE + a transformer that generates one *level* of codes per forward pass, all codes of a
level in parallel) carry over from text to **video generation**? If not, why?

NCM has only been tested on text (LM1B, OWT, TinyStories, XSum, WMT14, Sudoku). Its tokenizer and
level-wise prediction come from VAR (images), so video is the natural next step.

> **This version (2026-12-19) replaces an earlier conclusion that NCM does not work for video.** That came from a model
> trained on 72k videos, compared with a MaskGIT trained on 160k, and from random sampling or greedy decoding at every level. A better way to
> decode (follow-up 8) and equal training data (follow-up 7) change the result.
>
> **Bug in the MaskGIT baseline, found and fixed 2026-12-19.** The noise that ranks codes by confidence was NaN, so
> every multi-step decode accepted its first guess for all codes: MaskGIT scores reported before that date for 2 or
> more steps were really one-pass scores. All of them have been redone and the numbers below are the corrected ones.
> NCM's scores, the training runs, the reconstruction scores and the timings were not affected. The fix is
> `gumbel_like` in `src/generators.py`, with a regression test; the old rows are in `results/metrics_void_one_pass.jsonl`.

> **Direction since 2026-12-19:** the project now asks whether predicting concepts first makes continuous generation easier. Plan, prior work and results are in `concept_study/`
> (start with `concept_study/RESULTS.md`). Two more seeds confirm the tie below: NCM 66, 60, 62 and MaskGIT (32 steps) 69, 57, 73.

## Short answer

**Yes, at this small scale, if only the coarse levels are sampled at random. NCM then matches MaskGIT's quality and variety when both
see the same training videos, in less generation time. It does not clearly beat MaskGIT's quality, and neither model solves the benchmark.** (5-7M-parameter generators, at most about two hours of training each on an Apple M5, one training run
per model for the numbers below.)

Stochastic Moving MNIST, both models trained on 160k videos. Test FVD on 2,048 videos: lower is better, differences under
about 10 are noise. Spread is how far apart the samples for one context are; true futures spread by 4.1 pixels.

| | test FVD | ms per video | spread, pixels |
|---|---|---|---|
| **NCM, first 3 levels random, soft decisions for the rest** | **66** | **8** | 5.1 |
| NCM, every level random (T = 1) | 195 | 8 | 5.4 |
| MaskGIT, 8 steps, T = 0.7 | 74 | 23 | 5.0 |
| MaskGIT, 32 steps, T = 1 | 69 | 86 | 6.6 |

- **Same quality, less generation time.** MaskGIT's cheapest setting within noise of NCM takes 2.7x as long per video (22.5 vs 8.2 ms). Below
  that it does not come close: with 1 to 4 steps (3 to 12 ms) its best validation score is 110, against 68 for NCM.
- **Decoding was the biggest fix.** "Soft decisions" pass on the average code vector, weighted by the model's
  probabilities, instead of one drawn code. Using them at every level scores 69 but always gives the same video. Drawing the
  first 2-3 levels at random and using soft decisions after that keeps the quality and brings the variety back. On the 72k
  model it takes FVD from 303 to 93 with no retraining (follow-up 8).
- **More training was the second.** With the same decoding, going from 72k to 160k videos takes NCM from 93 to 66.
- **The tie holds at both data sizes:** 93 vs 104 (MaskGIT's best) with 72k videos, 66 vs 69 with 160k.
- **NCM costs more to train.** It has 1,473 codes per video instead of 640, so 160k videos took 130 minutes against 79. At
  roughly equal training time (67 vs 79 minutes) MaskGIT is ahead, 69 vs 93.
- **Neither model solves the benchmark.** The tokenizers reach 19 and 25 and the floor is 10. In the samples, both models
  lose or merge the digits in the later frames. Their variety is only partly in the right places: the correlation between a model's spread and the true spread per
  video is 0.43 for NCM and 0.19-0.34 for MaskGIT, where a perfect model would get 0.94.

Why it failed at first, and what fixed it:
1. **Random noise in the fine levels was the main reason.** All codes of a level are drawn at once, and errors build up from level to
   level. With 160k videos, test FVD goes from 66 with 3 random levels to 71 with 4 and 195 with all 8. The coarse levels carry the
   plan, so that is where randomness is useful.
2. **Undertraining was the second.** From 72k to 160k videos, NCM's held-out loss falls at every level, most at the fine ones (level 6:
   5.60 to 4.66 nats per code).
3. **The fine levels are the hard part.** With 72k videos, NCM's fine levels made the video worse than leaving them out (117 vs 87,
   greedy, on true coarse levels). With 160k they no longer do (80 vs 87), but they do not clearly help yet.
4. **Extra steps do not help NCM the way they help MaskGIT.** Once the coarser levels are known, the codes of a level carry almost no
   usable information about each other (follow-up 4), so mistakes within a level cannot be repaired. Most of MaskGIT's gain from extra
   steps comes from seeing its earlier codes (201 to 91).
5. **Soft decisions are specific to NCM here.** The same option makes MaskGIT worse (81 to 97 with 8 steps, 219 with one). A likely
   reason, not tested: each NCM level can still correct the averaged sketch left by the one before, while MaskGIT's averages go straight to
   the decoder.
6. **The coarse-to-fine representation itself transfers well.** The multiscale tokenizer reconstructs video with FVD 19, and
   its levels form a clean ladder: positions and motion first, digit shapes by level 3, stroke detail last.

## Benchmark

**Stochastic Moving MNIST (SM-MNIST)**, the protocol of SVG (Denton & Fergus 2018), also used by SRVP and MCVD:
64x64 frames, two 32x32 MNIST digits, integer velocities in [-4, 4]; when a digit hits a wall it gets a
**random** new velocity. Condition on **5 frames, predict 10**.

Why this benchmark:
- It is a standard stochastic video-prediction benchmark with FVD and best-of-k SSIM/PSNR.
- It is genuinely multimodal (bounces are random), which is exactly what stresses NCM's key
  assumption: codes inside a level are sampled **independently** given the coarser levels.
- It trains on a 16 GB Apple M5 in about an hour per model, so several controlled comparisons are possible.

Metrics (`src/evaluate.py`):
- **FVD**: I3D Kinetics-400 logits (piergiaj PyTorch port), frames resized to 224, [5 GT context + 10 predicted]
  vs [15 GT] frames, **2048 test videos**. With 256 videos even real-vs-real gives FVD ~79, so small N is not usable.
- **SSIM / PSNR** on the 10 predicted frames, 256 test videos, 10 samples each: *best* (sample with the
  highest frame-averaged score, SVG/SRVP protocol) and *mean* over samples.
- **NFE** (sequential network evaluations) and **ms per video** (`src/speed.py`: batch 32, M5 GPU,
  generation only, nothing else on the GPU).

## What was built

All code is in `src/`, tests in `tests/`.

### Stage 1: video tokenizer (`tokenizer.py`)
Per-frame conv encoder/decoder (64x64 -> 8x8, d=64) with a temporal residual conv in latent space, and
the NCM quantizer ported from 1D to 3D. Faithful to the released `models/quant.py`:
- one EMA codebook per level (1024 codes), level k quantizes the **area-downsampled residual** on a
  (t_k, h_k, w_k) grid, codes are **linearly upsampled**, passed through a per-level **Phi** conv blend
  (ratio 0.5), and added to the running reconstruction;
- loss per level beta * MSE(sg[zhat], z) + MSE(zhat, sg[z]), straight-through estimator, pre-quant GroupNorm;
- **nested ("fine") dropout**: with p = 0.5 the decoder sees the reconstruction truncated at a random level.

Changes for video: Down/Up are separable 3D area/linear resizes; Phi is a 3x3x3 Conv3d.
Level schedules over the (10, 8, 8) latent of the 10 predicted frames:

| schedule | levels (t, h, w) | codes |
|---|---|---|
| `joint` (main) | 1^3, 2^3, 3^3, 4^3, 5^3, 6^3, (8,7,7), (10,8,8) | 1473 |
| `space` (follow-up 5) | (10,1,1), (10,2,2), ... (10,8,8): time never coarsened | 2040 |
| `single` (baselines) | (10,8,8) | 640 |

### Stage 2: generators (`generators.py`)
All share the same 6-layer, 256-wide transformer (qk-norm, about 5-7M params) and the same conditioning:
the frozen encoder's continuous latents of the 5 context frames as a prefix (NCM's prefix-LM pattern).

- **NCM** (port of `models/next_concept.py`): level k's input is the coarser reconstruction area-resized
  to level k's grid, plus level and 3D Fourier position embeddings; **block-diagonal attention** (each level
  sees the prefix and itself); level 0 from learned queries; all levels trained in one pass with weights
  l_k^(1-alpha), alpha = 0.5; **conditioning corruption** (per-sample rate ~ U(0,1), uniform random codes,
  level 0 skipped). Generation: **8 forward passes**, every code of a level sampled in parallel.
  The training code is not in the public release, so the corruption and loss weighting follow the paper's
  Eq. 10 and the released configs (`code_corruption: uniform, random_rate, skip_level0`).
- **MaskGIT** on the single-scale tokenizer: the vision counterpart of the masked-diffusion LMs (MDLM, DUO)
  that NCM is compared against in the paper. Cosine mask schedule, confidence-based decoding with
  annealed Gumbel noise (choice temperature 4.5).
- **NCM, within-level AR** (diagnostic): the same tokenizer, hierarchy, inputs and corruption as NCM, but
  the codes *inside* each level are generated one at a time, at the cost of 1473 sequential steps.
  - *v1* simply made each level causal. That also hid the coarse sketch of later positions, so it is confounded.
  - *v2* ("two-stream") gives each level a bidirectional context stream (the coarse sketch, exactly as NCM
    sees it) plus a causal code stream that attends to all of it. It differs from NCM only by seeing the
    earlier codes of its own level, which is the assumption NCM drops.

Training budget: each model was trained separately on 72k videos (4,500 steps x 16) and on 160k videos (10,000 steps x 16),
with the learning-rate schedule stretched to the run length. NCM took 67 and 130 minutes, MaskGIT 26 and 79; NCM's sequences are longer.
The AR diagnostics: 4,500 steps x 16 (v2 as 2 x 8 with gradient accumulation, for memory).

### Engineering notes
- Segmented attention: MPS has no flash attention, so a packed masked attention over ~1800 tokens
  materialises an N x N map per head and layer (it filled 28 GB of swap at batch 32). `common.Attention`
  computes only the allowed blocks; tests check it equals the packed mask exactly.
- The quantizer runs in fp32 even under bf16 autocast (nearest-code distances and EMA sums).
- The I3D weights ship as a legacy pickle; they were converted once with an unpickler that only allows
  `OrderedDict` and tensor-rebuild functions, then re-saved and loaded with `weights_only=True`.

## Reproduce
```
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python torch torchvision numpy scipy imageio matplotlib scikit-image pytest
.venv/bin/python -m pytest -q tests
.venv/bin/python src/train_tok.py --schedule joint --steps 8000 --out runs/tok_joint
zsh runs/queue_core.sh        # NCM, single-scale tokenizer, MaskGIT, within-level AR v1
.venv/bin/python src/train_gen.py --model ncm_ar2 --tok runs/tok_joint --steps 4500 --accum 2 --out runs/gen_ncm_ar2
zsh runs/eval_commands.sh     # every evaluation and timing behind the tables
# follow-ups: queue_followup_a.sh, queue_followup_fix.sh (runs queue_followup_b.sh), queue_final.sh, queue_soft.sh,
# queue_speed.sh, queue_fewstep.sh, queue_hybrid.sh, queue_diversity.sh, all in runs/
.venv/bin/python src/analyze.py   # tables -> results/summary.md, figures -> results/fig_*.png
.venv/bin/python src/followup.py  # follow-up tables -> results/followup.md
```
The first study took about 9 hours of M5 GPU time; the follow-ups added roughly another day. Run one GPU job at a time: two at once on a 16 GB machine swaps.

## Results

All numbers come from `results/metrics.jsonl` and `results/speed.jsonl`. `src/analyze.py` rebuilds the tables
(`results/summary.md`) and figures. Timings taken while another job shared the GPU are set aside in
`results/speed_discarded.jsonl`.

### Test set (2048 videos; real-vs-real FVD floor = 10.2)

| method | decoding | sequential passes | ms / video | FVD | SSIM best@10 | PSNR best@10 |
|---|---|---|---|---|---|---|
| tokenizer reconstruction, multiscale | - | - | - | 19.2 | 0.960 | 26.0 |
| tokenizer reconstruction, single-scale | - | - | - | 24.7 | 0.965 | 26.4 |
| repeat last context frame | - | - | - | 179.6 | 0.570 | 11.9 |
| **NCM, 160k videos** | T = 1.0 | 8 | 8.1 | 194.7 | 0.669 | 14.2 |
| **NCM, 160k videos** | T = 0.4 | 8 | 8.1 | 132.8 | 0.687 | 14.2 |
| **NCM, 160k videos** | greedy | 8 | 7.6 | 126.2 | 0.664 | 13.6 |
| **NCM, 160k videos** | greedy, stop after 6 levels | 6 | 3.5 | 96.9 | 0.662 | 13.8 |
| **NCM, 160k videos** | soft decisions | 8 | 8.4 | 69.4 | 0.666 | 14.0 |
| **NCM, 160k videos** | first 2 levels random, rest soft | 8 | 8.3 | 64.0 | 0.689 | 14.5 |
| **NCM, 160k videos** | **first 3 levels random, rest soft** | 8 | 8.2 | **65.8** | 0.683 | 14.4 |
| MaskGIT, 160k videos | T = 1.0, 8 steps | 8 | 22.3 | 80.8 | 0.663 | 13.8 |
| MaskGIT, 160k videos | T = 1.0, 16 steps | 16 | 43.7 | 70.5 | 0.667 | 13.8 |
| MaskGIT, 160k videos | **T = 1.0, 32 steps** | 32 | 86.3 | **68.5** | 0.668 | 13.8 |
| MaskGIT, 160k videos | T = 0.7, 8 steps | 8 | 22.5 | 74.3 | 0.677 | 13.9 |
| MaskGIT, 160k videos | T = 0.4, 8 steps | 8 | 22.3 | 84.8 | 0.689 | 14.0 |
| MaskGIT, 160k videos | greedy, 8 steps | 8 | 20.5 | 107.8 | 0.695 | 14.1 |
| MaskGIT, 160k videos | greedy, 1 step | 1 | 3.4 | 102.5 | 0.670 | 14.2 |
| MaskGIT, 160k videos | T = 1.0, 8 steps, soft | 8 | 23.2 | 97.0 | 0.668 | 14.2 |
| MaskGIT, 160k videos | 1 step, soft | 1 | 3.6 | 219.2 | 0.656 | 14.9 |
| NCM, 72k videos | T = 1.0 | 8 | 8.0 | 303.2 | 0.639 | 13.8 |
| NCM, 72k videos | T = 0.4 | 8 | 8.0 | 147.8 | 0.669 | 13.7 |
| NCM, 72k videos | greedy | 8 | 7.5 | 135.8 | 0.643 | 12.9 |
| NCM, 72k videos | soft decisions | 8 | 8.3 | 130.4 | 0.645 | 13.8 |
| NCM, 72k videos | greedy, stop after 6 levels | 6 | 3.4 | 105.7 | 0.643 | 13.3 |
| NCM, 72k videos | first 3 levels random, rest soft | 8 | 8.3 | 93.4 | 0.659 | 14.2 |
| MaskGIT, 72k videos | T = 1.0, 8 steps | 8 | 22.7 | 155.7 | 0.649 | 13.6 |
| MaskGIT, 72k videos | T = 0.4, 8 steps | 8 | 22.7 | 104.1 | 0.678 | 13.7 |
| MaskGIT, 72k videos | greedy, 8 steps | 8 | 20.9 | 135.4 | 0.683 | 13.8 |

Speed: generation only, batch 32, M5 GPU, median of 5 batches; tokenizer decode adds 2.6 ms / video.
The within-level AR diagnostic (v2) takes 303 ms / video (1481 passes), about 38x slower than NCM.
With 8 steps, "greedy" MaskGIT picks the top code at each position but still reveals positions in a partly random order.
Deterministic decoders (NCM greedy and soft, MaskGIT with one greedy step) give the same output every time, so their best@10 equals their
mean, while random decoders get ten tries.

Best settings were chosen on validation (1,024 videos, floor 19.4), where they score 68 for NCM (first 3 levels random, rest soft; fully soft 72) and 76 for MaskGIT (32 steps).
Validation sweeps: NCM 72k at T = 1.0 / 0.8 / 0.6 / 0.4 / greedy: 308 / 256 / 198 / 155 / 146, top-p 0.9: 300, first 2 / 3 levels random and
the rest soft: 107 / 96; NCM 160k at
T = 1.0 / 0.6 / 0.4 / greedy: 196 / 156 / 145 / 131, soft and stopped after 6 levels: 87, first 1 / 2 / 3 / 4 / 6 levels random and the
rest soft: 71 / 69 / 68 / 78 / 106. MaskGIT 160k at T = 1.0 with
1 / 4 / 8 / 16 / 32 steps: 230 / 130 / 91 / 78 / 76; 8 steps at T = 0.7: 83; T = 0.4: 93; greedy: 112; 4 steps at T = 0.7 / 0.4 / greedy: 115 / 114 / 130; 2 steps at
T = 0.4 / greedy: 146 / 127; 1 greedy step: 110.

![quality vs speed](results/fig_quality_speed.png)

Left out of the figure: MaskGIT with soft decisions (worse at the same cost) and, for NCM at 160k, the other soft settings (64-71, same time).

### Samples

Blue-tinted frames are the 5 context frames.

`results/samples_hybrid.png`, three samples each from NCM (first 3 levels random, rest soft) and MaskGIT (32 steps), 160k videos:
- NCM's digits are blurrier but often stay recognisable; its samples take visibly different paths.
- MaskGIT's strokes are crisper, but the shapes turn into other shapes.

`results/samples_160k.png`, both models trained on 160k videos (three test clips):
- NCM with soft decisions keeps clean, smooth strokes, but the two digits merge into one later in the clip.
- NCM at T = 1.0 still breaks digits into fragments, less than before.
- MaskGIT (8 steps, T = 1.0) keeps two objects for longer, and their shapes drift.
- MaskGIT with soft decisions in one step fades into a grey smudge within a few frames.

`results/samples_ncm_vs_maskgit.png`, NCM trained on 72k videos:
- NCM at T = 1.0 breaks the digits into fragments from the first predicted frame.
- Greedy NCM merges the two digits into one smooth blob.
- MaskGIT (8 steps) continues the motion with clean strokes for the first few frames. Later the digits merge or lose their
  identity at T = 1.0, and often shrink to a small blob at T = 0.4.

`results/samples_ncm_temps.png` shows NCM at T = 1.0 / 0.4 / greedy. `results/tokenizer_levels.png` shows what each
tokenizer level contributes.

### Where NCM's errors come from (validation, 1024 videos; model trained on 72k videos)

![levels](results/fig_levels.png)

**Oracle coarse levels.** Take the first k levels from the ground-truth tokens and let NCM generate the
rest. Compare with simply decoding those k true levels and stopping (no fine detail at all):

| true levels given | 0 | 2 | 4 | 5 | 6 | 7 | 8 (= reconstruction) |
|---|---|---|---|---|---|---|---|
| NCM generates the rest, T = 1.0 | 308 | 314 | 216 | 137 | 77 | 39 | 23 |
| NCM generates the rest, greedy | 146 | 125 | 117 | - | 43 | 27 | 23 |
| decode the true levels only | - | - | 87 | 51 | 30 | 24 | 23 |

The bottom row is lower than both NCM rows in every column. NCM's generated fine levels make the video
*worse than leaving them out*. Under greedy decoding the damage concentrates in levels 4-5 (the 5³ and 6³
grids where digit shape and identity are settled); under sampling every level adds noise.

**Teacher-forced loss per level** (nats per code, true coarser levels given; uniform = 6.93):

| level | L0 1³ | L1 2³ | L2 3³ | L3 4³ | L4 5³ | L5 6³ | L6 8x7x7 | L7 10x8x8 |
|---|---|---|---|---|---|---|---|---|
| NCM (parallel within level) | 2.25 | 4.12 | 4.13 | 4.16 | 5.23 | 5.27 | 5.60 | 4.58 |
| within-level AR v1 (confounded, see below) | 2.35 | 4.16 | 4.38 | 4.54 | 5.70 | 5.73 | 5.94 | 4.68 |
| within-level AR v2 (two-stream) | 2.28 | 4.15 | 4.33 | 4.49 | 5.69 | 5.72 | 5.94 | 4.69 |

AR v1 made each level causal, so code i also lost sight of the coarse sketch at positions after i. It
mixes two effects and cannot answer the question. AR v2 keeps NCM's full bidirectional view of the
coarse sketch and only adds the earlier codes of the same level.

**Generation with the v2 diagnostic** (validation, 1024 videos, same oracle protocol as above):

| true levels given | 0 | 4 | 6 |
|---|---|---|---|
| NCM, all codes of a level in parallel, T = 1.0 | 308 | 216 | 77 |
| within-level AR v2, one code at a time, T = 1.0 | 459 | 343 | 133 |
| NCM, greedy | 146 | 117 | 43 |
| within-level AR v2, greedy | 259 | - | - |

This sequential model is worse in every setting. That does not clear NCM's independence assumption: the
model's loss is no lower even though it sees strictly more, so it failed to learn to use the earlier codes,
and feeding back its own samples over up to 640 steps per level then accumulates mistakes. Follow-up 4
below tests the assumption more directly and finds almost no dependence within a level.

## Follow-up experiments

Run after the outside review. All tables: `results/followup.md`, rebuilt by `src/followup.py`.
Scripts: `runs/queue_followup_a.sh` and `runs/queue_followup_b.sh`.

**1. Is there a bug? No sign of one.** NCM was trained on 128 fixed videos for 2,000 steps
(`src/overfit_check.py`). Given only the 5 context frames, greedy NCM then generates all 1,473 codes of every
video exactly, and its PSNR equals the tokenizer's reconstruction (25.8). Sampling at T = 1 gets 94-100% of
codes right per level. Training, level-by-level generation and decoding are consistent with each other. The
poor results come from generalising to new videos.

**2. How bad are NCM's fine levels?** The coarse levels are the true ones; only what fills the fine levels
changes (validation, FVD on 1,024 videos):

| fine levels | levels 4-7 filled (4 true levels) | levels 6-7 filled (6 true levels) |
|---|---|---|
| near-miss codes (every code wrong, replaced by one of its 10 nearest codebook entries) | 44 | 25 |
| left out | 87 | 30 |
| NCM, greedy | 117 | 43 |
| NCM, T = 1 | 216 | 77 |
| uniformly random codes | 379 | 160 |

NCM's fine codes are far better than random ones, so it has learned something about them, but they are still
worse than adding nothing. Fine codes do not have to be exact to help: near-miss codes, all of them wrong,
beat leaving the levels out. NCM's errors are larger than that.

**3. Same number of training videos.** MaskGIT retrained on 72k videos, as many as NCM saw
(validation, FVD on 1,024 videos; differences under about 20 are within noise):

| model | training time | T = 1 | T = 0.4 | greedy |
|---|---|---|---|---|
| NCM, 72k videos | 67 min | 308 | 155 | 146 |
| MaskGIT, 72k videos, 8 steps | 26 min | 166 | 109 | 143 |
| MaskGIT, 160k videos, 8 steps | 79 min | 91 | 93 | 112 |
| MaskGIT, 160k videos, 1 step | 79 min | 230 | - | 110 |

(MaskGIT rows redone 2026-12-19 after the decoding bug. The one-step run gives 230 at T = 1, the same as the old
"8-step" score, which confirms that the old scores were one-pass.)

With equal data, MaskGIT leads clearly at T = 1 and T = 0.4 and ties in greedy decoding. Comparing each model's best
setting instead, equal data gives a tie: NCM 110 (greedy, stopped after 6 levels) vs MaskGIT 109 (T = 0.4). (Two more
MaskGIT settings on 72k videos do not beat that: 130 at T = 0.7, 147 at T = 1 with 16 steps.) With 160k
videos MaskGIT reaches 91. Refinement is what makes MaskGIT's sampling work: at T = 1 the same trained model goes from
230 in one pass to 91 in eight. So a 5M model trained for about 80 minutes *can* sample this data reasonably well.

**4. Do codes within a level depend on each other? Barely.** NCM samples all codes of a level independently. To test
whether that loses anything, a version of NCM (`ncm_mask`) was trained to predict a level's hidden codes when some of
that level's codes are revealed, so it can also refine a level over several steps as MaskGIT does. Three checks:

- *Revealing true codes.* Revealing 25-90% of a level barely changes the loss on the rest at any level (for example 5.83 to
  5.83-5.87 nats at level 6). For single-scale MaskGIT, 25% revealed cuts it from 3.96 to 2.06.
- *Refining samples* (validation FVD, T = 1). In the blind control the model keeps its confident guesses as usual but is
  never shown them, so any gain comes from the selection alone:

  | model | 1 step | 8 steps, blind | 8 steps |
  |---|---|---|---|
  | NCM, refinement inside each level | 351 | 282 | 282 |
  | MaskGIT, 160k videos | 230 | 201 | 91 |

  Refinement does improve NCM, but seeing its own codes adds nothing. The gain is the same kind as from lowering the
  temperature, and with greedy decoding there is no clear gain (195 with 1 step, 189 with 8).
- *Can this model use revealed codes at all?* Yes: a small copy trained on synthetic codes drops from 2.8 to 0.02-0.17 nats
  when the codes of a level are tied together, and stays at 2.8 when they are independent (`src/reveal_control.py`).

Weak dependence could still be missed, and this says nothing about other tokenizers or larger models. `ncm_mask` is also
worse than plain NCM in one step (T = 1: 351 vs 308; greedy: 195 vs 146), since its training is split over masking rates.
It agrees with the earlier sequential diagnostic, which also gained nothing from seeing a level's earlier codes.

**5. Does coarsening time cause the problem? Not by itself.** In the space-only hierarchy every level keeps all 10
frames and only space is coarsened (2,040 codes instead of 1,473; same 72k training videos, 74 min). Validation FVD:

| hierarchy | reconstruction (FVD / PSNR) | T = 1 | T = 0.4 | greedy | soft decisions |
|---|---|---|---|---|---|
| time and space | 23 / 25.8 dB | 308 | 155 | 146 | 130 |
| space only | 22 / 28.1 dB | 250 | 252 | 260 | 150 |

The space-only tokenizer reconstructs better, but its codes are not easier to generate overall: better at T = 1, much
worse at T = 0.4 and greedy, and about the same with soft decisions. So a hierarchy that reconstructs well is not
necessarily easy to generate. Its nearly flat score across temperatures was checked for a decoding bug: the training and
generation passes agree exactly at every level, and the outputs do differ. Samples: `results/samples_ncm_space.png`
(shapes change from frame to frame, even with greedy decoding).

What drives the space-only scores (validation FVD):

| space-only NCM | T = 1 | greedy |
|---|---|---|
| generates everything | 250 | 260 |
| true level 0 given (one code per frame) | 270 | 163 |
| true levels 0-3 given | - | 72 |
| stops after 6 levels | - | 217 |
| stops after 5 levels | - | 187 |

The flat curve has two different causes. Greedy decoding is held back mostly by the coarsest level, which here is ten codes,
one per frame, predicted independently of each other (3% correct); giving the true ones removes 97 points. At T = 1
the true level 0 does not help, so there the sampling noise in the finer levels dominates. Best against best, space-only
NCM reaches 150 (soft decisions) and the time-and-space NCM 110 (greedy, stopped after 6 levels). In this setup coarsening
time helps. A likely reason, not tested: one code for the whole clip fixes a plan that all frames share.

**6. Is the random bouncing the problem? No.** Both models were retrained on 72k videos in which digits reflect off the walls
instead of getting a random new velocity, so the 5 context frames essentially determine the future. Validation FVD, each
model tested on videos of the kind it was trained on:

| model | bounces | T = 1 | T = 0.4 | greedy |
|---|---|---|---|---|
| NCM | random | 308 | 155 | 146 |
| NCM | deterministic | 316 | 160 | 135 |
| MaskGIT, 8 steps | random | 166 | 109 | 143 |
| MaskGIT, 8 steps | deterministic | 175 | 118 | 132 |

(Deterministic videos: repeat last frame 198; reconstruction 23 multiscale, 28 single-scale.)

Every change is within noise. NCM's loss per code also barely moves: it falls at the two coarsest levels (2.25 to 2.09 and 4.12 to
3.70 nats) and stays the same at the finest four (5.2, 5.3, 5.6, 4.6). With a predictable future, an ideal model's loss would be close
to zero, so here the remaining 4.6-5.6 nats are the model's own error, not real uncertainty about the future. Both models are
already inaccurate on the first predicted frame (SSIM 0.69-0.77, against about 0.96 for reconstruction). Since NCM can fit 128 videos
exactly (follow-up 1), what is missing is learning motion that carries over to new videos. That points to too little training or
too small a model, for both methods. Follow-up 7 tests the first.

**7. Does more training help NCM? Yes, a lot.** The same model trained on 160k videos instead of 72k (130 min instead of 67):

| test FVD (2,048 videos) | T = 1 | T = 0.4 | greedy | greedy, stop after 6 levels | soft decisions |
|---|---|---|---|---|---|
| NCM, 72k videos | 303 | 148 | 136 | 106 | 130 |
| NCM, 160k videos | 195 | 133 | 126 | 97 | 69 |
| MaskGIT, 72k videos, 8 steps | 156 | 104 | 135 | - | - |
| MaskGIT, 160k videos, 8 steps | 81 | 85 | 108 | - | 97 |

The loss on held-out videos falls at every level, most at the levels that were failing:

| nats per code | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
|---|---|---|---|---|---|---|---|---|
| NCM, 72k videos | 2.25 | 4.12 | 4.13 | 4.16 | 5.22 | 5.27 | 5.60 | 4.58 |
| NCM, 160k videos | 2.05 | 3.72 | 3.62 | 3.50 | 4.46 | 4.28 | 4.66 | 3.85 |

Repeating the check from follow-up 2 (true coarse levels, validation FVD), the generated fine levels no longer make things worse under greedy decoding:

| fine levels | levels 4-7 (4 true levels) | levels 6-7 (6 true levels) |
|---|---|---|
| left out | 87 | 30 |
| NCM 72k, greedy / T = 1 | 117 / 216 | 43 / 77 |
| NCM 160k, greedy / T = 1 | 80 / 123 | 33 / 41 |

*Is it fair that only NCM had soft decisions?* MaskGIT was given the same option: at each position the decoder gets the expected code
vector from the step that fixed it. It makes MaskGIT worse in every setting tried (validation, 160k videos: 8 steps at T = 1, 107 instead of 91;
T = 0.4, 117 instead of 93; greedy, 133 instead of 112; one step, 229 instead of 110). So the tie with MaskGIT is not explained by a missing option.

The loss was still falling at the end of this run (4.23 at 7,500 steps, 4.11 at 10,000), so NCM may not have reached its limit.

**8. Can NCM give varied futures without losing quality? Yes: sample the coarse levels, use soft decisions for the rest.** No
retraining; same 160k model, T = 1 for the random levels. The number of random levels was chosen on validation. To check that the outputs really vary, the
simulator was restarted after the 5 context frames of 256 test videos to draw 10 true futures each (`src/diversity.py`). Spread is
the mean distance between the centres of mass of two samples; the last column asks whether a model varies on the videos where the true future does.

| method | val FVD | test FVD | SSIM best@10 | spread, pixels | correlation with true spread |
|---|---|---|---|---|---|
| NCM, fully soft | 72 | 69 | 0.666 | 0 | - |
| NCM, first level random | 71 | 66 | 0.684 | 2.7 | 0.33 |
| NCM, first 2 levels random | 69 | 64 | 0.689 | 4.7 | 0.44 |
| **NCM, first 3 levels random** | **68** | **66** | 0.683 | 5.1 | 0.43 |
| NCM, first 4 levels random | 78 | 71 | 0.679 | 5.2 | 0.44 |
| NCM, all 8 levels random | 196 | 195 | 0.669 | 5.4 | 0.44 |
| MaskGIT, 8 steps, T = 1 | 91 | 81 | 0.663 | 5.2 | 0.28 |
| MaskGIT, 8 steps, T = 0.7 | 83 | 74 | 0.677 | 5.0 | 0.34 |
| MaskGIT, 32 steps, T = 1 | 76 | 69 | 0.668 | 6.6 | 0.19 |
| true futures | - | - | - | 4.1 | 0.94 (a second set of true futures) |

*Is this only because of the longer training? No.* On the 72k model the same decoding (first 3 levels random) gives 96 on validation and 93 on
test, where plain sampling gives 308 and 303, and MaskGIT's best with 72k videos gives 109 and 104.

Nearly all of NCM's variety comes from its first two or three levels (36 of 1,473 codes); randomness after that mostly adds damage.
Every model spreads more than the true futures (except NCM with 0 or 1 random levels), and the modest correlations show that part of the spread is
the model's own error rather than real uncertainty.

## What would change the conclusion

- **Scale.** Both models were still improving with more data, and the tie holds at both sizes tested. The next step is the same comparison
  with 10-50x the compute and a larger model, to see whether the tie holds, and whether plain random sampling of every level starts to work. If
  it stays near "repeat last frame" while MaskGIT keeps improving, that weakness belongs to the method rather than the training.
- **Repeats.** A second and third seed for both 160k models would show whether the tie is stable.
- **Fixes suggested by the diagnostics** (a third, sampling only the coarse levels, was tried and worked: follow-up 8):
  1. Make sampling noise less harmful: train the decoder, and each level's input, on NCM's own sampled codes rather than
     uniformly random corruption.
  2. Train the tokenizer with a term for how predictable its codes are, since a hierarchy that reconstructs well is not
     necessarily easy to generate (follow-up 5).
- **A second benchmark.** SM-MNIST is synthetic. BAIR robot pushing or UCF-101 would test whether the
  findings hold for natural video.

## Caveats

- One seed per configuration. FVD differences under about 10 at N = 2048 (or about 20 at N = 1024) are
  within noise.
- FVD uses the PyTorch I3D port, so absolute values are comparable across these runs but not to numbers in papers.
- NCM's training code is not public. Code corruption (rate ~ U(0, 1), level 0 skipped) and the
  loss weights (alpha = 0.5) follow the paper and the released configs; other choices might do better.
- The 160k comparison matches training videos and steps, not time: NCM took 130 minutes and MaskGIT 79.
- The mixed decoding was found after looking at test scores of other settings, though its number of random levels was chosen on validation.
- Follow-ups 1-6 use the 72k NCM with plain decoding. Follow-up 7 shows that model was undertrained, so their findings, such as the lack of dependence within a
  level, might change with more training.
- FVD rewards realistic-looking video and does not check that a model covers all possible futures. A deterministic decoder can
  score well on it.

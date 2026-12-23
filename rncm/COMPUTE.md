# R-NCM v2: compute plan

All numbers come from `compute.py` (CPU, analytic). Run it with `errorsource/venv/Scripts/python.exe rncm/compute.py`; it writes `results/compute.json`. E0 replaces every estimate with FLOPs measured by `FlopCounterMode`. If any stage changes by more than 20%, this file is reissued for approval.

## Assumptions

| item | value | source |
|---|---|---|
| effective throughput, TITAN RTX, fp16 autocast | **9.19 TFLOP/s** | measured: NCM-size training, batch 16, 0.151 s/step (`ncm_bidir/results/profile.json`) |
| overhead factor | ×1.35 | data generation, in-training evaluation, checkpoints, contention on a shared GPU |
| tokenizer (stages S and I) | 70 GFLOP per training video (estimate); encode 10.3, decode 14.3 | the measured conv backbone of `tok_joint` (50.6 GFLOP train) plus a 2-layer, width-192 query transformer |
| swap pair | 183 GFLOP per pair | 2 × train + 3 × decode |
| generator (stages S and I) | 8 layers × width 320; 9.8M block parameters; forward 17.4 GFLOP over 660 tokens; train 62.6 GFLOP per video (includes frozen encoding) | `compute.py` |
| generator (stage R) | 10 × 384; 17.7M block parameters; 1,024 tokens; forward 52.3; train 198 GFLOP per video | `compute.py` |
| budgets | tokenizers 400k videos (fixed by the E1 pilot, cap 600k); generators 480k videos; real stage: tokenizers 600k, generators 1.0M | EXPERIMENT_ROADMAP.md |

## GPU-hours per experiment

| exp | content | GPU-h |
|---|---|---|
| E0 | smoke and overfit tests | 1.0 |
| E1 | 2 convergence pilots (≤ 600k videos) + A* and Q × 2 seeds | 8.0 |
| E2 | NCM-forward, MaskGIT, AO, flow × 3 seeds on A*, plus step-curve evaluation | 17.4 |
| E3 | Q-swap, Q-unpaired, Q-randpair, Q-m × 2 seeds | 9.1 |
| E4 | AO on 4 tokenizers × 3 seeds, plus evaluation and the edit protocol | 18.2 |
| E5 | greedy-revision model × 3, SAR fine-tune × 3, 7 samplers × 2 compute levels × 3 seeds | 10.1 |
| E6 | blocked-feedback training × 3; predictive regularizer (2 tokenizers + 3 generators) | 10.4 |
| **stage S** | | **74.2** (+20% contingency → **89 requested**) |
| E7 | interacting world: 2 tokenizers × 2 seeds, 4 generators × 3 seeds | 28.8 (+20% → 35) |
| E8a | BAIR-64: 2 tokenizers, 3 generators × 3 seeds | 89.9 |
| E8c | CLEVRER-64: same | 89.9 |
| **total** | | **282.8** (about 340 with contingency) |

Per-run figures:
- a stage-S tokenizer takes 1.1 GPU-h;
- a stage-S generator takes 1.2 GPU-h;
- a stage-R generator takes 8.1 GPU-h.

None needs more than one TITAN RTX.

## Memory (under the 20 GiB cap)

Measured anchors:
- the NCM-size generator peaked at 3.2 GiB (fp16, batch 16) and 4.3 GiB (fp32);
- probe retraining was smaller.

Estimates:

| run | estimated peak |
|---|---|
| stage-S generator (batch 32, 660 tokens, fp16) | ≈ 6–8 GiB |
| tokenizers (batch 16) | ≈ 3–5 GiB |
| stage-R generator (batch 16, 1,024 tokens, width 384, fp16) | ≈ 10–14 GiB |

E0 measures each one. A run that would exceed 18 GiB uses gradient accumulation; it is never allowed to raise the cap.

Other people's programs share this GPU. Jobs wait for free memory and never compete for it.

## Wall-clock

- Stage S is about 74 GPU-h. Run sequentially with no contention, that is about **3.5 days**.
- Seeds are independent, but they will not run in parallel on one GPU. Concurrency would distort the timing measurements, and the user's other programs need room.

## Approval requested

| checkpoint | request |
|---|---|
| **AP0 (now)** | stage S, **89 GPU-h** including contingency |
| AP2 | stage I, **35 GPU-h**, decided on the stage-S report |
| AP3 | stage R, **90 GPU-h per dataset**, plus the BAIR (and CLEVRER) downloads |

The earlier 90-minute cap applied to the earlier studies. This roadmap needs an explicit new budget.

## What is not affordable here

The following would need hardware or a cluster outside the current constraints:
- Kinetics-600;
- 128×128 or larger;
- models above about 50M parameters;
- matching MAGVIT- or MaskViT-size baselines (128–464M).

Stage R is therefore designed around **matched-compute comparisons**. External numbers are context, not claims.

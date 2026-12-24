# R-NCM v3: compute plan

All numbers come from `compute.py` v2. Run it on CPU with `errorsource/venv/Scripts/python.exe rncm/compute.py`; it writes `results/compute.json`.

- **Until E0:** they are FLOP estimates.
- **After E0:** end-to-end profiling writes `results/throughput.json`, and `compute.py` then reports measured hours, with only a 1.15 contention factor added.
- **v1** is kept as `compute_v1.py` and `results/compute_v1.json`.

## Audit of v1

| # | defect in v1 | effect | fixed in v2 |
|---|---|---|---|
| 1 | `TOK_TRAIN` = 70 GF, below 3 × (encode 10.3 + decode 14.3) = 73.8 GF | about 5% under-count for every tokenizer | unit costs derived consistently |
| 2 | `TOK_PAIR` defined but never used. It also costed the 3 extra decodes at forward cost (183 GF instead of 190.5 GF trained) | paired arms appeared to see as many videos as single arms | pair steps costed explicitly. A paired arm at matched FLOPs sees 200k single videos plus 77k pairs, against 400k single videos |
| 3 | "Q-unpaired sees the same videos" contradicted FLOP matching, since single steps are cheaper | the control was matched on neither axis | the control is now Q-randpair (D): identical per-step cost, so it is matched in FLOPs, steps and videos at once |
| 4 | E2 evaluation counted 3 of its 6 sampler settings. E5 costed 24 passes for samplers specified at 8 and 16 | evaluation mis-estimated in both directions | every sampler is a row at its own pass count |
| 5 | Missing: D_g probes ("inside contingency"), the edit protocol, influence maps, FVD features, CPU tracking and legality time, and every fallback run (E1 4-layer, E2 gate-F, E3 redesign) | the 20% contingency could not hold them; gate F alone is about 5 GPU-h | each is an explicit row; fallbacks are separate conditional rows, outside any approval until triggered |
| 6 | The E1 budget rule could raise tokenizer budgets to 600k with no change in the estimate. FLOPs alone ignored data generation, the Python evaluation pipeline and contention | estimates not tied to what actually runs | E0 measures seconds per unit end to end; a pre-declared scaling rule keeps study 1 under its cap |

## Assumptions (until E0 profiling)

| item | value |
|---|---|
| throughput anchor | 9.19 TFLOP/s effective (measured NCM-size training, `ncm_bidir/results/profile.json`), with a ×1.35 overhead |
| tokenizer, per single training video | 73.8 GF |
| tokenizer, per pair | 190.5 GF |
| AO generator (8 × 320, 660 tokens) | forward 17.4 GF; training 62.6 GF per video |
| information probe (2 × 192) | 15.8 GF per training video |
| budgets | each tokenizer arm: 400k single-video FLOP equivalents; each generator: 480k videos |
| evaluation | 6,144 samples per sampler setting |

## Study 1 (requested): E0 plus arms A, B, C, D, one seed

| item | GPU-h |
|---|---|
| E0 profiling and smoke/overfit tests (cap) | 1.0 |
| tokenizers A and B (1.20 each) | 2.4 |
| tokenizers C and D (single half 0.60 + pair half 0.60, each) | 2.4 |
| information probes (4 × 0.13) | 0.5 |
| tokenizer diagnostics (influence maps; swap and composition decodes) | 0.2 |
| **S1a subtotal, with E0** | **6.5** |
| AO generators (4 × 1.23) | 4.9 |
| evaluation: 7 sampler settings × 4 generators, plus decoding | 1.7 |
| edit protocol | 0.05 |
| **S1b subtotal** | **6.7** |
| **study 1 total** | **13.2** |
| optional A0 (NCM-forward on A's tokens): added only if the measured projection with it stays ≤ 16 | +1.2 |
| **requested cap** | **16.0** |

**Not counted as GPU time.** The legality search and the identity fit run on CPU, and their wall-clock time is not yet measured at evaluation scale. E0 measures it.

## Conditional studies (not requested; each needs approval)

| study | GPU-h |
|---|---|
| S2 confirmation: ≤ 2 promoted architectures × 3 seeds, plus NCM-forward and MaskGIT baselines × 3, plus evaluation | 27.8 |
| FB1 (AO with 70% forward patterns) | 1.2 |
| FB2 (C with top-k selection: tokenizer + generator) | 2.4 |
| S3 interacting objects | about 29 (v1 estimate, to be recomputed) |
| S4 real video | about 90 per dataset (v1 estimate, to be recomputed) |

## Memory

| job | expected peak |
|---|---|
| any study-1 job | ≤ 8 GiB (stage-S models, batch 16–32, fp16) |

Every job also sets a 20 GiB per-process cap.

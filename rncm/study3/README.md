# R-NCM Study 3

**Central question:** can hierarchical video generation separate the *selection* of a possible future from its
*detailed realization*, while preventing prediction errors from accumulating across representational levels?

**Objective of the approved 12 GPU-hour tier (S3-0, S3-1, S3-2):** decide which mechanism to build next.
- Trained bidirectional (upward) revision stays an open option. A negative frozen-model result does not disprove
  trained hierarchical revision.
- The binding rules are [PREREG.md](PREREG.md), committed before any Study 3 GPU job.
- The response to the second review is [REVIEW2_RESPONSE.md](REVIEW2_RESPONSE.md). PREREG_DRAFT.md is kept unchanged
  for comparison.
- confirm3, confirm2 and the Study 1 final pool stay sealed for the whole tier.

**Code of the tier:**

| file | role |
|---|---|
| s3common.py | Study 3 ledger (cap 12.0 union GPU-hours), shared helpers |
| s3splits.py | seeds; confirm3 sealed |
| simevents.py | event pools and the glyph-fit readout v2.1 |
| estimators.py | κ, column scores, L2, descriptive MI |
| gates.py | G1–G7, hardened |
| latent_gen.py, train_gen3.py, train_tok3.py | arms and trainers |
| s3sampler.py | keyed 8-pass samplers |
| eval3.py, readout_cal3.py | evaluation; readout calibration and G7 |
| smoke3.py, tests/test_resume3.py | S3-0 GPU checks |
| s3_jobs.py, s3_sched.py | jobs and scheduler with a projected-budget hard stop |
| s3_analyze.py | every PREREG rule, applied mechanically |

**CPU tests:** test_estimators, test_gates, test_simevents, test_latent_gen and test_analyze, all under `tests/`.

**Design and audit documents (proposal stage):**

| file | phase | content |
|---|---|---|
| [audit/PHASE0_AUDIT.md](audit/PHASE0_AUDIT.md) | 0 | the instrumented D1 / H9 / CI_fine mask-exposure audit; the "70×" correction; the masked-pass decomposition; the CI_fine candidate-set differences and mass bounds |
| [LITERATURE.md](LITERATURE.md) | 1 | adversarial review: closest methods, equations, novelty verdicts |
| [MECHANISM.md](MECHANISM.md) | 2, 3 | 2^(5−1)_V tokenizer factorial with anchors and published-style baselines; the uncertainty-coordination design (controls, variance decomposition, coupled noise, calibration) |
| [ARCHITECTURE.md](ARCHITECTURE.md) | 4 | candidate Decision–Realization Pyramid (DRP): objective, gradient flow, sampler, alternative explanations, honest novelty |
| [RIGOR.md](RIGOR.md) | 5 | seeds; prospective gates with finite-sample justification; pools; harder simulator; real-video stage (approval required) |
| [ROADMAP.md](ROADMAP.md) | 6 | stages S3-0 … S3-7 with hypothesis, implementation, controls, expectations, failure readings, statistics, compute; decision tree |
| [COMPUTE.md](COMPUTE.md) | 6 | 12 / 36 / 72 union-GPU-hour tiers from measured Study 2 throughput |
| [PREREG_DRAFT.md](PREREG_DRAFT.md) | 5, 6 | the preregistration draft: gates, families, rules, MES, confirmation |
| [gates.py](gates.py), [tests/test_gates.py](tests/test_gates.py) | 5 | gates G1–G7 implemented and hardened (review 2); all unit tests pass (CPU) |

**Results of the CPU work** (`results/s3/phase0/`):
- mask_exposure.json, posthoc_phase0.json;
- gate_tests.json (including the occupancy table);
- chance_calibration.json;
- crash log.

**Run the CPU work again:**

```
cd vidgeneration/rncm
set CUDA_VISIBLE_DEVICES=-1
python tools/supervise.py 20 LOG study3/audit/phase0_masks.py
python tools/supervise.py 40 LOG study3/audit/phase0_posthoc.py
python tools/supervise.py 10 LOG study3/audit/calib_chance.py
python tools/supervise.py 10 LOG study3/tests/test_gates.py
```

`python` is the venv interpreter `errorsource/venv/Scripts/python.exe`.

# R-NCM Study 3: design and audit materials (proposal; nothing trained)

**Central question:** can hierarchical video generation separate the *selection* of a possible future from its
*detailed realization*, while preventing prediction errors from accumulating across representational levels?

**Status (2026-12-26):**
- Design only.
- No training, no GPU use, no downloads, no sealed pool opened.
- All work so far is CPU audit of saved Study 2 outputs, CPU unit tests, and the documents below.
- Study 1 and Study 2 results, gates, preregistered verdicts and checkpoints are unchanged. Two dated interpretation
  corrections were added to `study2/REPORT_S2.md`.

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
| [gates.py](gates.py), [tests/test_gates.py](tests/test_gates.py) | 5 | gates G1–G7 implemented; 12 unit tests pass (CPU) |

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

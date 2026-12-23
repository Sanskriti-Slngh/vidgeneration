# v3 two-level state proof of concept: stopped at gate V4 (overfitting sanity)

Run 2026-12-21. The design is `../../DESIGN_v3.md` (approved). Settings are in `../config3.py`. Raw results:
- `t0_checks.json`
- `v4_overfit.json` and `v4_overfit_log.jsonl`
- `diag_v4.json` and `diag_v4_log.jsonl`
- `gpu_ledger.json`

The v2 pilot (`../../pilot/`) and every earlier result are unchanged.

## Summary
- **All technical checks (T0) passed**, including your extra one: every concept field is identifiable from a trajectory.
- **The overfitting sanity gate (V4) failed.**
  - The training loss fell to 3% (concept) and 1% (trajectory) of its start.
  - But given the true concept, the generated trajectories are off by a median **0.74 px** RMS. The gate requires ≤ 0.2 px.
  - Only **17%** of full-cascade samples lie within 0.5 px of a training trajectory. The gate requires ≥ 90%.
- **As the stopping rules require, nothing further ran:** no profiling, no main training, and no V1–V3 or revision experiments (E1–E4). So there are no results at 16 or 32 calls.
- **GPU time: 2.4 of 47 minutes.**

## T0, technical checks (all pass; `t0_checks.json`)

| check | result |
|---|---|
| state encode / decode round trip | exact (height error 2e-7 px); all ground-truth states readable |
| rendering ground-truth states | bit-identical to the pilot data path |
| tracker on 1,000 ground-truth state renders | 1,000 / 1,000 succeed; render-based and state-based verdicts agree on 100% of clips |
| exact-velocity sampler test | all 18 schedule × step-count combinations recover the data point (max error 1.2e-7) |
| renderer does not correct errors | teleports, flicker, penetration, hovering and identity flips are tracked back exactly (≤ 0.057 px; 0 presence or category errors) |
| blind mask isolation | bit-identical on CPU and GPU |
| **concept identifiability from the trajectory** (your extra check) | **4,000 / 4,000 slots**: the exact fit recovers every field within tolerance, and none needed the observational-equivalence fallback. A block's restitution is unobservable; the existing rule already treats it as equivalent |
| model size | 537,236 parameters (the design estimated ≈ 0.45M) |

## V4, overfitting sanity: FAIL (`v4_overfit.json`)
The run used 64 scenes, 2,000 steps and the fixed settings. Samples used the raw weights, as declared.

| criterion | requirement | result | |
|---|---|---|---|
| concept loss, final / step 0 | ≤ 5% | 2.9% | pass |
| trajectory loss, final / step 0 | ≤ 5% | 1.1% | pass |
| trajectory given the true concept: median RMS to the true trajectory | ≤ 0.2 px | **0.74 px** | **fail** |
| cascade samples within 0.5 px of a training trajectory | ≥ 90% | **17%** (median nearest distance 0.66 px) | **fail** |

## Diagnosis after the failure (`diag_v4.json`)
**Nothing was changed.** The identical run was repeated, with the same seed and the same final loss to all digits, and then measured.

- **More sampling steps do not help.** The median error is 0.74 px at 10 steps, 0.78 at 40 and 0.81 at 160. So the error is not discretisation error from the sampler; it is in the model's predictions.
- **The prediction itself is imprecise.** Given the true concept, the one-step clean-trajectory estimate is off by a median 0.37 px even at low noise (σ = 0.1), and by 0.99 px from pure noise.
- **The error sits in the falling part of the clip.** Mean height error by frame:
  - frames 0–5 (held and falling): 0.8–1.3 px;
  - from frame 9 on (resting): 0.1–0.2 px.

  The model gets the easy constant parts right, and does not yet map drop height and release time precisely onto the fall.
- **Why the loss looked good.** The averaged loss hides this. Resting frames, empty slots and the identity fields are easy, and they make up most of the trajectory values.

## What this means
- **The objective and sampler are mechanically sound,** by the exact-velocity test and the deterministic reproduction.
- **This model and recipe did not learn the concept → trajectory map precisely,** even on 64 memorisable scenes in 2,000 steps.
  - The main run would have trained for far longer, on 400,000 scenes.
  - But the gate exists to catch exactly this: a model that cannot reach ≤ 0.2 px on 64 scenes would make V1 and the revision tests unreliable.
- **Whether the cause is the short overfitting run, the width, or how the loss is spread over easy values is not tested.** Changing any of them would be a redesign, which needs your approval.
- **Hierarchical revision remains untested.**

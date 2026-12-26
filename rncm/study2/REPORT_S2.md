# R-NCM Study 2 report: exploratory 12 GPU-hour stage (DRAFT, filled as results arrive)

Preregistration: `rncm/prereg/S2.md`, commit 892bd6e, committed before any Study 2 experiment.
Every classification below comes from `study2/s2_analyze.py`, which applies the preregistered rules mechanically and writes
`results/s2/analysis.json`. No threshold was changed after any result was seen. Observed results (§§2–7) are kept separate
from interpretation (§8) and from hypotheses (§9). Study 1's final pool and Study 2's confirm2 pool stayed sealed.

## 0. What was run, and what was not

| item | status | union GPU-h |
|---|---|---|
| S2-0: tests, resume checks, profiling, smoke runs | done | 0.37 |
| H0 metric validity (CPU) | done | 0 |
| D1 full on Study 1 A and B | done | PENDING |
| ... | | |

## 1. Metric validity (H0): what the metrics can and cannot show

Result (mcal2, 512 videos; criteria from prereg §6):
- **False alarms: pass.** ILL and IDN false alarms stay ≤ 10% for every appearance-only degradation with sharpness ratio
  ≥ 0.35 (blur σ 0.5 / 1.0, ghosting, glyph morph 0.2 / 0.4). The largest increase is ILL +1.6 pp under blur 1.0.
- **Blur outside the valid range.** Blur σ ≥ 1.5 (sharpness ratio ≤ 0.30) saturates both metrics (ILL 0.97–1.00). Any
  sample set with sharpness < 0.35 is therefore uninterpretable on ILL / IDN. Sharpness is reported next to every value.
- **Detection: fail on three faults.**
  - ILL misses 59% of single-frame 8 px jumps and 97% of frozen frames.
  - IDN detects swaps (92%) but misses 84% of near-complete glyph morphs (α = 0.8).
- **Consequence (prereg §6).**
  - ILL is a false-alarm-safe measure of *sustained* motion legality, not of isolated single-frame faults.
  - An "equivalent on ILL" result does not exclude single-frame glitches. Wherever that matters, DET (determined
    contexts) and jerk are reported alongside.
  - IDN equivalence does not exclude gradual identity morphing.

## 2. Are the coarse levels used as plans? (D1, Study 1 checkpoints)

Design (prereg §3):
- **Intervention.** Levels ≤ k of the controlled draft are replaced *before* the dependent levels are generated. Context,
  Gumbel noise, mask schedule and weights are held fixed.
- **Cases.**
  - C1: replace the coarse levels after the fine levels exist, with no regeneration.
  - C2: regenerate only level k+1.
  - C3: regenerate every dependent level.
  - C3g: C3 with the replacement visible only while generating.
- **Pools.**
  - det2: 512 contexts whose future is unique, so position error to the truth is meaningful.
  - dev2: 2,048 contexts, with plan following measured on the 2,002 free (stochastic) contexts against an *alternative
    valid future* drawn by the simulator. That condition is labelled ORACLE-sim. No ground truth is used anywhere else.

### 2.1 Primary family (Holm over {U, M, Rnd} × {A, B}; k = 1; det2; px improvement; MES = 10% of DET_gen)

| arm | DET_gen | U = gen − oracle | M = masked − gen | Rnd = random − gen |
|---|---|---|---|---|
| A | 2.59 px | **+0.66** [0.54, 0.79] supported | −0.18 [−0.25, −0.11] equivalent | **+1.29** [1.11, 1.47] supported |
| B | 1.70 px | **+0.21** [0.14, 0.30] supported | −0.09 [−0.14, −0.04] equivalent | **+0.63** [0.53, 0.74] supported |

(Holm-adjusted 95% bootstrap CIs, 10,000 context resamples.)

### 2.2 Plan following and context following

| arm | PFR C3 | PFR C3g | PFR C1 | PFR C3, alternative > ε from recorded | CF (other-context prefix) |
|---|---|---|---|---|---|
| A | 0.64 [0.61, 0.66] | 0.42 [0.40, 0.45] | 0.06 [0.05, 0.07] | 0.61 [0.59, 0.64] | 0.49 [0.44, 0.54] |
| B | 0.81 [0.79, 0.83] | 0.79 [0.77, 0.81] | 0.015 [0.009, 0.021] | 0.80 [0.78, 0.82] | 0.84 [0.81, 0.88] |

### 2.3 Preregistered labels
- **A:** H "mixed". U and Rnd are supported but M is equivalent, so it is neither H-A nor H-B nor H-C. Mechanism
  **USE-NO-COMPENSATE**: it follows the plan, but given another context's coarse prefix only half of its samples stay
  near the true future.
- **B:** H "mixed". Mechanism **USE-AND-COMPENSATE**: it follows a valid alternative plan 81% of the way to the ceiling, and
  with a wrong-context prefix it keeps 84% of its own truth-following rate.

PENDING: B_ref240 and the other 240k arms; token KL; corruption curves; COV per condition; mask-family frequencies.

## 3. Architectural attribution (screens H1–H6)
PENDING

## 4. Repair, compensation and coarse utility
PENDING

## 5. Controlled upward feedback (H9) and CI_fine
PENDING

## 6. Removing the hierarchy (B_flat, B_fine)
PENDING

## 7. Compute
PENDING

## 8. Answers to the ten questions
PENDING

## 9. Hypotheses (not established here) and next experiment
PENDING

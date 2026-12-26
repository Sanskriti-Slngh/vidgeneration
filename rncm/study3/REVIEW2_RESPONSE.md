# Response to the second review

Each criticism was checked against the code as committed at 10b1c0a, and against the mathematics, before anything was
changed. The check script is `audit/review2_verify.py`, which loads the committed modules through `git show`; its output
is `results/s3/review2/verify.json`. **All seven criticisms hold.** None was found incorrect.

The corrections are listed below. The binding rules are in [PREREG.md](PREREG.md), committed before any Study 3 GPU job.

| # | criticism | verified? | what changed |
|---|---|---|---|
| 1 | Nested sampling penalizes calibration | Yes. Expected distinct outcomes: 13.06 for 16 draws vs 35.02 for 128. On simulated data the old pooled score gives a calibrated early-selecting model an excess TV of 0.424, and a late-selecting one −0.002. | Nested sampling is kept for coordination only. Marginal scores use the 8 columns, each 16 independent prefix draws, scored against matched 16-draw simulator references and averaged (`estimators.column_scores`); an unbiased L2 calibration distance is added. Test: early vs late selection with equal marginals give equal column scores, while the old score differs by > 0.2. All CIs use a context bootstrap, which covers the dependence between columns that share prefixes. |
| 2 | The entropy estimator is biased | Yes. In the reviewer's mixture example (36 classes, 16 × 8, ρ = 0.75) the true normalized MI is 0.604 and the old estimator gives 0.450. Four alternative MI estimators were also inadequate (maximum bias 0.12–0.34). | The decision statistic is now κ = (A_w − A_b)/(1 − A_b), the between-prefix agreement share (Gini–Simpson ANOVA). It has a different estimand from MI, explained in PREREG §4.1. κ is unbiased to within 0.002 over 33 settings, including intermediate strengths near the threshold, non-uniform laws, Dirichlet laws and 30% invalid outcomes. The H3-1 rule (95% lower bound ≥ 0.5) supports with probability 0 at κ ≤ 0.45 and 1 at κ ≥ 0.56. MI is descriptive only. |
| 3 | Harden all gates | Yes. NaN passed `recon_gate`, `latent_usage_gate` and `chance_gate`; inf passed `recon_gate`; an out-of-range accuracy passed; mismatched lengths were silently truncated. | `gates.py` rejects non-finite, out-of-range, empty, mismatched and undefined inputs. A rejection is a failed decision (`decide`). There are 37 invalid-input regression tests, including both reproductions; constant-event outputs are undefined, not perfect. |
| 4 | Separate technical validity from scientific outcomes | Yes. G6's 20% between-S share was the H3-1 / H3-3 quantity, and the retry rule replaced the original arm. | G6 is a pathway check only: swap KL, posterior CE gain, and the naive control. An arm that fails stays in every comparison with a label, and recovery attempts are reported separately. G-NOISE: identical masks, inputs and targets for all K candidates (tested). Compute is counted (2.33× G-HIER per step). Equal-step claims (both seeds) are separated from equal-compute claims (G-NOISE-EC, exploratory). |
| 5 | Experimental ambiguities | Yes, each sub-point. | **G5 vs H3-4:** G-HIER's masked pattern is untrained (an OOD diagnostic), so H3-4 and H3-5 are exploratory diagnostics, not primary comparisons. **Degraded-video readout validation:** blur, contrast/noise, missing target, teleport, early bounce, frozen, rapid re-bounce and two-outcome blends; three readout versions, with the history reported (PREREG §3). **Event law vs selection:** χ² p = 0.95 on 10⁵ selected contexts; 21 stratified tests; 3,000 exact signature checks. **Invalid outcomes:** reported separately and never counted as successes. **G-FLAT and G-MASK:** single seed, exploratory. **Replication vs seed luck:** an explicit rule (PREREG §5, H3-0). |
| 6 | Phase 2 regression | Yes. The design has rank 16 with 16 parameters, and rank 16 with PSNR as a 17th column: 0 residual df, and PSNR adjustment not identified. | Recorded with proposed fixes (PREREG §7). Phase 2 is not run. |
| 7 | Preserve the architectural objective | Agreed. | Stated in PREREG and README. Trained bidirectional revision stays open, and a frozen-model negative result does not disprove it. |

## Changes made while implementing (before preregistration, on calibration data only)
- **Event readout.**
  - The first readout (a locator tracker) was too coarse on true frames: accuracy 0.88.
  - It was replaced by an analysis-by-synthesis glyph fit (v2).
  - Testing v2 on degraded videos showed two weaknesses on mcal3 development contexts:
    - rapid re-bounces with 1-px deviations passed as valid (19%);
    - two-outcome blends passed (12.5%).
  - v2.1 fixes both: rebounce false-valid 0.010 and blend 0.010 on the same contexts. It adds a legality check of the
    straight continuation and measures blend alternatives from the nearest class.
  - The G7 thresholds were not changed.
  - The final G7 decision uses held-out mcal3 contexts that were not used in development, plus reconstructions, on the
    GPU in S3-0.
- **G-LAT baseline.** On the toy two-mode test, the first implementation collapsed: every example used one latent
  code, and the posterior gain was 0.000. A collapsed latent would have made H3-3 a comparison against a broken
  baseline. Three fixes were made, all before any GPU run:
  - the posterior attends to the codes only, with the context added as a pooled summary;
  - a continuous warm-up (1,500 steps of 7,500; as the tokenizers' vq_warm) before the codebook is initialized from
    the encoder's features;
  - a dead-code restart rule that follows the encoder's features. In the previous rule a restarted code waited about
    690 steps; in the new rule it waits about 160.

  The toy test must show a posterior gain ≥ 0.05 nats/token before G-LAT is trained.
- **Module-name collision.** `models.py` and `simcoupled.py` put `ncm_bidir/` first on `sys.path`, and that folder has
  its own `gates.py`. `s3common` and `simevents` now pin `study3/gates.py`. Without the pin, `readout_cal3`'s G7 call
  would have failed.
- **Sampler noise.** Noise is keyed per row (context, slot), so batching cannot change a sample. Tested.
- **Seeds.** New dev3-ev and confirm3 seeds were drawn and checked unique (PREREG §0). confirm3 stays sealed.

## Tests (all CPU, all pass before GPU work)

| file | what it covers |
|---|---|
| `tests/test_estimators.py` | κ calibration, MI estimators, column scores, edge cases |
| `tests/test_gates.py` | every gate, including the invalid inputs |
| `tests/test_simevents.py` | signatures, event law, pool structure, readout v2.1 on true frames, corner and rapid pools, degradations |
| `tests/test_latent_gen.py` | shared initialization, min-of-K identical masks, a toy two-mode pathway test (G-NOISE uses ν, naive does not, G-LAT's posterior carries the mode), keyed-sampler reproducibility and batch independence, mask families |
| `tests/test_analyze.py` | decision logic on synthetic arms with known truth |

GPU-side checks run first in S3-0:
- `tests/test_resume3.py`: resume equivalence for all trainers;
- smoke training and evaluation of every arm;
- G7.

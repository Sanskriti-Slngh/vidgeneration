# Results, limitations and supported claims (living table for the ICML draft)

*Updated 2026-12-26 20:00.*

**Status codes:**
- **S**: supported by a preregistered rule.
- **O**: observation (descriptive, or one seed).
- **X**: exploratory (post hoc, or outputs already seen).
- **N**: not supported.
- **P**: pending.

## A. Results

| # | claim | status | evidence (file) | key numbers | limitation |
|---|---|---|---|---|---|
| 1 | Override composition (A_ovr) gives a much better generator than residual composition (A), at about +0.3% params | O (Study 2, seed 0) | `study2/REPORT_S2.md` §3.1, 3.6 | ILL 0.437 vs 0.867; COV / ceiling 0.76 vs 0.39; FVD 219 vs 394 | Bundle of 6 changes. **Replicated in S3-1 (row 2).** |
| 2 | A_ovr's advantage replicates with an independent tokenizer seed and generator seed (H3-0) | O (preregistered, supported) | `results/s3/analysis.json` (H3-0) | tok seed 1 / gen seed 41: ILL 0.436 vs 0.831 (diff 0.395, Holm CI [0.366, 0.424]); COV / ceiling 0.772 vs 0.461 (diff 0.311 [0.277, 0.345]); seed-luck rule not triggered. Also tok seed 0 / gen 40 and gen 41: ILL diff 0.406 / 0.419, COV diff 0.369 / 0.446. All tokenizer gates G1–G3 pass | dev2 only; confirm3 sealed; the 6-change bundle is still not isolated |
| 3 | Masking coarse codes narrows coverage and spread, with precision unchanged, in every working hierarchical arm | X (Study 2 post hoc) | REPORT_S2 §2.4 | A_ovr masked: COV −0.18, spread −0.29, precision +0.01 | Off-distribution masks |
| 4 | Coarse tokens determine **discrete events** (36-class bounce outcome; H3-1) | **N: validity floor** (not evidence against) | `results/s3/analysis.json`, STOP_REPORT_S3.md | valid-event rate 0.017 < 0.5 | Outcome classes are below generator precision |
| 5 | Coarse tokens determine **continuous future motion** (κ_T) | X for G-HIER s40; P (S3-A H3-T1, dev3t) | `results/s3/amend/s3a_check_GHIER_s40.json` (revision 2) | κ_T 0.36 [0.34, 0.39] (constant velocity) / 0.40 (legal graph); measured-only 0.38; separated subset (74 contexts) 0.39; diversity D_T 0.56 of law (rev. 1: 0.54); S-only change 2.8× R-only | Seen before the design; one seed; under-dispersed futures |
| 6 | The coarse draw does not act through errors in the deterministic part | X | same | coupled pre-contact change, S-only vs R-only: 7.86 vs 7.73 px² per frame | Locator weak under heavy digit overlap |
| 7 | The coarse draw also changes appearance | X | same | appearance between-S share 0.41 (rev. 2; rev. 1 0.42); coupled share 0.60 | Appearance features are position-sensitive |
| 8 | Hierarchy coordinates more than a learned non-hierarchical latent (G-LAT) | P (S3-A H3-T3) | — | — | Two seeds; dev3t |
| 9 | Hierarchy coordinates more than trained shared randomness (G-NOISE) | P (S3-A H3-T3) | — | — | Equal steps (G-NOISE-EC probably not run) |
| 10 | Hierarchy gives a more valid future (precision, COV; H3-2 / H3-3) | P | dev2 standard metrics | — | — |
| 11 | Finer levels compensate for incorrect early decisions | P / X (descriptives only) | Phase 3 rescue rate, masked family | G-HIER s40: 90% of prefixes have all completions invalid under the strict readout (uninformative at a 1.7% valid rate). Continuous descriptive: P(sibling legal \| one illegal) 0.25 vs marginal 0.57, so early errors are partly shared within an S draw | Strict validity is rare; the masked pattern is OOD in G-HIER |
| 12a | The shared S is identical across completions at the evaluation batch layout | S | `results/s3/amend/s_identity_precheck.json`; stored G-HIER s40 codes | 4,096 / 4,096 nested and 8,192 / 8,192 coupled groups; all 6 arms in the GPU precheck | Checked again on every dev3t output |
| 12 | The S3-0 technical gates hold (resume equivalence, readout G7, pathway G6) | S | `results/s3/resume_repro.json`, `readout_calibration.json` | G7 accuracy 0.952; G6 KL 1.21 | — |

## B. Limitations to state in the paper
1. **Synthetic, low-resolution domain:** two digits in 64×64, and the event law is known by construction. These are
   mechanism claims, not benchmark claims.
2. **Measurement:**
   - the strict event readout failed on generated samples;
   - the amended readout is continuous;
   - legality relies on ILL, precision and the strict readout;
   - the locator fails on low-contrast, noisy frames (validation: broad-class accuracy 0.23);
   - overlapping digits make position ill-defined.
3. **Post hoc design:** G-HIER s40 informed the amended measurement. The prospective evidence is G-HIER s41 and the
   comparators on fresh contexts.
4. **Seeds:** two generator seeds per arm; single-seed exploratory arms (G-MASK, G-FLAT, G-NAIVE) are probably not run
   within the budget.
5. **The A_ovr bundle is not isolated:** composition vs nested dropout vs per-level losses.
6. **Equal-step G-NOISE:** equal compute is not tested if G-NOISE-EC does not fit.
7. **Compute:** 12 GPU-hours per study, so effects are at small scale (5M-param tokenizers, a 240k-video generator).

## C. Claims we can currently make (draft wording)
- "In a controlled environment with known future laws, replacing residual with override composition in a multiscale
  discrete tokenizer markedly improves coarse-to-fine generation (Study 2, replicated at an independent tokenizer seed and generator seed in Study 3)."
- "A strict discrete-event readout, though validated on reconstructions, cannot resolve generated futures. We report
  this failure and replace it with a continuous trajectory measure validated on synthetic generators of known
  coordination."
- *Pending S3-A:* "the coarse draw of a hierarchical generator determines X% of the variance of future motion, compared
  with Y% for a learned latent and Z% for trained shared randomness."

# Results and analysis (draft for the ICML submission)

*Working draft, started 2026-12-28 during PPL-3. Every number comes from a committed result file, cited inline. Status codes are those of `RESULTS_CLAIMS.md`: **S** = preregistered rule, **O** = observation, **X** = exploratory, **N** = not supported. Sections marked [PPL-3] are completed from `study3/ppl3/REPORT_PPL3.md`.*

## R1. Override composition makes a multiscale discrete tokenizer usable for coarse-to-fine generation (O, replicated)

- **Change:** replacing residual composition (A) with full-latent override (A_ovr: learned fusion, nested dropout, per-level losses) in the 4-level tokenizer.
- **Cost and seed 0 result:** about +0.3% parameters. ILL fell from 0.867 to 0.437 and COV / ceiling rose from 0.39 to 0.76 (Study 2, seed 0; `study2/REPORT_S2.md` §3).
- **Replication (preregistered H3-0, `results/s3/analysis.json`):** with an independent tokenizer seed and generator seed, ILL diff 0.395 [0.366, 0.424] and COV diff 0.311 [0.277, 0.345].
- **Limitation:** the six changes in the A_ovr bundle are not isolated.

## R2. The coarse draw of a hierarchical generator coordinates future motion (S)

- **Measure:** κ_T, the share of the between-sample variance of future motion fixed by the shared coarse draw (dev3t; S3-A definition, prospective at seed 41).
- **G-HIER:** 0.378 [0.358, 0.398] (s40) and 0.332 [0.313, 0.351] (s41); D_T 0.58 / 0.52 (`results/s3/s3a_analysis.json`).
- **Against the learned non-hierarchical plan latent G-LAT:** inconclusive (+0.122 at s40, +0.000 at s41).
- **Against trained shared randomness (G-NOISE):** uninformative, because of a training defect (`RESULTS_CLAIMS.md` row 9).

## R3. Coordinating a future is not generating a lawful one; the learned plan's deficit is its prior (X, prospective follow-up rules)

- **The gap:** G-LAT coordinates motion about as much as coarse codes at s41, yet its PRIOR precision is 0.17 / 0.19 vs 0.53 for G-HIER.
- **F1 latent swap (`results/s3/followup/f1_analysis.json`):**
  - with the posterior plan of the true future (ORACLE), precision equals G-HIER's (0.532 / 0.525);
  - with another context's plan (SHUF) it is 0.150 / 0.149;
  - realization order and commitment schedule have no effect (all within ±0.03).
- **F2 diagnosis (`study3/f2/REPORT_F2.md`):**
  - G-LAT's prior barely conditions on the context: the conditioning gap is 1–3% of the valid plans' (r_ctx 0.010 / 0.027);
  - plans of other valid futures realize as well as the true one (VALID 0.49 / 0.50);
  - dependency-aware sequential plan sampling gains nothing at 3× the calls.
- **PPL-2 Stage I (S):** a dedicated prior trained on the frozen G-LAT codes does not recover the gap (gap recovery 0.10 / 0.03 against ≥ 0.5 required).
- **Reading:** the representation G-LAT learned is hard to predict from the context with the priors tried. Better plan sampling or a separate prior network does not fix it.

## R4. A stochastic categorical plan posterior makes the learned plan sampleable (X); the rate objective does not (N)

PPL-2 (`study3/ppl2/REPORT_PPL2.md`; prospective protocol; both seeds; dev2 / dev3t):

- **Change:** G-LAT's deterministic VQ posterior replaced by a categorical posterior over the same codebook, with q = 0.99 softmax(κ cos) + 0.01/V and a straight-through sample. Prior rows see hard codes, and the prior is fitted to sg(q).
  - PRIOR precision rises from 0.22 / 0.21 (G-LAT-40, the matched recipe) to 0.44 / 0.42 (C0): +0.22 [0.20, 0.25] / +0.20 [0.18, 0.23].
  - Reference gap closure is 0.75 / 0.67.
  - ORACLE precision rises to 0.64. Validity and diversity are kept: no collapse or information-discard flag, and coverage nearly doubles.
- **Context use:** the prior uses the context. r_ctx is 0.50–0.71 for the categorical arms vs ≤ 0.04 for every VQ-posterior arm. Phase 1.3 of PPL-3 shows that much of this ratio comes from the changed reference distribution (§R6).
- **Rate objective (factor A, β\* = 0.1):** no effect on precision (−0.009 / +0.005; P1 not found). It lowers the rate by making the posterior noisier, not by making it more context-predictable.
- **Nested dropout (factor B):** +0.045 / +0.040 precision, Holm-significant at both seeds but below the prespecified 0.05 margin. Identity failure rises (+0.09 / +0.03).
- **Baselines:** CAB is non-inferior to G-FLAT in coverage (P4), but is 0.04 below G-FLAT and 0.06–0.07 below G-HIER in precision.
- **What PPL-2 did not isolate:** "posterior type" bundles stochastic codes, the blocked prior-fitting gradient into the encoder, and the soft prior target. PPL-3 Phase 2 separates the gradient pathway [PPL-3].

## R5. What nested dropout's ordering does and does not show (corrected; PPL-3 Phase 1.2 and Phase 4) [PPL-3]

PPL-2 stated that "the first slot carries most of the plan's effect". PPL-3 qualifies this:
- With PRIOR plans, one slot drawn in slot order is no better than one drawn in random order (CAB 0.431 vs 0.428 at s40, 0.398 vs 0.375 at s41; both CIs include 0).
- The B-vs-non-B first-m ORACLE comparison is not in distribution for both arms, because non-B realizers never saw truncated plans.

The separation into context alone, robustness to missing tokens, redundancy across slots and ordered content is in [PPL-3].

## R6. Gradient pathway isolation [PPL-3]

## R7. Compact planning [PPL-3]

## R8. What is established, what is exploratory, what is new [PPL-3]

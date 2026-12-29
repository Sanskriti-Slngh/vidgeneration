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

## R5. What nested dropout's ordering does and does not show (corrected; PPL-3 Phase 1.2) (X)

PPL-2 stated that "the first slot carries most of the plan's effect". PPL-3 separates four things (`study3/ppl2/REPORT_PPL2.md` §9 E2; `results/s3/ppl2/p2_analysis.json`):
- **Robustness to missing tokens:** a single *random* slot of a B-arm plan still gives 0.24–0.47 nats of realization-CE gain. Random subsets were never seen in B training, so this is out of distribution.
- **Redundancy:**
  - in the B arms, one random slot recovers 26–53% of the full-plan CE gain, vs 26% in C0;
  - the B arms' full plan carries less in total (0.87–0.99 vs 1.57–1.84 nats);
  - the redundancy index is 0.80–0.91 in every arm.
- **Ordered content:**
  - first − random at m = 1 is 0.12–0.23 nats in the B arms vs ≈ 0 in C0;
  - in precision it is significant under ORACLE in 3 of 4 B arm × seed cases;
  - under PRIOR it is not significant at m = 1 at either seed (CAB 0.431 vs 0.428 at s40, 0.398 vs 0.375 at s41), and is significant at m = 2 only at s41.
- **Context alone (0 visible tokens):** not measured (PPL-3 Phase 4 not run).
- **Distribution:** the B-vs-non-B first-m comparison is not in distribution for the non-B arms, whose realizers never saw truncated plans.

**Reading:** nested dropout concentrates a smaller plan into few, partly redundant slots, with some genuine ordering visible under the posterior plan. The first PRIOR slot is not demonstrably special.

## R6. The gradient pathway: harmful for a VQ plan, not the source of the categorical gain (S for the contrasts; X for the decomposition) [PPL-3]

**Design** (`study3/ppl3/PROTOCOL_PPL3.md`, preregistered; `results/s3/ppl3/p3_analysis.json`):
- two new arms at seeds 40 and 41, each matched to an existing arm;
- within each pair only the gradient of the prior-fitting loss through prior rows' visible plan tokens changes;
- forward values identical, tested bitwise; targets detached; generator gradients unchanged.

**VQ family** (LAT40SG, blocked, vs G-LAT-40, open):
- precision +0.090 [0.066, 0.113] / +0.102 [0.078, 0.125];
- COV / ceiling +0.16 / +0.20;
- identity failure −0.15 / −0.18;
- the prior's direct context dependence (KL per hidden token, no plan visible) ×3.7–4.0;
- the posterior plan's information about the future doubles (posterior gain 2.0 → 4.1–4.3 nats; ORACLE precision 0.46 → 0.67–0.69).

**Categorical family** (C0, blocked, vs C0ST, open):
- precision and COV unchanged: L status, CIs inside ±0.05 at both seeds;
- opening still raises identity failure (+0.11 / +0.10), weakens the posterior plan (ORACLE −0.10 / −0.12; posterior gain 3.3 → 1.7–2.1), and removes the prior's context dependence once 8 plan tokens are visible (KL 0.57 / 0.42 → 0.05 / 0.03).

**Interaction:** substantial at both seeds (precision −0.086 / −0.117). The preregistered decision is branch 3: report the interaction, no universal claim.

**Shortcut:** in both families, the open path teaches the prior to predict plan tokens from other plan tokens rather than from the context:
- CE drop from 0 to 1 visible token larger by 2.45–2.71 nats (VQ) and 0.53–0.61 nats (categorical);
- context KL at m = 8 lower by 0.39–0.60.

Only for the VQ plan does this cost sampled-plan quality.

**Decomposition of PPL-2's 0.20–0.22 gain:**
- measured from the VQ side, the path accounts for 41% / 50%;
- measured from the categorical side, 2% / −8%;
- with the path blocked in both families, the categorical arm still leads by 0.13 / 0.10.

The remainder lies in the other bundled differences: code sampling vs argmin, the straight-through form, codebook update timing, the learned temperature, and the soft vs hard prior target (audit, `PROTOCOL_PPL3.md` §2.2). One candidate:
- the VQ posterior's plans have strong inter-slot dependencies (dependency gain D 1.0–1.4), the categorical posterior's have none (≈ 0);
- a slot-factorized prior cannot represent such dependencies from the context.

This is exploratory.

## R7. Compact planning [PPL-3: not run]

The Phase 4 diagnostic was preregistered and implemented but not run within the 8 GPU-hour budget:
- 0 / 1 / 2 / 4 / 8 / 20 visible tokens;
- first-m vs random-m;
- same vs shuffled-context plans;
- G-FLAT at matched generator calls;
- the 1-slot plan's coordination.

**What is known:**
- **Call accounting** (`results/s3/ppl3/cost.json`):
  - a PRIOR plan of m slots costs 4 / 5 / 6 / 6 / 7 / 8 generator calls for m = 0 / 1 / 2 / 4 / 8 / 20;
  - G-FLAT at n calls costs n;
  - plan-arm calls run 680 tokens vs 660, so +3.8% FLOPs at matched calls.
- **No efficiency or control claim is made.** Fewer plan tokens alone is not an efficiency claim, and the matched-call comparison was not run.
- **Compute to complete:** ≈ 3–4.5 union GPU-hours (`REPORT_PPL3.md` §6).

## R9. Code selection × prior target on the blocked VQ plan (S for SS's simple effect; levels A/B/C not met) [PPL-4]

Source: `study3/ppl4/REPORT_PPL4.md`, `results/s3/ppl4/p4_analysis.json` (preregistered: `PROTOCOL_PPL4.md`).
- **Design:** 2 × 2 on LAT40SG (= AH). Code selection: argmin vs a keyed sample from q, κ = 18.6. Prior target: hard vs soft sg(q). Seeds 40 and 41; everything else matched.
- **Combination:** sampled selection with a soft target (SS) raises PRIOR precision by +0.125 [0.099, 0.152] / +0.073 [0.048, 0.099]. COV rises by +0.055 / +0.053 (both S+), and identity failure falls by 0.07 / 0.04. This recovers 95% / 73% of the gap R = C0 − AH.
- **Single factors:**
  - Both main effects are positive and Holm-significant at both seeds: selection +0.070 / +0.047, target +0.056 / +0.027.
  - Neither reaches the 0.05 margin at seed 41, so both have status U. Alone, AS is L and SH is U.
  - **Level A is not met**, so R stays formally unresolved at the preregistered magnitude. Nothing is attributed to the STE or the codebook timing.
- **Level B (not met):** SS fails only ORACLE non-inferiority at seed 41 (−0.037 [−0.058, −0.015]; s40 −0.000). SH loses ORACLE at both seeds.
- **Level C (not met):** SS is 0.08–0.14 below G-FLAT and G-HIER in precision, 0.05–0.11 below in COV, and 0.09–0.16 worse in identity. No superiority claim is made.
- **Exploratory:**
  - SS reaches C0's sampled precision (−0.006 [−0.033, 0.020] / −0.027 [−0.052, −0.001]) while keeping ORACLE 0.672 / 0.649 (C0 0.642 / 0.639).
  - Under sampling, the plan's information sits in code neighborhoods, not exact codes: the VALID hit rate is 0.07–0.08.
  - With a hard target, sampling weakens the prior's context use (KL m0 1.27 / 1.13 vs 1.80 / 1.87); the soft target restores it.
  - The within-model gap of SS (0.24 / 0.26) leaves the prior as the bottleneck.

## R8. What is established, what is exploratory, what is new, what needs more evidence

*(Update 2026-12-29: PPL-4 results are in R9. The "recommended next experiment" below was run as PPL-4.)*

**Established** (preregistered rules, two seeds, dev pools):
- override composition makes a multiscale tokenizer usable for coarse-to-fine generation (R1);
- a hierarchical generator's coarse draw coordinates future motion (R2);
- a dedicated prior and a rate objective do not fix G-LAT's prior (R3, R4);
- the VQ plan's straight-through prior-fitting path is harmful, the categorical plan is robust to it for precision and coverage, and the effect is family-dependent (R6).

**Exploratory:**
- the categorical posterior's gain over G-LAT (R4; secondary contrast of a prospective protocol);
- the decomposition of that gain and the shortcut account (R6);
- the nested-dropout ordering findings (R5);
- the inter-slot dependency hypothesis for the remaining gap (R6).

**New architectural contribution** (candidate, needs the confirmation pool): a learned plan latent becomes sampleable when the prior is not allowed to shape the plan encoder through visible plan tokens, and when the plan is a stochastic categorical code. The two help in different ways: the first doubles the plan's information in a VQ latent, the second makes the plan predictable from the context. The best sampled plans so far are categorical (PRIOR 0.42–0.44). The most informative plans are the blocked-path VQ plans (ORACLE 0.67–0.69), above every baseline's sampled quality.

**Needs more evidence:**
- any claim that the learned plan beats a no-plan generator (it does not yet: 0.04–0.07 below G-FLAT / G-HIER in precision);
- any compact-planning, allocation or efficiency claim (R7);
- what causes the remaining 0.10–0.13 between the families (PPL-4: sampled selection with a soft target recovers 73–95% of it; single factors are below the margin at one seed; see R9);
- confirm3 (sealed) for whatever is claimed in the paper;
- the long-term goal (learned hierarchical representations that allocate computation and reconsider earlier decisions) is **not** established by nested dropout's ordering.

**Recommended single next architecture experiment (quality; not implemented, needs approval):**
- **Starting point:** the blocked-path VQ plan, which keeps the most informative representation (ORACLE 0.67–0.69). The question is which part of the categorical recipe makes a plan sampleable.
- **Design:** a 2 × 2 on LAT40SG's recipe at seeds 40 and 41:
  - (a) code selection: argmin vs a sample from softmax(κ cos);
  - (b) prior target: hard id vs soft sg(q).
  - The (argmin, hard) cell exists (LAT40SG); three new arms × 2 seeds.
- **Primary outcome:** PRIOR precision, with ORACLE precision and the within-model gap as the representation check.
- **Success:** a cell with PRIOR ≥ C0's at both seeds and ORACLE ≥ 0.6. That would combine the two families' strengths, and is the only route seen so far to a learned plan that could exceed G-FLAT's 0.50–0.52.
- ~~**Falsification:** if neither factor closes the residual, the cause is the straight-through form or the codebook timing, which this design leaves fixed.~~ **Erratum (2026-12-28, PPL-4 approval):** that inference is not licensed. If neither factor explains the residual, it stays **unresolved**. It is not attributed to the straight-through form or the codebook timing, which PPL-4 does not vary (`study3/ppl4/PROTOCOL_PPL4.md` §1, §4.2).
- **Success criterion as approved and preregistered for PPL-4:** three levels: A mechanistic, B representation, C architectural vs G-FLAT and G-HIER (`PROTOCOL_PPL4.md` §4.2). "PRIOR ≥ C0 and ORACLE ≥ 0.6" alone is insufficient and is reported, never counted as Level C.
- **Cost:** ≈ 6 union GPU-hours (6 trainings at 0.9–1.0 h concurrent-equivalent + primary evaluations).
- **Why it comes before efficiency:** until the PRIOR − ORACLE gap closes, a compact or revisable plan would allocate computation over a plan the prior cannot sample well.

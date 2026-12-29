# Shortest defensible route to the architecture experiment and the ICML submission (proposal, 2026-12-26; updated 2026-12-27 after Study 3)

Deadlines: internal abstract January 12; official abstract January 14; full paper January 22.

| step | dates | GPU (union h) | needs approval? |
|---|---|---|---|
| 1. S3-1 replication: A_ovr vs A at tokenizer seed 1 | Dec 26 (**done 21:14; replicated**) | 1.86 used (ledger 4.91 of 12) | no (approved) |
| 2. Review of amendment S3-A | Dec 26 (**approved**) | — | done |
| 3. S3-2 under S3-A: G-HIER / G-LAT / G-NOISE at 2 seeds on fresh dev3t contexts; dev2 standard metrics; exploratory arms; follow-up F1 | Dec 26–27 (**done**; ledger 11.53 of 12) | used | done |
| 4. Study 3 final report | Dec 27 (**done**: `study3/REPORT_S3.md`) | — | — |
| 4b. Follow-up F2 (training-free; 1 GPU-h separately authorized): plan sampling, conditional plan diagnostic, realization probe, audit, grad-flow tests | Dec 27 (**done**: `study3/f2/REPORT_F2.md`; 0.60 h) | used | done |
| 5. Architecture experiment: **PPL-2** (**done Dec 28**: `study3/ppl2/REPORT_PPL2.md`) (`study3/ARCHITECTURE_NEXT.md` revision 2: dedicated-prior Stage I + 2 × 2 {rate, nested dropout} with a G-LAT-40% baseline and G-FLAT s41) | Dec 28 – Jan 6 | about 13–15 | **yes: a new tier** |
| 6. One confirm3 opening for the final claims (the architecture, plus the best Study 3 claims) | Jan 3 | about 2 | **yes** |
| 7. Writing, figures, internal review | Jan 3–11 | — | — |
| 8. Abstract (Jan 12 internal, Jan 14 official); paper (Jan 22) | | | |

## Update 2026-12-29 (afternoon): PPL-4 done (`study3/ppl4/REPORT_PPL4.md`; 8.947 of 10.5 GPU-h, cap raised by approval)

- **SS (sample + soft) S+:** PRIOR +0.125 / +0.073, COV +0.055 / +0.053; 73–95% of the gap to C0.
- **Levels:** A not met (single-factor main effects U), B not met (ORACLE −0.037 at s41), C not met (SS 0.08–0.14 below G-FLAT / G-HIER).
- **Not started:** confirm3 sealed; no new training; compact planning deferred. Next-step recommendation in the hand-off message; awaiting approval.

## Update 2026-12-29: PPL-4 approved and preregistered (`study3/ppl4/PROTOCOL_PPL4.md`; new cap 8 GPU-h, target ~6)

- **Design:** code selection (argmin vs sample) × prior target (hard vs soft sg(q)) on the blocked-path VQ plan.
  - LAT40SG is reused as the AH cell; it was verified bitwise and in production (`results/s3/ppl4/tests_p4.json`).
  - Three new cells × seeds 40 and 41.
- **Levels:** A mechanistic, B representation, C architectural vs G-FLAT and G-HIER.
- **Deferred:** compact planning. confirm3 stays sealed.

## Update 2026-12-28 (late): PPL-3 done (`study3/ppl3/REPORT_PPL3.md`; 7.96 of 8 GPU-h)

**Phase 2 (both seeds, preregistered): branch 3, family-dependent.**
- Blocking the prior-fitting straight-through path helps the VQ plan (precision +0.09 / +0.10, COV +0.16 / +0.20, plan information doubled).
- The categorical plan is unaffected in precision and COV (L), although it develops the same visible-token shortcut.
- With the path blocked in both families, the categorical arm still leads by 0.10–0.13.

**Phase 1:** errata in REPORT_PPL2 §9:
- 8 generator calls for G-FLAT and for the plan arms;
- the first-slot statement qualified;
- "in distribution" corrected;
- r_ctx broken into numerator and denominator.

**Phase 4:** not run (budget); ≈ 3–4.5 GPU-h to complete.

**Next (each needs approval):**
- (a) the ONE recommended architecture experiment: a 2 × 2 on the blocked-path VQ plan, code selection (argmin vs sampled) × prior target (hard vs soft), both seeds, ≈ 6 GPU-h (`paper/RESULTS_DRAFT.md` §R8);
- (b) optionally, completing PPL-3 Phase 4 (≈ 3–4.5 GPU-h);
- (c) then the confirm3 opening (step 6) for the claims that survive.

**Deadline check:** internal abstract January 12. At about 1 day of calendar time per 6 GPU-h under light contention, (a) and (c) fit before January 6 if approved by December 30.

## Update 2026-12-28: PPL-2 done (`study3/ppl2/REPORT_PPL2.md`; 12.77 of 15 GPU-h)
**Results:**
- **Stage I:** the dedicated prior does not recover the gap.
- **Stage II:**
  - The categorical posterior lifts PRIOR precision from 0.17 / 0.19 to 0.44–0.49, with r_ctx 0.5–0.7 (PPL-3 E3: mostly from the smaller reference gap; the absolute conditioning gap is 2.2–4.5 × larger). It is the cause; the rate objective has no effect (P1 not found).
  - Nested dropout gives +0.04 (below the 0.05 finding margin) and ~~a coarse-to-fine first slot~~ single slots that carry a large share of a smaller plan; the first-slot advantage is clear only under ORACLE (PPL-3 E2).
  - CAB is non-inferior to G-FLAT in coverage only; it stays 0.04–0.07 below G-FLAT and G-HIER in precision.

**Next (needs approval):** a 2-arm decomposition of "posterior type" at both seeds:
- G-LAT with the straight-through path of the prior CE blocked;
- the categorical posterior with that path opened.

After that, the confirm3 opening (step 6) for the claims that survive.

## Update 2026-12-27 (evening): PPL revised to PPL-2 after F2
F2 rejected dependency-aware plan sampling (no gain at 3x calls) and found that G-LAT's prior barely conditions on the
observed frames while valid posterior plans work. Revision 2 replaces the CE predictability term with a KL-balanced
rate on a categorical posterior, adds the G-LAT-40% recipe baseline, a full 2 x 2, G-FLAT as the no-plan baseline and a
dedicated-prior Stage I. Revision 1 is kept as `study3/ARCHITECTURE_NEXT_r1.md`.

## Update 2026-12-27: the architecture experiment is now PPL
Study 3 and F1 showed that a learned plan latent coordinates as well as coarse codes and that its quality gap is prior
holes, while realization order has no effect. DRP's motivation (a decision / realization factorization over *visual*
coarse codes) is therefore superseded by the Predictable Plan Latent (`study3/ARCHITECTURE_NEXT.md`): a training-free
step 0, a two-stage-prior fallback, then PPL with two ablations at two seeds. The DRP plan below is kept for the record.

## Minimal architecture experiment (scaled down from ARCHITECTURE.md §6; superseded, kept for the record)
**Arms:**
- **DRP** (gated fusion + decision / realization factorization loss + sequential decision sampling): 2 seeds.
- **A_ovr baseline:** seeds already trained (Study 2 s40; S3-1 A_ovr_s1 / GHIER_s41). No new training.
- **One ablation, chosen by the step-3 result:**
  - if hierarchy coordinates better than both comparators: DRP without L_fact (A_ovr + gated fusion);
  - if G-NOISE matches: a DRP decision set made of trained noise instead of codes.

**Measures:**
- dev2 standard metrics (ILL, COV / ceiling, precision, DET);
- κ_T on dev3t;
- sampling cost (passes, wall time per video);
- Question 4 descriptives.

**Decision rule** (preregistered before training): DRP − A_ovr, Holm over {ILL, COV / ceiling, κ_T}, MES as Study 3,
min over seeds. Then the same claim once on confirm3.

**Cost:**
- 2 × (tokenizer about 2.0 h + generator about 1.9 h) for DRP;
- about 3.9 h for the ablation;
- about 1 h per evaluation × 3;
- total about 15 h of jobs, about 16–20 union h including retries; about 1.5–2 days of wall time with 3 jobs at once.

## Fallback (if the architecture is not approved or does not beat A_ovr)
Submit an **analysis paper**:
1. override vs residual composition in multiscale discrete video tokenizers (Study 2 plus the S3-1 replication);
2. how much of the future the coarse draw determines, against a learned latent and trained shared randomness (S3-A);
3. a measurement contribution: why strict event readouts fail on generated video, and a validated continuous
   alternative.

DRP then appears as a proposed design with its predicted signatures, not as a result.

## Risks to the schedule
- The VM's native crashes (CPU jobs now work around them).
- One GPU shared with other users' jobs.
- If S3-A is not approved by Dec 27, step 3 slips day for day.
- The architecture tier is the critical path for a method paper. Without it by about Jan 2, the fallback is the
  defensible choice.

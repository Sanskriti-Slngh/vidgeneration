# Shortest defensible route to the architecture experiment and the ICML submission (proposal, 2026-12-26)

Deadlines: internal abstract January 12; official abstract January 14; full paper January 22.

| step | dates | GPU (union h) | needs approval? |
|---|---|---|---|
| 1. S3-1 replication: A_ovr vs A at tokenizer seed 1 | Dec 26 (**done 21:14; replicated**) | 1.86 used (ledger 4.91 of 12) | no (approved) |
| 2. Review of amendment S3-A | Dec 27 | — | **yes** |
| 3. S3-2 under S3-A: G-HIER / G-LAT / G-NOISE at 2 seeds on fresh dev3t contexts; dev2 standard metrics | Dec 27–28 | about 5–5.9 (the rest of the 12 h cap) | approved tier; the S3-A rules need approval |
| 4. Study 3 final report (the six questions) | Dec 28 | — | — |
| 5. Architecture experiment, minimal version (below) | Dec 29 – Jan 2 | about 16–20 | **yes: a new tier** |
| 6. One confirm3 opening for the final claims (the architecture, plus the best Study 3 claims) | Jan 3 | about 2 | **yes** |
| 7. Writing, figures, internal review | Jan 3–11 | — | — |
| 8. Abstract (Jan 12 internal, Jan 14 official); paper (Jan 22) | | | |

## Minimal architecture experiment (scaled down from ARCHITECTURE.md §6)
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

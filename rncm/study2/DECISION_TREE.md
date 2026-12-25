# Study 2 decision tree

> **Amendment 1 (2026-12-25).** For this 12 GPU-h stage the tree is replaced by prereg/S2.md §2 (priority order) and the
> mechanical rules of §3.5 (H-A…H-D; IGNORE / USE-AND-COMPENSATE / USE-NO-COMPENSATE), §4.3 (H1–H6, H3b, REF gate) and
> §5.1 (H9). Branch consequences below remain the plan for a *later* study; nothing in this stage launches S2-2C, S2-4,
> S2-5 or later stages. The stage ends with the report; no further study is started.

Each node runs only when its dependencies are met. Hypothesis IDs refer to HYPOTHESES.md and stage names to EXPERIMENT_ROADMAP.md. Unrelated branches keep running after one branch fails: a negative result in T4 (revision) does not stop T1, T2 or T3. Every branch distinguishes four outcomes:

| class | meaning | what it does to the branch |
|---|---|---|
| **TF** | technical failure | retry once after a fix, then record it; it is not evidence |
| **NEG** | evidence against | the branch closes, or is reduced in scope |
| **POW** | inconclusive from insufficient power | add pipelines if the plan allows; otherwise report as inconclusive |
| **POS** | support | continue the branch |

```
S2-0  sanity: metrics on degraded video, profiling, pools, code reproduction, simulator v2 build
 ├─ TF: fix, re-test; if a metric is invalid where generators operate → reviewer decision before S2-2
 └─ pass ─┬───────────────────────────────┬────────────────────────────┬─────────────────────────────┐
          ▼                               ▼                            ▼                             ▼
   S2-1 checkpoint tests           S2-3a natural errors          S2-3b decoder adaptation       S2-2 attribution screen
   (revision pair, CI_fine,        at scale (H6)                 M1 (H7, screen)                (H1–H4 screens, seed variance)
    repair curve, best-of-N,
    depth oracle)
```

## Branch T4: upward revision (S2-1, then S2-5)

**H9.** The controlled feedback-vs-blind pair, together with CI_fine on wrong coarse codes.

- **POS** (feedback beats blind by the MES, or CI_fine > 0 on wrong codes)
  - Plan 72: train a critic.
    - AUROC ≥ 0.7 → run S2-5 (outcome-trained revision).
    - AUROC < 0.7 → close the branch (NEG for learned revision); reallocate the 4 h to S2-6.
  - Plan 12 / 36: record, and defer to plan 72.
- **NEG** (equivalent in all variants, and CI_fine ≤ 0)
  - Close upward revision for Study 2. Report H-R′ as "not supported in a controlled test, with the theoretical reason" (no parallel-factorization headroom; ARCHITECTURE.md §4.1).
- **POW**
  - Report as inconclusive. Do not escalate: revision has the lowest prior.

**H10.** The depth oracle against its best-of-N noise control.

- **NEG** (expected): adaptive depth is not built in Study 2.
- **POS**: re-test in simulator v2 (S2-6). Build a controller only in a later study.

## Branch T2 premise: error tolerance (S2-3a, plus the S2-1 repair curve)

**H6** (natural errors accumulate in A, not in B) and the repair curve (B flatter than A).

- **POS** → the C1 premise holds. S2-4 uses the ρ range from the repair curve.
- **NEG** (F7 does not replicate at n ≥ 512, or the repair curves are equal)
  - The C1 premise is weak. Run S2-4 only in plan 72, and only if the attribution's H1 is POS.
  - Prioritize C2 (T3) and the attribution (T1) as the contribution.

## Branch T3: decoder adaptation (S2-3b, then S2-8)

**H7.** M1-set against the clean, rand, nbr, paired and unpaired controls.

- **POS**
  - Plan 36: apply M1-set to the confirmed T1 arms (cheap).
  - Plan 72: run S2-8, i.e. M3 plus the decoder-swap test.
    - The gain survives the decoder swap → C2 is *representational*: a contribution.
    - The gain vanishes → C2 is a decoder method: a domain-specific improvement over RobusTok / SAD, a secondary contribution.
- **NEG** against M1-paired or M1-clean
  - C2 is dropped as a contribution. Keep the best decoder as a practical component only if it is POS against clean.
- **TF** (snapping or collapse guards fail)
  - Retry once with λ = 0.5 and a stronger anchor, then record.

## Branch T1: attribution (S2-2, then S2-2C)

Four screens, each with its own consequence:

| screen | POS | NEG |
|---|---|---|
| **H2**: A_T closes ≥ 50% of the A → B gap | the strong residual baseline is **A_T**; every later B comparison is against A_T | the baseline is A_ovr or A, whichever is stronger |
| **H4**: context encoder | — | a swap moves more than half the gap: all later generators use a shared context encoder, and the S2-2 numbers are re-read with this caveat |
| **H1**: 2×2 composition × aggregation | composition dominates → **C1 is the central direction**; S2-2C confirms B vs B_res and B vs the strongest residual baseline | aggregation dominates → the contribution is "learned queries" (VideoFlexTok territory); C1 is weakened; S2-2C confirms B vs B_flat and B vs A_T, and C2 / T3 is prioritized |
| **H3**: B_flat | hierarchy matters → keep it | B_flat equals B at the full budget → the hierarchy claim is dropped for full-budget generation; levels are kept only if the 84-token prefix matters |

**Neither H1 nor H2 POS** (B's gain is unexplained by the single differences): run the remaining single-difference arms (A_att, B_noND, B_euc, B_flex) in plan 36 *instead of* S2-4. This means attributing before building on the gain.

**S2-2C** (plan 36+): principal H1 / H3 with 3 pipelines; confirm2 is opened once.
- POS → the representation for S2-4C and S2-6 is fixed.
- NEG or POW → report. In plan 72, add 2 pipelines to the decisive comparison before anything else.

## Branch T2: repair (S2-4, then S2-4C)

**H8.** B+repair against the compute control and against A+BSC.

- **POS** → S2-4C (plan 72): 3 pipelines, plus repair on the override arm from S2-2C. **C1 becomes the paper's central claim.**
- **NEG** (B+repair equals the compute control)
  - C1 reduces to an *analysis* contribution (H1 / H6: override hierarchies tolerate errors without needing repair training).
  - S2-4C is replaced by additional T1 pipelines.
- **"A+BSC repairs as well as B+repair"**
  - Override is not needed for repair. C1 as stated is NEG.
  - Report the finding: published BSC-style repair suffices.

## Branch T6: generalization and long training (S2-6, S2-7; plan 72)

**H11** in simulator v2, run with the best representation from T1 and the best mechanism from T2 / T3.

- **POS** → prepare the BAIR proposal (needs a dataset approval) and the scaling evidence list (ARCHITECTURE.md §6.3). Do not run it.
- **NEG** → scope the claim to non-interacting two-object dynamics. Do not scale.

**H12** (long training).

- **NEG** (the gap closes) → change the claim to sample efficiency everywhere.

## Stop and ask the reviewer when

- the plan cap is reached;
- a stage's technical gate fails twice;
- a result would need a threshold or hypothesis change;
- an unexpected pool access is detected;
- an architectural pivot not listed in this tree becomes necessary.

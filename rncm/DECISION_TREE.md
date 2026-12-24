# R-NCM v3: decision tree

**Labels:**
- **[auto]:** the branch was fixed in advance, so the chain continues without asking.
- **[USER]:** I stop and report. This covers pivots, criterion changes, budget increases, downloads, and anything not foreseen here.

**Changes from v2.**
- No single mechanism gates the research line. The objective is generation quality through a learned hierarchical representation. The mechanisms M1–M7 (ARCHITECTURE.md §B1) are scored side by side, and a negative result on one (for example, a flat decoding-step curve, M1) closes only that mechanism.
- An inconclusive result never triggers abandonment (EXPERIMENT_ROADMAP.md §0.4).

```
AP0  user approves E0 + study 1 (cap 16 GPU-h)                                            [USER]
 |
E0 technical gate + profiling
 ├─ check fails ───────────────> fix the bug, repeat, log it                              [auto]
 │      └─ same check fails twice, or a design-level problem ─> report                    [USER]
 ├─ measured study-1 projection ≤ 16 h ─> run as planned (+A0 if it still fits)          [auto]
 ├─ projection > 16 h ─> scale budgets by f = 15/projection (f ≥ 0.6)                     [auto]
 └─ f < 0.6 needed ─> report with options (fewer arms, smaller budgets, more GPU-h)       [USER]
 |
S1a tokenizers A, B, C, D + diagnostics + probes
 ├─ C technically degenerate (>50% of held-out pairs) ─> D-TECH: report; FB2 (top-k)
 │      is a new exploratory run and needs approval                                      [USER]
 ├─ C collapse flag (one token set absorbs both digits' events) ─> continue, reported
 │      as a finding (concentrated but not event-specific)                               [auto]
 ├─ D indistinguishable from C at tokenizer level ─> skip D's generator, reported        [auto]
 └─ otherwise ─> S1b with generators on A, B, C, D                                       [auto]
 |
S1b generators + evaluation (forward s=1,2,4; f2c / blind / rand; CI; edits; M3; M4)
 |
AP1  study-1 report. Every outcome stops here, because the next step is a new budget     [USER]
     The report gives, per mechanism M1–M7, promoted / not prioritized / harmful-flag,
     and recommends one of the branches below:
 |
 ├─ C promoted vs both B and D, with the mechanism signature (lower R_1 or TC_1)
 │      ─> recommend S2: confirm C (and the runner-up) × 3 seeds + NCM-forward/MaskGIT baselines
 ├─ C ≈ D, both > B ─> pairing helps, single-event coupling does not.
 │      Recommend S2 on D vs B (a data/regularization finding), and say H-EF is not supported
 ├─ B ≈ C ≈ D > A ─> a learned coarse plan beats residual tokens (RMDM-like effect in video).
 │      Recommend S2 on B vs A; intervention training is not prioritized
 ├─ no arm promoted on the primary endpoint, but some mechanism moves
 │      (e.g. C lower residual entropy, more local edits, or better held-out pairs)
 │      ─> recommend a targeted confirmation of that mechanism only (M2, M4 or M7), not abandonment
 ├─ f2c > blind with corrective information > 0 ─> recommend S2-rev (revision as a contribution)
 ├─ f2c ≈ blind ─> model-internal upward correction not supported here.
 │      Revision stays as regeneration; GAZER-style external critics are noted as prior work
 ├─ AO harms forward CE vs A0 ─> recommend FB1 (70% forward patterns) before any S2
 └─ everything inconclusive (wide intervals) ─> recommend more contexts or seeds on the
        two most informative comparisons, not abandonment
 |
S2 confirmation (CONFIRMATORY; §0.4 outcome classes) ─> AP2                               [USER]
 |
S3 interacting objects ─> AP3 (and approval of BAIR/CLEVRER downloads)                   [USER]
 |
S4 real video ─> paper decision                                                           [USER]
```

## When a mechanism, or the line, is closed

**A mechanism is closed only by a confirmatory "practically equivalent" or "harmful" result** (S2 or later) on its own measurements. Study 1 alone never closes one.

**The architecture claim (H-EF) is abandoned** only if all three hold:
- (a) S2 finds C practically equivalent to D, or harmful, on the primary endpoint;
- (b) C's mechanism signature (R_1 / TC_1) is equivalent to D's;
- (c) S3 (interactions, where single-event structure should matter most) does not reverse (a).

**What would remain if it is abandoned:**
- the learned-plan result (B vs A), if supported;
- the validated validity-aware evaluation protocol;
- the negative results.

## Pivot candidates (brought to the user, never started automatically)

| candidate | when |
|---|---|
| **P1** Continuous tokens: flow matching over Q tokens, keeping the event objective | the discrete arms are dominated on every mechanism |
| **P2** Identity-anchored concepts (C-JEPA's first-frame anchor as a generator input) | IDN dominates the failures in every arm |
| **P3** An external-critic revision study (GAZER-like) with simulator legality as the critic | f2c ≈ blind, but legality-guided regeneration looks useful. Labelled as an application of known ideas |
| **P4** Evaluation paper: validity-aware coverage, legality minimax and coupled locality | the architecture claims fail but the metrics prove useful |

## What never happens automatically

- Changing a preregistered criterion, MES, margin, threshold or metric definition. The exception is re-calibrating metric thresholds on the `metric_cal` pool during E0, which is logged.
- Re-running a failed confirmatory test with changes.
- More seeds, larger models or longer budgets than approved.
- Opening the final pool outside `open_final` with a decision-record commit.
- Any download, paid API or cluster job.
- Stopping or touching any process I did not start.

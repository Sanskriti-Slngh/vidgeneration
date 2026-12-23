# R-NCM v2: decision tree

Each node has two labels:
- **[auto]**: the chain continues without asking, because the branch was fixed in advance.
- **[USER]**: I stop and report. These are pivots, criterion changes, budget increases, dataset downloads, and anything not foreseen here.

The criteria themselves are in EXPERIMENT_ROADMAP.md.

```
AP0  user approves roadmap + stage-S budget (89 GPU-h)                                  [USER]
 |
E0 technical gate ── any check fails ──> fix bug, repeat E0, log it                    [auto]
 |                    repeated failure of the same check, or a design-level problem ─> [USER]
 |                    measured FLOPs move a stage estimate by >20% ─> reissue COMPUTE.md [USER]
 |
E1 tokenizers A*, Q
 ├─ supported / inconclusive ─────────────────────────────> E2 (A*), E3 (Q)            [auto]
 ├─ Q recon worse by 0.5-1.5 dB ──────────────────────────> continue, flagged           [auto]
 ├─ Q recon worse by >1.5 dB ─> fallback: 4-layer query transformer (EXPLORATORY)      [auto]
 │      └─ fallback also fails ─> D1: drop Q and continue with A* only?                 [USER]
 └─ Q locality not better ────────────────────────────────> E2, E3 still run; H3 weak   [auto]
 |
E2 baselines + factorization gap + gate F
 ├─ gate F fails (AO harms forward) ─> fallback: 70% forward patterns (EXPLORATORY)     [auto]
 │      └─ fallback fails ─> D2F: separate revision head with frozen forward weights?   [USER]
 ├─ H_big ────────────────────────────────────────────────> E3 -> E4 (H1 primary)       [auto]
 ├─ H_small ──────────────────────────────────────────────> E3 -> E4, MES 5%; power rule [auto]
 │      └─ power rule asks for 5 seeds ─> budget increase                                [USER]
 ├─ H_none ─> D2: within-level factorization is not the bottleneck here.                [USER]
 │            Options: (i) continue E3 for control only; (ii) pivot to the failure E2(d)
 │            finds (e.g. identity anchoring); (iii) go to E7 (interactions may create the gap)
 └─ continuous flow beats every discrete arm by ≥20% on ILL and IDN (CI)
        ─> D2c: the discrete substrate itself is in question.                           [USER]
           Option: keep tokenizer/revision ideas, move the generator to continuous flow.
 |
E3 swap tokenizers
 ├─ supported + H1a (D_g lower) ──────────────────────────> E4 with H1 primary         [auto]
 ├─ supported, D_g not lower ─────────────────────────────> E4, generation demoted     [auto]
 ├─ environment too easy (Q-unpaired already modular) ─> D3e: E4 without swap arms;
 │                                                          bring E7 earlier for swap   [USER: E7 budget]
 ├─ failed ─> D3f: drop swap training (simpler wins); E4 runs Q vs A* only             [auto]
 └─ technical failure (>50% degenerate selections) ─> D3x: stop; redesign is new
                                                       EXPLORATORY work               [USER]
 |
E4 generation with factorized tokens
 ├─ supported with signature ─────────────────────────────> E5 on Q-swap               [auto]
 ├─ supported without signature ─> E5 on Q-swap + EXPLORATORY gain localization        [auto]
 ├─ controllability-only ─> D4c: the paper direction becomes control + evaluation.     [USER]
 │                          E5 still runs (cheap) unless the user says otherwise
 └─ failed ─> D4f: drop intervention; E5 on the simpler of A* and Q                    [auto]
 |
E5 revision
 ├─ H2a and H2b ──────────────────────────────────────────> E6 full model              [auto]
 ├─ H2a only ─────────> keep blind/re-mask revision; drop the cross-scale claim         [auto]
 ├─ revision ≈ more steps ─> D5r: remove revision                                       [auto]
 ├─ R6 (SAR) ≥ R1 ────> adopt SAR-style training; revision is unnecessary               [auto]
 └─ selection matters (lowp ≫ rand) ─> D5: reopen learned selection (EXPLORATORY)?      [USER]
 |
E6 combination / simplification ─> stage-S report, final test opened                    [auto]
 |
AP2  stage-S report; approve stage I (29 GPU-h + 20%)                                  [USER]
 |
E7 interacting world
 ├─ replicates ──────────────────────────────────────────> AP3                          [USER]
 └─ fails ─> D7f: the claim holds only for non-interacting worlds; pivot or stop?        [USER]
 |
AP3  approve stage R budget + BAIR (and CLEVRER) downloads                              [USER]
 |
E8a BAIR ─ supported / non-inferior ─> E8c CLEVRER                                     [auto within AP3]
        └─ failed ──────────────────> D8f: stop stage R; write up stages S + I           [USER]
```

## When to abandon or pivot

**Abandon R-NCM as an *architecture* claim** if all three hold:
- E2 gives H_none, or E4 fails;
- swap training fails in E3 and also in E7 (where interactions should give it room);
- E5 finds revision ≈ more steps.

What would then remain publishable:
- the noise-coupled, validity-aware evaluation protocol;
- the negative results.

**Pivot candidates.** I would bring these to the user, not start them:

| candidate | when |
|---|---|
| **P1** Discrete → continuous: flow matching over Q tokens, keeping the swap and revision ideas | D2c |
| **P2** Identity-anchored concepts (C-JEPA's first-frame anchor, as a generator input) | E2(d) shows IDN dominates the failures |
| **P3** Evaluation paper: coverage over valid futures plus coupled locality, applied to open video models on simulator-derived scenes | the architecture claims fail but the metrics prove useful |

## What never happens automatically

- Changing a preregistered criterion, MES, margin or metric definition.
- Re-running a failed confirmatory experiment with changes. A redesign is a new EXPLORATORY experiment, reported as one.
- More seeds than planned, a larger model, or a longer budget than COMPUTE.md lists.
- Any new download (models or datasets), paid API or cluster job.
- Stopping or touching any process I did not start.

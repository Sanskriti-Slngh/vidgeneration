# E4 Stage 1, option (b): preregistration

Written and committed **before any Stage 1 run**. Protocol: `E4_V2_AMENDMENTS.md` §C7, with the corrections in
§B10 and the additions below (§B12). Approved 2027-01-02 (option (b); CPU only, at most 8 threads, 12 h wall time).
No threshold was changed.

## Runs
- `e4_run.py --world {SMALL-BIJ-H, SMALL-STATIC} --seed {40, 41}`: 4 runs, 2 at a time at 4 threads each (8 in
  total).
- Then `e4_decide.py --scope small` → `results/hrc/e4/e4_stage1_decision_small.json`.
- F = FullNet(D = 64, L = 3). The hard adequacy stop is at 0.25.

## Ruled (unchanged thresholds)
- **4C:** exact, P_dyn = 3, matched FLOPs.
  - KL(static\*) − KL(DYN) > 0 and KL(CTX_LEARNED) − KL(DYN) > 0, each with CI lower bound > 0;
  - guarded ρ ≤ 0.5 with CI upper bound < 1;
  - KL(DYN) ≤ KL(RANDOM) + 0.01;
  - SMALL-STATIC |D\*| ≤ 10% of SMALL-BIJ-H's.
- **4D:** exact, at 4 steps, matched steps. DEP beats CONF, SURPRISE, UNIFORM and no revision, each with CI lower
  bound > 0.
- **4E:** at k = 4.
  - accuracy ≥ 0.8 × the Bayes ceiling;
  - STATE beats CTX, POS, VIS_BAYES and SHUF;
  - on held-out locations: accuracy ≥ 0.8 × that split's ceiling, and STATE beats POS and VIS_BAYES;
  - the gain over VIS_BAYES grows from k = 0 to k = 4;
  - SMALL-STATIC abstains at k = 0 in ≥ 80% of states (margin 0.25).
- All at both seeds. The outcome semantics are those of §B6.

## B12. Additions (reported, not ruled; approved with option (b))
- **k = 3 in 4E.** In the small world this is the actual adaptive decision point: P_dyn = 3 commits ⌈7/3⌉ = 3
  variables in pass 1. Every k = 4 quantity is also reported at k = 3, including the development gain from k = 0
  to k = 3.
- **Scheduler-generated states (`scheduler_states`).** DYN_LEARNED, DYN_NOVAL and CTX_LEARNED are run for their
  first P − 1 passes.
  - Teacher-forced on p-samples: per pass, the rate at which the switch is committed, and on rows where it is still
    hidden, top-1 accuracy against BAYES_CEILING and VIS_BAYES.
  - Free-running from F: p's exact posterior mass on the gate's choice.
- **Abstention vs forced choice.** `acc` is forced-choice top-1. `coverage` (the share of states with max score >
  0.25) and `acc_when_committing` (selective accuracy) are added.
- **Value-withholding dynamic control.** `G_GEN_NOVAL` is the same gate architecture and targets, but sees which
  variables are committed, not their values.
  - In 4C it drives DYN_NOVAL (dynamic, P_dyn passes). Reported: D_noval_minus_dyn and D_static_star_minus_noval.
  - In 4E it is a scorer (paired STATE − NOVAL).
  - It separates "adapts to the generated values" from "adapts to the commit pattern".

## Predictions (stated before the runs, from the exact tests T10 and T11b)
- **4C: predicted FAIL at matched FLOPs.**
  - With γ ≈ 0.38, matched FLOPs gives FIXED, RANDOM and CTX 4 passes against DYN's 3 (3 + 2γ = 3.76).
  - In T10 (exact, small hidden world), the best static ordering at 4 passes (0.104) beat even exact dynamic
    measurement at 3 passes (0.162).
  - At matched passes, dynamic is predicted to win (T10: 0.162 against 0.187 at 3 passes).
- **4D: predicted PASS at matched steps** (T11b: DEP best at 4 steps) **and a loss at matched compute** (T11b:
  UNIFORM at 11 steps beats DEP at 4 by 0.05 nats).
- **4E: no confident prediction.** The exact criterion found the switch after commits only 25% of the time when
  its location was uncertain (T7b hidden rows).

## Actions preregistered by the approval
| outcome | action |
|---|---|
| 4C and 4E PASS | §D1 on cached video latents; if promising, implement and CPU-test the transfer mechanism |
| 4C PASS, 4E FAIL | investigate what drives the scheduling advantage |
| 4E PASS, 4C FAIL | quantify gate overhead vs ordering quality vs too few adaptive decisions |
| both FAIL | diagnose with saved states and exact conditionals: representation vs estimation vs scheduling |
| 4D PASS **at matched compute** | also design and CPU-test selective revision for video; otherwise deprioritize revision |

# ncm_bidir: one learned cross-scale revision pass. Stopped at gate G3.

2026-12-23. Design: `../DESIGN_v2.md`. Audit and approved evaluation-only addendum: `../AUDIT.md`. Settings fixed before training: `SETTINGS.json`.

## Outcome
**Stopped at gate G3, as preregistered.**
- Fine-tuning with the revision loss made A2's forward NCM passes worse than those of the matched no-revision fine-tune (A1), by more than the 2% allowed.
- So neither evaluation (`eval_bidir.py` nor `eval_bidir_v2.py`) was run. There is **no FVD, identity, swap, diversity or collapse result for any trained arm.** Neither verdict, preregistered or amended, was computed.
- The four questions (A2 against A2-off, A2 against the greedy controls, corrections against corruptions, alternatives preserved) **remain open.**

## Gates
| gate | result | numbers |
|---|---|---|
| G0 technical (incl. assets) | pass | revision off is bit-identical to the original NCM; blind isolation holds on every path; the port reproduces `gen_ncm_10k`'s validation loss within 0.0008 nats; real I3D features match the cached ones. Rerun after the addendum code: still passes |
| G1 profile | done | fp32; 0.29 s/step (A1) and 0.40 s/step (A2, of which 0.06 s is drafts and 0.09 s candidates); 2,300 steps each |
| probe retrained | accepted | identity on true futures 0.972 (cluster: 0.972), determined-frame error 1.63 px (1.53), wrong digits 0.188 (0.189) |
| G2 overfit | pass (weak by construction, see AUDIT) | 100% of the true codes recovered at levels 0–4 |
| **G3 forward mode intact** | **FAIL** | A2 is worse than A1 by 1.9 / 1.1 / 3.7 / 4.1 / 3.6 / 2.9 / 2.3 / 2.1% at levels 0–7 (limit: 2% at every level) |
| G4 revision useful | pass (for information; the run had already stopped at G3) | see below |

**Validation cross-entropy, forward mode** (nats per code, 256 validation videos, clean inputs):

| level | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| A0 original | 2.047 | 3.720 | 3.616 | 3.499 | 4.466 | 4.284 | 4.664 | 3.848 |
| A1 fine-tuned, no revision | 2.010 | 3.662 | 3.548 | 3.442 | 4.397 | 4.211 | 4.586 | 3.777 |
| A2 fine-tuned with revision | 2.048 | 3.704 | 3.678 | 3.584 | 4.557 | 4.331 | 4.693 | 3.856 |

A1 improves on the original model at every level. A2 is worse than the original at levels 2–7. Its forward passes saw half as many videos per step (8 against 16) and shared their weights with the new revision objective.

**G4: share of codes matching the target** (256 held-out validation contexts, A2's own drafts, target = the nearest of 16 valid futures):

| level | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| draft | 0.344 | 0.108 | 0.076 | 0.135 | 0.053 |
| full revision | 0.484 | 0.245 | 0.180 | 0.147 | 0.057 |
| blind revision (exploratory: 3× less training) | 0.484 | 0.236 | 0.174 | 0.145 | 0.057 |

The target was the recorded future for only 8.6% of the drafts; the rest were valid alternatives nearer the draft.

**Read with caution:**
- **Full and blind revision are almost equal.** So in this teacher-forced test, nearly all of the gain is available *without* information from finer levels.
- **Teacher-forced only.** It isn't evidence that generated videos improve, and it doesn't say whether the gain comes from replacing sampled codes by the argmax. The A6–A8 controls were built to test exactly that, but they were not run.

## Cost
| item | GPU minutes |
|---|---|
| training: overfit check, A2, A1 | 29.8 (limit 30) |
| probe retraining and its controls (unplanned: the file was missing) | 17.6 |
| checks, profile, code tests, gates | 2.9 |
| **total** | **50.3 of 90** |

Peak memory: 4.3 GiB.

## What is kept
- **Checkpoints** (local only, not in git): `runs/ft_rev/` and `runs/ft_norev/`, each at steps 500, 1000, 1500, 2000 and 2300 plus `gen.pt`; `runs/overfit_rev/`.
- **Results:** all files in `results/`.
- **Unchanged:** nothing in `ncm_mac/` or in earlier experiments was changed, except adding the missing `assets/probe_nets.pt`.

## What would be needed to continue (not started; each needs approval)
Any of these is a change to the experiment, not a rerun:
- **Protect the forward passes:** for example freeze the forward-mode weights and train only the revision pathway, or give A2 the same 16 forward videos per step plus the revision examples.
- **Relax G3:** a decision to change a criterion after seeing it fail.
- **Evaluate anyway, as exploration:** run `eval_bidir_v2.py` on the current checkpoints and label everything exploratory, because A2's draft quality is below A1's, which confounds every comparison with A1.

The planned balanced blind-only fine-tune was not started, as instructed.

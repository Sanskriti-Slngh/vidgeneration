# Study 3: stopped at a measurement problem (2026-12-26, 18:45)

**Status:**
- Stopped under the instruction "If a fundamental identification or measurement problem remains unresolved, stop and
  report it."
- GPU used: **3.05 of 12.0 union GPU-hours** (ledger `results/s3/gpu_ledger.json`).
- Nothing was deleted. Every run is resumable from its checkpoint.
- confirm3, confirm2 and the Study 1 final pool are sealed; no openings are logged.
- No preregistered rule, threshold or readout was changed after any generator output was seen.

## 1. What ran

| stage | result |
|---|---|
| CPU work and tests | All pass (REVIEW2_RESPONSE.md). PREREG.md was committed at e3fab83, before any GPU job. |
| S3-0 resume equivalence (G4) | **Pass** for train_tok3 and all six train_gen3 arms. |
| S3-0 arm smokes | Pass, after one fix (a device mismatch in the GPU readout). |
| S3-0 readout calibration, G7 (held out) | **Pass.** ρ = 0.660; event accuracy on reconstructions 0.952 (≥ 0.90); identity 0.981 (≥ 0.95); degraded kinds: blur 0.986, contrast/noise 0.896, every invalid kind false-valid ≤ 0.006. |
| Seed-1 tokenizers A_s1, A_ovr_s1 | Trained (2.14 h and 1.98 h). Not yet evaluated. |
| G-NOISE s40 | Stopped at about step 7,400 of 7,500 (my error: it was stopped along with the scheduler about a minute before it finished). The checkpoint is at step 7,000. |
| G-HIER s41 | Stopped at step about 3,600 (checkpoint at 3,000). |
| G-NOISE s41 | Stopped at step about 200 (no checkpoint yet). |
| Phase 3 evaluation of G-HIER s40 (Study 2's frozen A_ovr generator) | Complete; this is where the problem appeared. |

**Two incidents, both technical:**
1. The first readout calibration attempt was stopped and is not a G7 result. Its GPU readout anchored the other digit
   by an unvalidated rule, which read true frames at 0.875. It was fixed to the validated tracking (identical to the
   CPU readout on 24 contexts), and the gate was then run with unchanged thresholds. Log:
   `results/s3/phase0/incidents/`.
2. The G-NOISE s40 checkpoint loss described in the table.

## 2. The problem
G-HIER s40 is Study 2's best generator (ILL 0.46, DET 2.05 px, COV / ceiling 0.76 in this protocol). Of its 32,768
nested samples, only **1.7% give a readable, legal bounce event**:

| reason | share |
|---|---|
| pre-contact path more than 1.5 px from the known path | 58.7% |
| no class fits within 1.5 px | 39.3% |
| target absent | 0.3% |
| valid | 1.7% |

The cause is **resolution, not readout error**. The readout was validated on held-out reconstructions (0.952) and on
degraded videos. Generated trajectories are less precise than the spacing between the outcome classes
(`results/s3/diag_valid_rate_GHIER_s40.json`, tracked paths):
- Deviation from the known pre-contact path: median 2.2 px (quartiles 1.5 / 3.4).
- Deviation from the nearest outcome signature: median 2.0 px.
- Neighbouring outcome classes differ by 1 px per frame (velocities are integers), which is 1–3 px over the 3-frame
  window.

Share of samples passing both checks at each tolerance:

| tolerance (px) | both checks pass |
|---|---|
| 1.5 | 9% |
| 2 | 29% |
| 3 | 62% |
| 4 | 78% |
| 6 | 91% |

Any tolerance loose enough to accept most generated samples also merges neighbouring classes. **The 36-class bounce
outcome is not identifiable at this generator's precision.**

**Consequences under PREREG as written:**
- **H3-1 cannot be supported** (valid-event rate 0.017 < the 0.5 floor). This is uninformative about coordination,
  not evidence against it.
- κ (0.26, CI [0.14, 0.38]), the R-only / S-only change rates and excess TV / coverage rest on 1–2% of samples: 40 of
  256 contexts for κ, 7–13 contexts for the coupled rates.
- The other arms are trained with the same recipe on the same tokenizer, so they are expected to be similarly
  imprecise.

**Unaffected by the problem:**
- H3-0 (replication: ILL and COV on dev2);
- the precision and COV parts of H3-2 and H3-3;
- the gates;
- the descriptive variance shares.

The descriptive variance shares for G-HIER s40, one seed, are below. As preregistered, they are descriptive only.
They suggest that the coarse draw determines most of the trajectory variation.

| quantity | between-prefix share | 95% CI |
|---|---|---|
| tracked trajectories | **0.79** | [0.78, 0.80] |
| appearance | 0.41 | [0.39, 0.42] |

## 3. Decisions needed (yours; nothing below has been done)

| option | what it means | cost | rule status |
|---|---|---|---|
| **A. Coarser, identifiable event** | Redefine the event at a resolution the generators reach. For example, the post-contact velocity regressed over all frames to the next contact, binned into a few classes (e.g. along-wall direction −/0/+ × away speed slow/fast). Validate the new readout and its identifiability on mcal3 with simulated 2–3 px jitter before applying it. | CPU only, plus the remaining evaluations (the stored tracked trajectories allow recomputation without new sampling) | **Amendment after one outcome (G-HIER s40) was seen.** G-HIER s40's event results would be labelled post hoc; every other arm is unseen. |
| **B. Trajectory-level coordination as primary** | Promote the between-prefix trajectory variance share, and its coupled analogue, to the H3-1 / H3-3 statistic, with a threshold fixed before more outcomes. | none extra | Changes a preregistered criterion; needs your approval. |
| **C. Continue exactly as preregistered** | Finish S3-1 and S3-2 (about 6.5–7.5 more union hours). | about 7 h | H3-1 is then "not supported (validity floor)" for every arm, and the event comparisons are uninformative. H3-0, precision and COV remain informative. |
| **D. Continue S3-1 only** | Finish the replication (A_s1 / A_ovr_s1 / Aref_s41 generators and standard evaluations; about 3 union hours). Pause S3-2 until A or B is decided. | about 3 h | No rule change. |

**Recommendation:** D now, plus A + B as a written amendment for your review before any further S3-2 evaluation.
- The replication is unaffected and is the highest-priority item.
- A gives an event statistic that can be identified.
- B uses data already being collected.

## 4. Files
- `results/s3/analysis.json`: the partial mechanical analysis (G-HIER s40 only; every other arm "incomplete").
- `results/s3/readout_calibration.json`: G7.
- `results/s3/resume_repro.json`: G4.
- `results/s3/phase0/smoke3_*.json`: smoke results.
- `results/s3/diag_valid_rate_GHIER_s40.json`: the diagnostic above.
- `runs/s3/sched.log`: the scheduler log.

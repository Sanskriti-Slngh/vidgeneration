# Methods: the gradient-pathway experiment (PPL-3) and the selection × target factorial (PPL-4) (draft)

**Status.** Draft text for the paper. It was written during PPL-4 training; no PPL-4 outcome had been seen.

**Reference specifications:**
- `study3/ppl3/PROTOCOL_PPL3.md`
- `study3/ppl4/PROTOCOL_PPL4.md`, committed in ec6415b before any PPL-4 outcome.

Numbers below are settings unless a result file is cited.

## 1. Why decompose the posterior

- **The PPL-2 result.** Replacing G-LAT's deterministic VQ posterior with a stochastic categorical posterior raised
  sampled-plan (PRIOR) precision by 0.20–0.22 at both seeds.
- **Why that is not yet a mechanism.** "Posterior type" bundled several differences:
  - the code-selection rule;
  - whether the prior-fitting loss reaches the encoder through visible plan tokens;
  - the prior's target;
  - the straight-through form;
  - codebook update timing;
  - a learned temperature.
- **The plan.** We isolate these differences in matched experiments, one or two at a time, each holding every other
  difference bitwise fixed.

## 2. PPL-3: the prior-fitting gradient pathway

**Setup.**
- In each training batch, 40% of rows are prior rows. In those rows the realization loss is off and the prior
  predicts hidden plan slots from the context and the visible slots.
- The visible slots carry the posterior's codes through the straight-through estimator.
- So the prior-fitting loss can send gradient into the posterior encoder. That path is **open** in G-LAT-40 and
  **blocked** (detached) in C0.

**Arms.** PPL-3 adds the two missing cells, a 2 × 2 of family × path at seeds 40 and 41:
- LAT40SG: VQ, blocked;
- C0ST: categorical, open.

**Matching.** Within each family the pair differs only in that gradient. The following were tested before training
(`results/s3/ppl3/tests_p3.json`):
- forward values identical bitwise;
- gradients of the realization loss identical;
- the encoder receives prior gradient only in the open setting;
- targets have no path to the encoder.

**Outcomes and rules.**
- Outcomes: PRIOR precision, COV / ceiling and IDN failure (margin 0.05), and context dependence (KL, margin 0.20).
- Statuses are decided per contrast and per seed, with Holm across the family.
- A four-branch decision rule was fixed in advance.

## 3. PPL-4: code selection × prior target

### 3.1 Cells

The cells sit on the blocked-path VQ plan (LAT40SG's recipe). Two binary factors:

| | prior target: hard code id | prior target: soft sg(q) |
|---|---|---|
| **selection: argmin (nearest code)** | AH = LAT40SG (reused) | AS |
| **selection: k ~ q (keyed sample)** | SH | SS |

**Definitions.**
- q = (1 − 0.01) · softmax(κ cos(f, codebook)) + 0.01 / 1,024.
- κ = 18.6 is fixed. It is the mean of the categorical arm's learned κ at the end of training, chosen by rule before
  any outcome.
- argmax q is the nearest code by construction.
- Sampling uses per-row keyed Gumbel noise, a function of (seed, training-forward index, row). It never draws from
  the global random stream, so masks, prior-row choices and dead-code restarts are identical across cells at a
  given state.
- The soft target replaces the hard CE on the same hidden prior slots with −Σ_k sg(q(k)) log p(k | ·).

### 3.2 Held fixed in every cell

- the posterior encoder, the 1,500-step continuous warm-up and codebook initialization;
- the cosine EMA codebook, updated in the forward pass with the **argmin** assignment, plus dead-code restart;
- the 0.25 commitment to the argmin code;
- the identity straight-through estimator (only the selected code changes);
- the blocked prior path;
- 40% prior rows;
- data order, optimization and compute.

### 3.3 Reuse of LAT40SG as the AH cell

The AH cell is the PPL-3 run. Reuse is justified by four tests (`results/s3/ppl4/tests_p4.json`):
1. The PPL-4 training step in the AH setting is bitwise identical to the function that trained LAT40SG: loss, terms,
   statistics, codebook and RNG state.
2. Production runs from an identical state give:
   - bitwise identical data and random streams, with the 2-thread CPU limit;
   - losses and parameters within the GPU replay floor.
3. The new cells' training trajectories equal LAT40SG's through the continuous warm-up at both seeds: the loss at step
   200 is 6.5751 / 6.6215 in all cells and in LAT40SG.
4. Evaluation code and keys are unchanged.

### 3.4 Evaluation

- Every cell is evaluated with the same code, contexts and keys as PPL-2 and PPL-3. All comparisons are therefore
  paired.
- The posterior plan used for ORACLE and VALID is the cell's own:
  - the argmin in argmin cells;
  - a keyed draw in sample cells, as for the categorical arm.
- A new diagnostic, `postq`, measures prior–posterior mismatch with every plan slot hidden, on 1,024 contexts:
  - the CE of the posterior's own plan under the prior;
  - KL(q ‖ p);
  - H(q) and max q.

### 3.5 Analysis

- **Contrasts, per seed, on paired bootstrap replicates of cell means:**
  - selection main effect ((SH + SS) − (AH + AS)) / 2;
  - target main effect ((AS + SS) − (AH + SH)) / 2;
  - interaction (SS − SH) − (AS − AH);
  - simple effects vs AH.
- **Families and margins:** Holm within each family, for precision, COV / ceiling and IDN failure (9 tests each);
  margins 0.05.
- **Level A (mechanistic):** a main effect on PRIOR precision is S+ at both seeds. If none is, the gap is reported as
  unresolved and is not attributed to factors left fixed.
- **Level B (representation):** a cell's PRIOR gain is S+, with all of the following at both seeds:
  - ORACLE non-inferior to AH (95% lower bound > −0.03);
  - the within-model gap reduced by ≥ 0.05;
  - no coverage or identity degradation.
- **Level C (architectural):** against both G-FLAT and G-HIER, at both seeds, with 97.5% CIs (Bonferroni over four
  cells):
  - precision lower bound > −0.02;
  - COV lower bound > −0.03;
  - IDN-failure upper bound < +0.03;
  - spread lower bound > −0.05.
  "Exceeds" requires a precision lower bound > 0. Matching the categorical arm with ORACLE ≥ 0.6 is reported but does
  not count as Level C.

## 4. Compute and shared-machine discipline

- Hard caps per tier (PPL-3 and PPL-4: 8 union GPU-hours each), enforced by an interval ledger and a scheduler.
- A pre-launch profile fixes concurrency by rule (PPL-4: GPU-bound; 4 concurrent workers; data-time fraction ≤ 0.06).
- **Pause rule:** on a sustained throughput slowdown (> 2.5× the profiled rate in two 10-min windows), trainings save
  full checkpoints and release the GPU. They resume after cooldowns when other users' GPU load and the machine's CPU
  load are low.
- Resumed training is tested equivalent to uninterrupted training: data, RNG and LR identical; parameters within the
  replay floor.

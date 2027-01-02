# Experiment 4: when a generated decision determines later dependencies (design only)

Status: **design, not implemented, not approved to run.** Written 2027-01-01 while GD Experiments 0–3 run, and before
any of their results were seen. The thresholds below are *proposed*. They are frozen only when the user approves E4,
and no E0–E3 result may change them after that.

## 0. Why E4 exists

The objective is a video generator that:
1. discovers dependencies during generation;
2. develops independent concepts in parallel;
3. revisits earlier decisions selectively, when later information warrants it.

E1–E3 cannot test this directly, for two reasons:
- In the D1 model's 24-slot code, no slot is attributable to an object (E0 / protocol §1.3). "Which concept depends on
  which" therefore has no ground truth there.
- E1–E2 can show that dependence varies with generated values and that this helps prediction. They cannot show that
  a generated *decision* creates a dependency structure that did not exist before it was made.

E4 builds a world where that is true by construction, so each of the three capabilities can be measured against a
known answer:
- **4A:** can dependence that depends on the generated state be measured?
- **4B:** can it be learned?
- **4C:** does recomputing it during generation help, including committing independent concepts in parallel?
- **4D:** does dependence-triggered revision help without corrupting the sampled distribution?

E4 tests the *mechanism* where concepts are identifiable. It does not show that such concepts emerge in the video
model. That bridge is §7.

## 1. The world (a variant of the CD1 toy; CPU)

CD1 toy, unchanged except for what the switch adds:
- 12 content slots with 8 values;
- 4 partitions (regimes) of the slots into 4 groups of 3;
- slots in a group share a value (with the fixed offset δ and tie noise, as in `cd1_toy.World`).

**The switch.** A 13th slot z_0 with 4 values is *generated*, and it selects the partition: r = z_0. The context c (8
dimensions) sets p(z_0 | c) = softmax(κ · c[:4]):

| κ | what the context says about the partition | role |
|---|---|---|
| 0 | nothing (z_0 uniform) | **primary**: dependence is created only by the generated decision |
| 1.5 | partial (the top regime has probability about 0.6) | secondary: context and decision both matter |
| ∞ (argmax) | everything | sanity: reduces to CD1 (context-determined regime) |

**Null world.** All 4 regimes share one partition. z_0 is generated but changes nothing, so every state-dependent
method must gain nothing here.

**Exact quantities.** Everything is computable exactly because the world is known:
- the true graph of any state with z_0 visible;
- the true conditional p(z_H | c, z_V), by enumerating z_0 when it is hidden;
- every generative metric below.

## 2. Models (separate networks, as amendment A6 and Experiment 3 require)

- **Plan predictor F.**
  - The CD1 toy plan model with 13 slots.
  - Trained by RM-CE with random visibility masks (z_0 visible in half) and random graphs, q ~ U(0.1, 1), as in 3b.
  - 2,000 steps, batch 256, AdamW lr 2e-3, seeds 40 / 41. Then frozen.
- **Dependency networks.** These are separate from F, and F receives no gradient from them.
  - **G-CTX** reads c.
  - **G-STATE** reads (c, V, z_V), with the values embedded and masked.
  - **G-STATE-SHUF** is G-STATE fed the visible values of another context's state with the same V. It is the
    side-channel control.
- **Training signals.** Each gate is trained in two versions, reported separately:
  - **SUP:** supervised by the true graph of the state. This is the positive control.
  - **UTIL:** regression on F's measured removal utility at the state. This is the 3b estimator.
  - The straight-through estimator is not re-tested here. E3c answers that question.

## 3. 4A / 4B: measuring and learning state-dependent dependence

**Policies.**
- Each hidden target gets exactly d ∈ {1, 2} visible sources.
- Evaluation masks and targets are identical across policies.
- States are drawn from F's own generation order, with z_0 committed at a uniformly random position, so about half
  of the states have z_0 visible.

| policy | score |
|---|---|
| MEAS-STATE | F's exact U map at the state (as E2's PLAN) |
| MEAS-CTX | mean of F's U maps over 7 other sampled states of the same c with the same V (as CTX) |
| MEAS-SHUF | F's U map at the same V with another context's visible values (as PLAN-SHUF) |
| G-CTX / G-STATE / G-STATE-SHUF | the learned gates of §2 (SUP and UTIL versions) |
| ORACLE | the true graph (z_0 visible); the z_0-posterior-weighted edge probability when z_0 is hidden |
| VIS, RAND, DENSE, EMPTY | as in E2 |

**Loss.** 13/|H| Σ CE over the hidden targets, under F. It is reported separately for states with z_0 visible
(primary) and z_0 hidden.

**Proposed rule (κ = 0, z_0 visible, both seeds, same d):**
- **4A (measurement):** Δ(MEAS-CTX − MEAS-STATE) ≥ 0.5 nats with CI lower bound > 0, **and**
  Δ(MEAS-SHUF − MEAS-STATE) ≥ 0.25 with CI lower bound > 0, **and** in the null world both |Δ| ≤ 10% of the
  positive-world values.
- **4B (learning):**
  - the SUP control first: G-STATE-SUP AUROC ≥ 0.9 against the true graph;
  - then G-STATE-UTIL: AUROC ≥ 0.9, Δ(G-CTX-UTIL − G-STATE-UTIL) > 0 with CI lower bound > 0, and
    G-STATE-SHUF ≥ 0.25 nats worse;
  - the null world as in 4A.
- **z_0 hidden (reported, not a rule):** G-STATE should approach the ORACLE's posterior-weighted graph. This checks
  whether the gate represents dependence *under uncertainty about a decision not yet made*.

## 4. 4C: recomputing dependence during generation (generative, exact metrics)

F generates a full state from c in 4 passes of about 3 slots each. The slots committed in each pass are chosen by one
of four schedules:

| schedule | dependence used to choose what to commit together |
|---|---|
| FIXED | the map measured once at the start state (before z_0) |
| RECOMP | the map re-measured after every pass (MEAS-STATE), so a newly generated z_0 reshapes the rest |
| RECOMP-LEARNED | the same with G-STATE-UTIL instead of measurement |
| RANDOM | random slots per pass (the f22-like baseline) |

**Parallel-commit rule (all schedules).**
- In each pass, commit a set of hidden slots with low mutual dependence under the schedule's map: greedy selection of
  slots whose pairwise map entries are below the per-pass median.
- Independent concepts (different groups) are meant to be generated in parallel; dependent ones (same group) are
  generated in sequence.

**Exact metrics on 4,096 samples per condition, against the true world:**
- **coherence:** the fraction of groups whose slots agree, under the partition implied by the *generated* z_0;
- **the incoherence created by parallel commits:** pairs of same-group slots committed in the same pass;
- **joint fit:** KL(true ‖ model) on the 13-slot joint, estimated by exact enumeration of the true p and model
  samples (plug-in estimate with a Miller–Madow correction), plus the exact per-slot marginal total variation;
- **parallelism:** mean slots per pass at matched coherence.

**Proposed rule (κ = 0, both seeds):**
- RECOMP's incoherence rate ≤ 0.5 × FIXED's (CI on the ratio < 1);
- its joint-fit KL no worse than RANDOM + 0.01 nats;
- in the null world, RECOMP's gain ≤ 10% of the positive world's.

**Interpretation.**
- The capability "dependencies discovered during generation let independent concepts develop in parallel" is
  supported only if RECOMP beats FIXED. FIXED is the best a context-only (CD-style) method can do.
- RECOMP-LEARNED shows whether the capability survives without the expensive 18-pass measurement.

## 5. 4D: selective revision of earlier decisions

**The setting.** z_0 is committed **late**, in the last pass, so earlier slots were committed while the partition was
undecided. Some earlier slots are then inconsistent with the partition the generated z_0 selects.

| reviser | after z_0 is committed |
|---|---|
| NONE | keep everything |
| ALL | resample every earlier slot (Gibbs, one sweep) |
| DEP | re-open slot i only if the recomputed map has a strong edge into i from z_0 or from another newly constrained slot (map entry above the per-state 80th percentile) **and** F's conditional of i's current value falls below 0.2; resample the re-opened slots by Gibbs with F's conditionals |
| DEP-RANDOM | re-open the same *number* of slots as DEP, chosen at random (the matched-budget control) |

**Distributional correctness.**
- Gibbs resampling from F's conditionals leaves F's joint invariant *only if* the choice of slots does not depend on
  their current values.
- DEP's trigger does depend on them, because it reads F's conditional of the current value. So DEP is run in two
  forms:
  - **DEP-MH:** a Metropolis–Hastings correction. The re-open decision is treated as part of the proposal, and the
    acceptance ratio uses the probability of the same re-open set computed from the proposed state.
  - **DEP-RAW:** uncorrected.
- Both are reported. A revision mechanism that improves coherence only by biasing the sampled distribution fails.

**Metrics:**
- coherence and joint-fit KL, as in 4C;
- **revision precision:** the fraction of re-opened slots that were inconsistent;
- **recall:** the fraction of inconsistent slots re-opened;
- **preservation:** the fraction of consistent slots left unchanged;
- cost in F passes.

**Proposed rule (κ = 0, both seeds):**
- DEP-MH's coherence ≥ ALL's − 0.02, with preservation ≥ 0.8 and revision precision ≥ 2 × DEP-RANDOM's (CI lower
  bound > 0);
- its joint-fit KL no worse than ALL + 0.01 nats;
- null world: DEP re-opens ≤ 10% of the slots ALL does.

## 6. Falsifiers

| finding | falsifies |
|---|---|
| 4A fails | measuring dependence at the generated state adds nothing even where a generated decision creates the dependence by construction. This is the architecture's premise in its easiest case |
| 4A passes, the 4B SUP control fails | this gate design / optimiser (qualified as F5 in the protocol) |
| 4A and SUP pass, 4B UTIL fails | learning state-dependent dependence from measured utility at this budget (compare E3b) |
| 4C: RECOMP does not beat FIXED | any generative payoff of recomputing dependence during generation, in a world built to have one |
| 4D: DEP does not beat DEP-RANDOM at the same budget, or only DEP-RAW helps | dependence-triggered selective revision (or only a distribution-breaking version of it works) |

A pass in E4 establishes only the mechanism. It is not evidence about video, which is §7's question.

## 7. What E4 does not settle, and the bridge (not designed in detail)

**E0 / §1.3.** If the video model's code stays distributed, a mechanism that works on identifiable slots may have
nothing to act on. The bridge needs two things:
- **An interacting video world** where a generated event changes later dependencies: e.g. a digit–digit collision
  decided during generation, after which the two trajectories become dependent; without it they stay independent.
  The current simulator's digits never interact. This is a new world, not the current dev2 data.
- **A plan-sensitive decoder**, because EMPTY currently generates as well as DENSE (S1, D1).

Only then can "discovers dependencies during generation" be tested on video. Both require new model training,
which is **not** requested here.

## 8. Cost (projected, CPU only, no GPU)

From E3's measured per-step times (batch 256, 4 threads):
- F training: about 0.1 s per step;
- utility-gate training: about 0.35 s per step with 13 + 1 passes (about 0.38 s with 14 passes at 13 slots);
- 4A / 4B evaluation: about 20 min;
- 4C / 4D generation: 4,096 samples × 4 schedules × (4 passes + up to 13 × 14 measurement passes for RECOMP), about
  25 min.

Per (world, κ, seed): about 2 h on 4 threads. The primary set is 2 worlds (positive and null) × κ = 0 × 2 seeds =
4 runs, about 2–3 h wall in parallel; the κ = 1.5 and κ = ∞ sanity runs add 4 more.

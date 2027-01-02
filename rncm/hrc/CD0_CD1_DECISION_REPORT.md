# CD0 and CD1: context-dependent dependencies, decision report

- **Date:** 2027-01-01.
- **Stages:**
  - CD0 is the dense-model check: GPU plan passes under the hardware amendment, everything else on CPU.
  - CD1 is the toy problem, CPU only.
- **Rules:** both were applied as fixed in `CONTEXT_DEPENDENT_EXPERIMENT_MATRIX.md` §1, with the implementation
  details of §5.2–§5.4. All of those were written and pushed before any CD0 or CD1 data existed (commits 80d2150 and
  5d1095c).
- **Nothing changed after results:** no threshold, context set or rule was changed once results were seen.
- **D3 is closed as NOT RUN** (PREREGISTRATION §10.5).
- **No further GPU work** without approval.

## 0. Answers in brief

| question | answer |
|---|---|
| Does the current model contain exploitable context-dependent structure? | **No** (CD0: **STOP** under the fixed rule, at both seeds and both densities). |
| Does the proposed architecture recover it in the toy? | **No** (CD1: **NO-GO**). The toy has large, real context-dependent structure: an oracle graph matches DENSE. But the top-k straight-through gate learns nothing: its AUROC is 0.50, LCD is worse than LCI by 3.0–3.5 nats, and even the context-independent gate (LCI) is no better than a random graph. |
| Evidence for the hypothesis? | Weak and indirect (§3.3). |
| Evidence against? | Strong (§3.4). |
| Simulator or S4 next? | **Not CD2 in this simulator:** CD0 closes it. No GPU experiment on context-dependent gates in either domain until a gate method passes CD1 on CPU. If one GPU experiment is chosen, S4 is the more informative domain (§3.5). |

**The two stages are independent.** Each one alone stops the direction before CD2:
- CD0 says there is nothing to find in this representation;
- CD1 says the proposed method could not find it even where it exists.

**One positive finding, outside H-CD.** Visibility is highly exploitable in the real model. The global ranking
restricted to visible sources, a fixed rule with no context information, improves RM-CE over the fixed global graph
by 1.5–4.2 nats at the same budget. That is a state-dependence result, not evidence for H-CD, and it carries no
generative claim.

## 1. CD0: does the trained D1 DENSE model contain exploitable context-dependent structure?

### 1.1 Execution

| item | value |
|---|---|
| models | D1 `gen_DENSE_s40`, `gen_DENSE_s41` |
| contexts | rankings, clusters and the global graph from dev2 256..511; evaluation on dev2 512..767 |
| masks | 8 S1 masks per context |
| leak-free maps | two prior samples per context (f22, keys 85_001 / 85_002), 25-pass exact map |
| GPU job | one job, both seeds; **0.073 GPU-h** (cap 0.15); **peak 5.32 GiB** (cap 8); FP32; keyed noise on CPU; complete, no budget stop |
| HRC ledger | 10.5558 h → 10.6373 h (benchmark 0.0085 h + CD0 0.073 h); main checkout's `results/hrc/gpu_ledger.json` |
| CPU tests before the job | 9 groups, all pass (`cd0_tests.json`) |

**Sanity check.** DENSE RM-CE on the evaluation set is 10.60 (s40) and 12.60 (s41), against 10.54 and 12.49 on
D1's primary set.

### 1.2 GPU versus CPU (hardware amendment §5.1)

The CPU re-computed the GPU job from the same inputs at full size (`cd0_cpu_verify_s40/41.json`):

| quantity | s40 | s41 |
|---|---|---|
| z*, prior samples (both sets, both keys) | 100% identical (256/256 contexts each) | 100% identical |
| leak-free maps, max \|Δ\| | 7.5e-6 nats (mean 1.4e-7) | 5.6e-6 nats |
| top-55 / top-110 edge swaps, 1,024 maps | 1 + 1 swap, in 2 ranking-set maps; 0 in the evaluation set | 0 + 1 in 1 ranking-set map; 1 + 1 in 1 evaluation context |
| global graphs (both ρ) | identical | identical |
| GO-relevant graphs differing | none | oracle and shuffled oracle in 1 context each (both ρ) |
| RM-CE, CPU graphs − GPU graphs (mean) | 0 | ≤ 0.0023 nats |
| RM-CE, 64 contexts × all 18 graphs, max \|Δ\| | 1.3e-4 nats | 7.6e-5 nats |
| decision | identical | identical |

### 1.3 Primary result and the fixed rule

Δ(X − Y) = RM-CE(X) − RM-CE(Y), in nats per context; 95% paired bootstrap CIs over the 256 evaluation contexts.

| | s40, ρ 0.10 | s40, ρ 0.20 | s41, ρ 0.10 | s41, ρ 0.20 | rule |
|---|---|---|---|---|---|
| Δ(G-global − G-oracle) | **−2.91** [−3.49, −2.39] | **−2.87** [−3.41, −2.37] | **−3.12** [−3.71, −2.54] | **−3.15** [−3.67, −2.62] | ≥ 1.0, lower bound > 0 |
| Δ(G-shuf − G-oracle) | 0.19 [−0.40, 0.79] | 0.30 [−0.24, 0.87] | 0.08 [−0.55, 0.67] | 0.14 [−0.39, 0.62] | ≥ 0.5, lower bound > 0 |
| split-half reliability r | 0.048 | | 0.060 | | ≥ 0.3 |

- **Every criterion fails, at both seeds and both densities.**
- **Verdict (fixed wording): STOP, "no exploitable context-dependent structure in this representation."**
- **The first criterion fails in the wrong direction.** A context's own leak-free top-k graph is about 3 nats
  *worse* than the global graph.
- **Applied with the CPU-built graphs:** the same verdict.

**Why the oracle loses.**
- The per-context maps are dominated by which codes happened to be sampled, not by the context:
  - the two independent samples of the same context correlate at only r = 0.18 / 0.23 (raw maps);
  - their top-110 graphs share a Jaccard of only 0.36 / 0.40.
- Selecting a context's own top-k therefore selects mostly noise.
- The global graph averages that noise away.
- Even the labelled **leaky** oracle (the map at the true codes z*) is worse than the global graph by 3.1–5.2 nats. So
  the per-context top-k of this dependence measure is a poor graph for random-mask prediction, with or without
  leakage.

### 1.4 Other graphs (same 256 contexts; ρ 0.10 / 0.20)

| | s40 | s41 |
|---|---|---|
| RM-CE DENSE / EMPTY | 10.60 / 25.36 | 12.60 / 30.67 |
| G-global | 15.61 / 13.18 | 19.42 / 15.53 |
| G-oracle | 18.52 / 16.05 | 22.54 / 18.69 |
| G-count (oracle's counts, global ranking) | 17.86 / 15.26 | 22.29 / 18.58 |
| G-cluster (K = 4) | 15.57 / 13.25 | 19.78 / 15.71 |
| G-vis (global ranking, visible sources only) | **12.86 / 11.66** | **15.21 / 13.60** |
| G-vis-eff (visible source, hidden target) | **11.50 / 11.13** | **13.42 / 12.87** |
| Δ(G-global − G-cluster) | 0.04 [−0.14, 0.22] / −0.07 [−0.17, 0.02] | −0.36 [−0.62, −0.12] / −0.17 [−0.29, −0.04] |
| Δ(G-global − G-vis) | **2.75** [2.38, 3.12] / **1.52** [1.25, 1.81] | **4.20** [3.77, 4.61] / **1.93** [1.64, 2.24] |
| retention at ρ 0.20: global / vis / vis-eff | 0.83 / 0.93 / 0.96 | 0.84 / 0.95 / 0.98 |

- **Discrete context dependence does not help.** Four cluster-specific graphs are no better than one global graph,
  and at s41 they are worse.
- **Visibility helps a lot.** The global ranking restricted to visible sources (a state rule that uses no context
  information) recovers 93–98% of the EMPTY-to-DENSE gap at ρ 0.20.

### 1.5 Predictive versus ground-truth dependence (the user's question; exploratory, no rule)

**Counterfactual pairs.**
- Construction: 64 base contexts; each has three variants simulated from the same noise table.
  - **P-NUIS:** other digit classes, identical dynamics.
  - **P-SAME:** a small kinematic change with the same first-bounce times.
  - **P-STRUCT:** a change from the same proposal distribution that moves one digit's first bounce by ≥ 3 frames,
    or into or out of the window. 28% of the STRUCT pairs cross the window boundary.
- Excess change: how far the map moves between base and variant, minus how far it moves between two samples of the
  same context (the noise floor).

| excess change (1 − Jaccard, top-110) | s40 | s41 |
|---|---|---|
| NUIS | −0.004 [−0.021, 0.012] | 0.013 [−0.009, 0.036] |
| SAME | 0.011 [−0.009, 0.034] | 0.019 [−0.000, 0.040] |
| STRUCT | 0.014 [−0.005, 0.034] | 0.027 [0.007, 0.047] |
| STRUCT − SAME | 0.003 [−0.022, 0.029] | 0.008 [−0.016, 0.031] |
| STRUCT coefficient given latent distance | −0.006 [−0.032, 0.023] | 0.003 [−0.022, 0.027] |

- The scale is the distance between two samples of the same context: 0.60–0.66.
- The L1 distance between normalized maps gives the same picture: STRUCT − SAME is 0.006 [−0.015, 0.030] and
  −0.006 [−0.026, 0.016].
- **What this means.**
  - When the ground-truth future dynamics change, the *pattern* of the model's leak-free dependence changes no more
    than when only the observed context changes with the dynamics held fixed (SAME), or when only the digit classes
    change (NUIS).
  - All three changes are within about 0.03 of the sampling noise floor.
  - The pattern is predictive dependence tied to the sampled codes. It is not a trace of the causal structure of the
    future.
- **The total amount of dependence does track the ground truth, modestly.**
  - Spearman correlation between a context's total leak-free dependence and its number of ground-truth determined
    frames: −0.31 [−0.42, −0.19] (s40) and −0.13 [−0.25, −0.01] (s41).
  - Sign: more determined future means less dependence.
  - The earlier pre-check at z* found +0.01 for the same models. The leak-free estimator recovers a relation that the
    leaky one hid.

**Input check (held-out R², predicting the sorted first-bounce times).**

| input | s40 | s41 |
|---|---|---|
| GateNet's pooled input h̄(c) | 0.28 | 0.28 |
| pooled context latents | 0.43 | 0.43 |
| context pre-pass concept states | **0.62** | **0.63** |

- The bounce timing a context-dependent gate would need *is* available in the pre-pass states, and much less so in
  the input S1 and D's GateNet used.
- So the negative result is not a lack of information about the dynamics. The model's dependence pattern does not
  follow that information.

### 1.6 CD0 limitations

1. CD0 tests one dependence measure: the single-hop KL map, i.e. the value of slot i for slot j when everything else
   is visible.
   - A per-context graph chosen by a different criterion, e.g. directly by random-mask utility, is not tested.
   - The leaky-oracle result suggests this measure is a weak per-context selection criterion even without noise.
2. The maps use 2 samples per context. More samples would reduce the noise that defeats the per-context oracle.
   - But the rule asks whether *this* model's structure is exploitable at a reasonable estimation cost.
   - r = 0.05 leaves no sign that a modest increase in samples would recover a 1-nat effect.
3. It is one model class (D1 DENSE after RM-CE training), in one simulator in which the digits never interact.
4. The counterfactual pairs are 64 bases, and their visual changes are matched only roughly:
   - latent distance to the base: SAME 0.49, STRUCT 0.63, NUIS 1.06;
   - latent distance is regressed out.

## 2. CD1: does the proposed architecture recover context-dependent structure in the toy?

### 2.1 Setup (matrix §5.3 and the §5.4 erratum, fixed before any run)

- **Toy world.**
  - 12 slots × 8 values; c ~ N(0, I_8); regime r = argmax(c_1..c_4).
  - Groups of 3 slots share a value g ~ π_r; z = (g + δ_slot) mod 8 with probability 0.85, otherwise uniform.
  - **Positive toy:** a different partition per regime. The true graphs have 24 edges each, 70 edges in their union.
  - **Null toy:** one partition shared by all regimes, so context moves only the marginals. The total-variation
    distance between regime marginals is 0.34.
- **Model.** The gated single-hop plan forward in small: 2 layers, D 64, 109,592 parameters.
- **Gates.** Exactly k edges per context, straight-through, no price.
- **Training and evaluation.**
  - RM-CE objective, 2,000 steps, batch 256, AdamW lr 2e-3, seeds 40 and 41, CPU.
  - 2,048 fresh evaluation contexts × 8 masks.
  - Paired bootstrap over contexts.
- **Tests before the runs.** 6 groups, all pass (`cd1_tests.json`):
  - the multiplicative gate equals the real `log g` bias;
  - a closed edge leaks exactly 0;
  - every budget is exact;
  - the straight-through gate is binary and sends gradient to closed edges;
  - the pre-pass reads only the context;
  - the world's properties hold.
  - Fixed before the runs: the first leak test failed at 2.4e-7, because the attention max ran over closed keys.
- **Compute.** About 3.5 h wall in four CPU processes at 2 threads each; 0 GPU.

### 2.2 RM-CE per arm (nats per context; k = 24 unless stated; AUROC of the gate scores against the true graph)

| arm | pos s40 | pos s41 | null s40 | null s41 |
|---|---|---|---|---|
| DENSE | 15.21 | 15.45 | 14.74 | 14.74 |
| EMPTY | 22.66 | 22.68 | 22.57 | 22.53 |
| ORACLE (true graph of c's regime) | **14.79** | **14.86** | **14.76** | **14.73** |
| LCI (learned, context-independent) | 20.32 (AUROC 0.51) | 20.68 (0.51) | 21.25 (0.41) | 19.51 (0.59) |
| **LCD** (learned, from the context pre-pass) | **23.36 (0.51)** | **24.19 (0.50)** | 22.72 (0.50) | 24.49 (0.53) |
| LCD-shuf | 24.52 | 21.51 | 23.94 | 23.48 |
| LCI-PP (pre-pass as extra context; 114,520 parameters) | 21.24 | 20.15 | 20.00 | 17.01 |
| CNT | 21.06 | 20.77 | 21.43 | 20.13 |
| VIS | 19.96 | 19.88 | 19.89 | 18.08 |
| RAND-1 / 2 / 3 | 20.39 / 21.19 / 21.02 | 20.35 / 21.22 / 21.08 | 20.83 / 21.18 / 21.70 | 20.85 / 21.14 / 21.67 |
| LCI / LCD at k = 12 | 21.78 / 24.37 | 21.70 / 21.92 | 21.68 / 24.43 | 21.23 / 23.62 |
| LCI / LCD at k = 96 | 15.75 / 17.32 | 15.82 / 17.23 | 15.01 / 16.30 | 15.50 / 16.32 |
| test-time gate swap, LCD (Δ RM-CE) | 0.07 | −0.005 | 0.04 | −0.04 |

### 2.3 The fixed rule

| seed | AUROC(LCD) ≥ 0.9 | Δ(LCI − LCD) > 0, lower bound > 0 | null: \|Δ\| ≤ 10% of the positive effect; \|swap\| ≤ 10% of the positive swap | result |
|---|---|---|---|---|
| 40 | 0.513 ✗ | −3.04 [−3.17, −2.91] ✗ | not applicable: no positive effect ✗ | fail |
| 41 | 0.496 ✗ | −3.51 [−3.65, −3.37] ✗ | not applicable ✗ | fail |

**Verdict (fixed wording): NO-GO. Redesign the gate or the controls; no GPU request.**

### 2.4 What the controls showed (the user's question)

- **The toy is valid.**
  - Genuine context-dependent structure exists and is large: ORACLE − EMPTY is about 7.8 nats.
  - A per-regime graph of only 24 edges reaches DENSE.
- **Visibility: the control works.**
  - VIS beats LCI in **both** toys: by 0.36 / 0.80 nats (positive) and 1.36 / 1.43 nats (null).
  - A state-dependent gain therefore appears even where no context-dependent structure exists.
  - VIS correctly separates it from H-CD.
- **Density: the control works.**
  - At k = 96 the budget no longer binds (the union of the true graphs is 70 edges), and a fixed learned gate comes
    within about 1 nat of ORACLE (15.0–15.8).
  - A context-dependent gain is only measurable where the budget binds.
- **Random graph: the control works.**
  - RAND − LCI is +0.07 / −0.33 (positive) and −0.42 / +1.34 (null).
  - The learned context-independent gate is no better than a random graph, which exposes that the gate learned
    nothing.
- **Parameter count.** Equal for every arm except LCI-PP (+4.5%). No difference above is explained by parameters.
- **Specificity (LCD-shuf, gate swap, CNT): not validated.** These controls need a working LCD. LCD never learned
  context-dependent gates:
  - the swap effect is about 0 (|swap| ≤ 0.07);
  - LCD-shuf − LCD changes sign between seeds (+1.16 / −2.68 and +1.22 / −1.01).
  So whether these controls can separate specific from non-specific gating is still unknown.

### 2.5 Why the gates fail (post-hoc diagnostic, exploratory, `cd1_diag.json`; no rule uses it)

- **The signal.** A straight-through gate learns from ∂L/∂g. In a trained DENSE toy model, the gradient at the
  all-open graph identifies the true edges:
  - per context: AUROC 0.51–0.57;
  - averaged within a regime: 0.82–0.88 in the positive toy, and 0.50–0.51 in the null toy.
- **A plausible mechanism** (not established by this diagnostic):
  - with multiplicative gates, ∂L/∂g_ij at g = 1 is the gradient of edge ij's attention logit;
  - at a trained optimum that gradient is about 0 on average, whatever the edge is worth.
  - So the surrogate measures the value of *scaling* an open edge, not the cost of *removing* it.
- **A second failure.** LCD's pre-pass shares the trunk, and training the gate through it destabilizes the trunk:
  LCD is worse than EMPTY in all 4 runs at k = 24.
- **A redesign should therefore change the gate estimator.** Examples:
  - removal-based utility, i.e. finite differences or leave-one-out;
  - a relaxed top-k with annealing;
  - scores distilled from a measured per-context utility.
  It should also decouple the pre-pass from the trunk, and pass CD1 before any GPU request.

## 3. The user's questions

### 3.1 Does the current model contain exploitable context-dependent structure?

**No** (CD0, §1):
- the leak-free per-context oracle is about 3 nats *worse* than one global graph;
- the right context's oracle is no better than another context's;
- per-context deviations are not reproducible (r = 0.05 / 0.06);
- four cluster-specific graphs do not beat the global graph.

### 3.2 Does the proposed architecture recover it in the toy setting?

**No** (CD1, §2):
- the gate mechanism does not learn a graph at all: LCI ≈ random, AUROC ≈ 0.5 in both toys;
- the context-dependent variant is worse still.

The toy's structure is real and recoverable by an oracle, so the failure lies in the method, not in the toy.

### 3.3 Evidence for the hypothesis

1. **Total dependence tracks the dynamics.** A context's total leak-free dependence correlates with ground-truth
   determinism: Spearman −0.31 [−0.42, −0.19] and −0.13 [−0.25, −0.01]. The *amount* of dependence does follow the
   dynamics.
2. **The information exists.** The context pre-pass states contain the bounce timing a gate would need: held-out R²
   0.62–0.63, against 0.28 for GateNet's pooled input.
3. **Context-dependent sparse structure can be worth a lot where it exists.** In the toy, a 24-edge context-dependent
   graph reaches DENSE, while a learned fixed graph needed k = 96 (4× the edges) to come within about 1 nat of it.
4. **The gradient signal exists at the regime level.** In the positive toy, the regime-averaged DENSE gradient finds
   the true edges (AUROC 0.82–0.88).

None of these is a predictive gain from context-dependent *selection* in the real model.

### 3.4 Evidence against

1. **CD0's primary contrast has the wrong sign and is large:** −2.9 to −3.2 nats, CIs far below 0.
2. **Reliability is far below the preregistered 0.3:** r = 0.05 / 0.06. Two samples of the same context share only
   36–40% of their top-110 edges.
3. **The dependence pattern does not follow the ground truth.** It changes no more when a digit's future structure
   changes (STRUCT) than when only the view changes (SAME, NUIS): STRUCT − SAME = 0.003 [−0.022, 0.029] and
   0.008 [−0.016, 0.031].
4. **The exploitable variation is visibility (state), not context.** G-vis gains 1.5–4.2 nats with no context input.
5. **The simulator offers little structural variation.** 76% of contexts have both digits stochastic, and the digits
   never interact.
6. **The proposed gate method fails even on a toy built to reward it.**

### 3.5 Is the next experiment more valuable in the existing simulator or in the interacting-digits S4 domain?

**Not in the existing simulator, for context-dependent gates.**
- CD0 shows no exploitable per-context structure in this representation.
- The ground truth gives it little room: independent digits, and the structure varies only in which digit is
  uncertain and when.
- A CD2 here would spend GPU time to confirm a predicted null.

**S4 is the more informative domain in principle.**
- Interactions make the true dependence structure change with the context: which objects are close, and which will
  interact.
- That is exactly the variation H-CD needs and this simulator lacks.

**But nothing in S4 should run yet either.**
- The proposed method failed CD1. In S4 it would fail for the same reason, and an S4 null would be uninterpretable.
- The recommended order, all CPU first:
  1. redesign the gate estimator (§2.5);
  2. pass CD1 with the **unchanged** rule and the same toy;
  3. extend the toy with an interaction variant, if wanted;
  4. only then request S4 GPU time, with its own preregistration.
- S4 needs about 4 GPU-h, and 5.36 h remain under the 16 h cap. Choosing S4 consumes most of what is left.

**What the existing simulator can still answer cheaply: visibility (state-dependent) graphs.**
- Would a trained VIS-rule model keep the 1.5–4.2-nat predictive gain?
- That is a different hypothesis from H-CD and would need its own preregistration.
- Given "EMPTY generates as well as DENSE" in this domain, it has no generative payoff here either.

## 4. Files, tests, budget

| item | value |
|---|---|
| GPU used this session | 0.0085 h (benchmark) + 0.073 h (CD0 job) = **0.0815 GPU-h** |
| HRC ledger | 10.5558 → **10.6373 h** (main checkout's `results/hrc/gpu_ledger.json`); 5.36 h below the 16 h cap |
| CD1 GPU | 0 |
| new tests (CPU) | `cd0_tests.json` (9 groups) and `cd1_tests.json` (6 groups), all pass |
| earlier tests | reused, not rerun: no existing module was modified (new `cd_*.py` / `cd0_*.py` / `cd1_*.py` files only) |
| code | `hrc/cd_common.py`, `cd_gpu_bench.py`, `cd0_pairs.py`, `cd0_tests.py`, `cd0_dense_check.py` (GPU job), `cd0_cpu_verify.py`, `cd0_analyze.py`, `cd1_toy.py`, `cd1_tests.py`, `cd1_decide.py`, `cd1_diag.py` |
| results | `results/hrc/cd_design/`: `gpu_bench.json`, `cd0_gpu_job.json`, `cd0_results.json`, `cd0_cpu_verify_s40/41.json`, `cd0_tests.json`, `cd1_{pos,null}_s{40,41}.json`, `cd1_results.json`, `cd1_tests.json`, `cd1_diag.json` |
| tensors (not committed) | `runs/hrc/cd0/` (inputs, maps, graphs, RM-CE per unit), `runs/hrc/cd1/` (toy models) |
| documents | matrix §5.1–§5.4 (amendment, details, CD1 spec, erratum; all before data), PREREGISTRATION §10.5 and PROTOCOL note (D3 closed as NOT RUN), this report |

**Deviations and incidents, all before results:**
- The benchmark's first ledger entry went to the worktree's stale ledger copy. It was moved to the main ledger.
- Two benchmark launches aborted before producing numbers: autograd was left on, and out-of-memory errors were not
  recorded.
- The CD1 toy's marginal mechanism was corrected (§5.4).
- The CD1 attention max was restricted to open keys, after the leak test.
- The probes predict sorted first-bounce times, because digit identity is not visible.

**No GPU job is running; no further GPU work will start without approval.**

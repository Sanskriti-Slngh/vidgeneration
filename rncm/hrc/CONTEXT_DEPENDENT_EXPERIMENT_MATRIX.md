# Context-dependent selective dependencies: proposed experimental matrix

- **Status:** proposal (2027-01-01). Not approved; nothing implemented or launched. The reasoning is in
  `CONTEXT_DEPENDENT_DEPENDENCIES_DESIGN.md`.
- **Every stage needs separate approval.** The GO / NO-GO rules of CD0 and CD1 are fixed here, before either is run.
  CD2 and CD3 thresholds are proposals, to be frozen in their own preregistration before any of their data exist.
- **Notation:**
  - Δ(X − Y) = RM-CE(X) − RM-CE(Y), in nats per context, paired over contexts (positive means Y is better);
  - all CIs are paired bootstrap over contexts, 2,000 resamples;
  - every rule must hold at **both seeds** (40 and 41).

## 1. Stages

| stage | compute | question | GO if (fixed now for CD0 and CD1) | otherwise |
|---|---|---|---|---|
| **CD0** | CPU about 10 h; 0 GPU | does the trained D1 DENSE model contain exploitable context-dependent structure? | leak-free per-context oracle beats the global graph by ≥ 1.0 (CI lower bound > 0) **and** beats the shuffled-context oracle by ≥ 0.5 (CI lower bound > 0), at both seeds and the same ρ ∈ {0.10, 0.20}; **and** split-half reliability of per-context dependence r ≥ 0.3 | stop the direction: "no exploitable context-dependent structure in this representation" |
| **CD1** | CPU 1–2 h | can the method and controls tell real context-dependent structure from noise? | positive toy: LCD recovers the true graphs (AUROC ≥ 0.9) and beats LCI; null toy: LCD − LCI and the gate-swap effect within ±10% of the positive toy's effect | redesign the gate or the controls; no GPU request |
| CD-tools | CPU | dev3 pool, pair generator, top-k gate with context pre-pass, arms, tests | all CPU tests pass, including bit-for-bit reproduction of D1's fixed arms (reuse) | fix before any GPU request |
| **CD2** | GPU 1.5 h (minimal) to 2.0 h (full) | H-CD on real training | §3 | report the failing rule; no CD3 |
| **CD3** | GPU about 0.3 h | generative consequences | plan sensitivity shown first; then §3 G1 | stop if generation ignores plans |

## 2. CD0 detail (CPU, untrained, exploratory; model: D1 DENSE_s<seed>, RM-CE trained)

- **Contexts:**
  - rankings, clusters and the global graph from dev2 256..511;
  - evaluation on dev2 512..767;
  - both sets are disjoint from D1's primary set.
- **Masks:** S1's keyed RM masks (8 per context).
- **Leak-free dependence:** I_ij(c) estimated with codes sampled from the model's own plan prior given c (f22
  schedule), two independent samples. The map at the true codes z* is reported only as a labelled leaky upper bound.

| graph (k = round(ρ · 552)) | depends on | role |
|---|---|---|
| G-global: top-k of mean leak-free I over the ranking set | nothing | reference (fixed) |
| G-oracle(c): top-k of c's own leak-free I (sample 1; evaluated on z*) | c | upper bound for context-dependent selection |
| G-oracle-leaky(c): top-k of c's I at z* | c and its true codes | labelled leaky upper bound only |
| G-shuf(c): G-oracle of another evaluation context (fixed derangement) | the wrong context | specificity control |
| G-count(c): global ranking, with per-target counts taken from G-oracle(c) | count only | allocation control |
| G-cluster(c): K = 4 clusters of the ranking set (k-means on pooled context latents), top-k per cluster | cluster of c | discrete context dependence |
| G-vis(c, V): global ranking, restricted to visible sources, top-k per mask | V only | visibility control |
| DENSE / EMPTY | — | ceiling / floor |

- **Reported:**
  - RM-CE per graph;
  - Δ(G-global − G-oracle), Δ(G-shuf − G-oracle), Δ(G-count − G-oracle), Δ(G-global − G-vis);
  - retention for each;
  - split-half reliability: correlation over (c, i, j) of the two samples' deviations from the mean map;
  - the input check: linear probes predicting first-bounce times from (a) GateNet's pooled input h̄(c) and (b) the
    pre-pass concept states, with held-out R².

## 3. CD2 arms and proposed rules (to be frozen in a preregistration; both seeds, dev3 primary)

**Common to every arm:**
- initialized from SDd_s<seed>;
- frozen encoder;
- D1's objective, data stream, schedule and 1,000 steps;
- budget exactly k open edges per context (top-k by construction; no price, no Lagrangian);
- the ρ chosen from CD0, frozen before CD2.

| arm | graph | parameters beyond D1 | extra plan passes | hypothesis it tests / control it provides |
|---|---|---|---|---|
| MEAS | D0 measured, fixed | 0 | 0 | fixed measured reference (reuse D1 if reproduced bit-for-bit) |
| RANDB-1..3 | block-matched random, 3 draws | 0 | 0 | removes D's single-draw limitation |
| DENSE, EMPTY | all / none | 0 | 0 | ceiling / floor (reuse D1) |
| **LCI** | learned, context-independent (gate input = learned constant) | gate net | 0 | the best *learned* fixed graph; replaces D3 |
| **LCD** | learned, context-dependent (gate scores from the context pre-pass) | gate net | +1 | **H-CD** |
| LCD-shuf | as LCD, gate reads another context of the batch (train and test) | gate net | +1 | specificity (parameters and computation matched) |
| LCI-PP | learned context-independent graph; pre-pass states fed as extra context, not gates | gate net | +1 | extra computation or depth without selection |
| CNT | global ranking with LCD's per-context edge counts | 0 | 0 (uses LCD's counts) | count allocation without identity choice |
| LCDV (secondary) | as LCD, gate also reads V (mask pattern only) | gate net | +1 | state dependence; compared with a trained VIS rule |

**Proposed rules:**

| id | rule | failure condition |
|---|---|---|
| **P (primary)** | Δ(LCI − LCD) ≥ 0.5 with CI lower bound > 0 | not met at either seed: H-CD not supported |
| S1 | Δ(LCD-shuf − LCD) ≥ 0.5, CI lower bound > 0 | gain is not context-specific |
| S2 | Δ(LCI-PP − LCD) ≥ 0.25, CI lower bound > 0 | gain is extra computation, not selection |
| S3 | Δ(CNT − LCD) ≥ 0.25, CI lower bound > 0 | gain is count allocation |
| S4 | test-time gate swap worsens LCD by ≥ 0.5, CI lower bound > 0 | gates not used context-specifically |
| S5 | gate selectivity index (P-STRUCT − P-NUIS) > 0, CI lower bound > 0; alignment with DENSE's dependence change ρ > 0, CI lower bound > 0 | gates vary, but not with the prediction problem |
| S6 | LCD − LCI on held-out digit-pair contexts has the same sign, CI lower bound > 0 | gain tied to digit identity (nuisance) |
| N1 | det2 (determined futures): Δ(LCI − LCD) within ±0.25 | a gain where no dependence is needed points to an artefact |
| **H-CD supported** | P and S1–S5, both seeds | otherwise report which rule failed; no CD3 |
| G1 (CD3) | after plan sensitivity is shown: LCD − DENSE and LCD − MEAS LEGAL / VREF CI lower bounds ≥ −0.03 (non-inferiority, self- and cross-decoding) | any generative claim stays unlicensed |

**Metrics, every arm:**
- RM-CE (primary and per-|H|);
- f22-pattern CE;
- nominal and effective edges;
- gate Jaccard across contexts, and per-edge open-rate SD;
- gate decodability of bounce features versus digit classes;
- parameters, FLOPs per pass, passes;
- training-validation RM-CE against dev3 RM-CE;
- sample-versus-argmax agreement;
- video rec_full (decoder drift).

## 4. Compute (union GPU-h; basis: D1 measurements, see the design §9)

| item | runs / arm-seeds | GPU h |
|---|---|---|
| CD2 training, minimal: LCI, LCD, LCD-shuf, LCI-PP, CNT × 2 seeds | 10 | 0.81 |
| CD2 training, extra RANDB draws × 2 seeds (full only) | 4 | 0.30 |
| CD2 evaluation on dev3 (RM-CE, f22, gate swap, pairs), including the reused D1 arms | 18 (minimal) / 22 (full) | 0.45 / 0.55 |
| CD2 with 20% margin | | **1.5 (minimal) / 2.0 (full)** |
| CD3 plan sensitivity + generation (LCD, LCI, CNT + reused MEAS, DENSE, EMPTY; self + xdec) | 12 | 0.29 |
| **all stages** | | **≈ 1.8–2.3** of the 5.44 h left under the 16 h cap |

- CD0 and CD1 use no GPU.
- If either stops the direction, the GPU cost of this direction is 0.

---

## 5. Amendments written after approval, before any CD0 or CD1 data (2027-01-01)

Nothing in §1–§4 was changed. No threshold, hypothesis, context set or decision rule is changed by what follows.

### 5.1 HARDWARE AMENDMENT (CD0): plan passes on the GPU

- **What changes.** The original plan ran CD0 on CPU (§1, "CPU about 10 h; 0 GPU"). The user approved, on
  2027-01-01, running CD0's plan passes on the TITAN RTX:
  - one GPU job for both seeds;
  - at most 0.15 GPU-h and 8 GiB;
  - all arithmetic FP32;
  - keyed random draws on CPU;
  - graph construction, statistics, bootstrap and the GO decision on CPU.
  CD1 stays on CPU with its configuration unchanged.
- **Why the results are the same computation.**
  1. **Same estimator, fewer passes.** The dependence map is computed in 25 plan passes per context instead of the
     300 of `hrc_sd_eval.dep_info`. This is exact for the single-hop gated plan prior: concept query j reads only
     the context, its own token and the constant value tokens, so "slot i hidden for target j" needs only i's *value*
     token hidden and j's *own* token hidden (`hrc/cd_common.fast_dep_info`). Check on 4 contexts:
     - max |Δ| 1.8e-6 nats, identical top-110 graphs;
     - repeated as a CPU test before the run (`results/hrc/cd_design/cd0_tests.json`).
     This is what reduced the CPU estimate from about 10 h to 1.8 h; it applies to any device.
  2. **FP32 on both devices.** Every plan pass runs with autocast off (`cd_common.plan_forward_split`), and Turing
     has no TF32. Contexts are encoded once, on CPU, in FP32, and the *same* tensors are the GPU job's inputs.
  3. **Device-independent randomness.** torch's CUDA and CPU generators give different streams for one seed, so the
     keyed orders and Gumbel noise of the f22 sampler are always drawn by CPU generators (`cd_common.sample_prior`).
     The prior samples are then identical on both devices unless the logits differ at a near-tie.
  4. **Benchmark** (`results/hrc/cd_design/gpu_bench.json`; 16 dev2 contexts 512..527, DENSE_s40, identical
     inputs):
     - z* and prior samples 100% identical;
     - maps max |Δ| 5e-6 nats; top-55 and top-110 graphs identical in 16/16 contexts and globally;
     - RM-CE max |Δ| 1e-4 nats, against decision margins of 0.5 and 1.0 nats.
  5. **Verified again at full size.** A CPU re-computation (`hrc/cd0_cpu_verify.py`) repeats the GPU job's prior
     samples and leak-free maps for all 256 ranking and 256 evaluation contexts of both seeds, and RM-CE on a
     64-context subset under every graph, from the same inputs. It records:
     - sample agreement;
     - map differences;
     - top-55 / top-110 edge swaps per context and in the global graph;
     - RM-CE differences.
     If any GO-relevant graph differs, the CPU graphs are re-scored, and both outcomes are reported.
- **Budget guard.** The job stops itself at 0.145 h of wall time, saving every completed output. The ledger is the
  main checkout's `results/hrc/gpu_ledger.json`.

### 5.2 CD0 implementation details (fixed now; §2 leaves them open)

- **Models:** `runs/hrc/sd_d/gen_DENSE_s40`, `gen_DENSE_s41` (D1, RM-CE trained, dense graph).
- **Prior samples:** f22 schedule with keys 85_001 (sample 1) and 85_002 (sample 2), per context id.
- **Global graph:** top-k of the mean leak-free map over the 256 ranking contexts and **both** samples.
- **Shuffle:** a fixed derangement of the evaluation contexts (numpy seed 85_100).
- **Clusters:** standardized pooled context latents (mean over the 8×8 grid: 64 channels × 5 frames = 320
  dimensions); k-means K = 4 (10 restarts, seed 85_200) on the ranking set; per-cluster graph = top-k of the
  cluster's mean map; evaluation contexts go to the nearest centroid.
- **G-vis:** the global score restricted to edges with a visible source, top-k per (context, mask), or all of them if
  fewer exist. G-vis-eff (visible source **and** hidden target) is a secondary variant.
- **RM-CE:** per context, the mean over its 8 S1 masks. Δ and CIs come from `hrc_sd_eval.boot` (2,000 paired
  resamples over the 256 evaluation contexts, seed 0).
- **"Beats by ≥ x with CI lower bound > 0"** means: the point estimate is ≥ x **and** the 95% CI lower bound is > 0.
- **Retention** = (EMPTY − X) / (EMPTY − DENSE).
- **Reliability:**
  - deviations d_s(c, i, j) = I_s(c, i, j) − Ī(i, j), with Ī the mean map over the evaluation contexts and both
    samples;
  - r = Pearson correlation of d_1 and d_2 over all (c, i ≠ j);
  - must be ≥ 0.3 at **both** seeds;
  - the ranking set's r and Spearman's ρ are secondary.
- **Input check:**
  - ridge probes (λ by 5-fold CV on the ranking set, features standardized) fitted on the ranking set and tested on
    the evaluation set;
  - targets: both digits' first-bounce times (0..11);
  - features:
    - (a) h̄(c), GateNet's pooled input;
    - (b) the pre-pass concept states (EMPTY graph, all slots hidden);
    - (c) the pooled context latents, as a reference;
  - held-out R², averaged over the two digits.
- **Counterfactual pairs** (user request: predictive versus ground-truth dependence):
  - 64 base contexts, simulated with `simcoupled.simulate` from numpy seed 85_300, MNIST test glyphs, training-mode
    class pairs;
  - per base, three variants:
    - **P-NUIS:** same state and noise table, both glyphs replaced by glyphs of other classes;
    - **P-SAME:** a small kinematic change to one digit (initial position shift within ±4 px and/or a velocity
      change of ±1 per axis) that leaves both digits' first-bounce times and the context's bounce count unchanged;
    - **P-STRUCT:** a change drawn from the *same* proposal that moves that digit's first bounce by ≥ 3 frames or
      into or out of the window, with the other digit unchanged.
  - SAME and STRUCT come from one proposal distribution so that their visual change is comparable; the latent
    distance is also regressed out.
  - Measured on DENSE's leak-free maps (both samples):
    - excess change E = cross-context distance − within-context (sample 1 versus sample 2) distance;
    - distances: 1 − Jaccard of top-110 graphs, and L1 between normalized maps.
  - Expected if dependence tracks the dynamics: E_STRUCT > E_SAME ≈ E_NUIS ≈ 0.
  - Paired bootstrap over bases. **Exploratory:** no GO rule uses it.
- **Also reported (exploratory):** Spearman correlation between total leak-free dependence and the ground-truth
  number of determined frames, over the evaluation contexts.

### 5.3 CD1 specification (fixed now, before any CD1 run; CPU only)

- **Toy world.**
  - 12 categorical slots, 8 values each; a context vector c ∈ R^8 ~ N(0, I); regime r = argmax(c_1..c_4).
  - **Positive toy:**
    - each regime has its own partition of the 12 slots into 4 groups of 3 (partitions drawn once, seed 86_000);
    - within a group, the slots share a value g ~ U{0..7}: z = (g + δ_r,slot) mod 8 with probability 0.85,
      otherwise uniform;
    - the true graph of regime r: i → j iff i, j share a group (24 directed edges);
    - the offsets δ also depend on r, so context moves the marginals too.
  - **Null toy:** the same, except that **one** partition is used in every regime. The offsets (marginals) still
    depend on r.
- **Model.** The real architecture's gated single-hop plan forward, in small:
  - 4 context tokens from c; 12 concept queries (own token = code embedding or [MASK]); constant value tokens;
  - 2 layers, D 64, 4 heads;
  - query j reads the context tokens, its own token and value tokens u_i weighted by g_ij. The gate is applied
    multiplicatively to the unnormalized attention weights, which equals the real `log g` bias for binary g and
    keeps a gradient at g = 0.
- **Gates:**
  - exactly k open edges per context (top-k by construction; no price, no Lagrangian);
  - straight-through estimator with a sigmoid surrogate;
  - scores s_ij = (W_q h_j) · (W_k h_i) / √d + b_ij.
- **Objective:** RM-CE, |H| ~ U{1..12}, loss 12/|H| Σ_{j∈H} CE.
- **Training:**
  - fresh samples every step (infinite stream), AdamW lr 2e-3, batch 256, 2,000 steps, the same for every arm;
  - training seeds 40 and 41.
  - Evaluation: 2,048 fresh contexts, 8 fixed masks each, true codes.
- **Arms** (k = 24, the true edge count, unless stated):

  | arm | control for |
  |---|---|
  | DENSE / EMPTY | ceiling / floor |
  | ORACLE (the true graph of c's regime) | reference |
  | **LCI**: gate states are learned constants (the same gate network) | context-independent learned graph |
  | **LCD**: gate states from the context-only pre-pass (EMPTY graph, all slots hidden) | H-CD |
  | LCD-shuf: the gate reads another context of the batch (train and test) | specificity |
  | LCI-PP: pre-pass states added as 12 extra context tokens; gates as LCI | extra computation and parameters |
  | CNT: LCD's mean scores as a global ranking, LCD's per-context per-target counts | count allocation |
  | VIS: LCI's scores as a global ranking, top-k among visible sources per mask | visibility |
  | RAND-1..3: fixed random graphs | random graph |
  | LCI and LCD at k = 12 and k = 96 | density (at k = 96 the union of all regimes' true edges fits) |

  - Parameter counts and pre-pass use are reported per arm.
  - Test-time gate swap: LCD (and LCI) evaluated with another evaluation context's gates (fixed derangement).
- **CD1 GO rule (§1) as applied** (the wording "within ±10% of the positive toy's effect" is read as a magnitude
  bound; written before any run):
  1. positive toy, both seeds:
     - AUROC of LCD's per-context scores against the true graph of c's regime, averaged over evaluation contexts,
       ≥ 0.9;
     - Δ(LCI − LCD) > 0 with CI lower bound > 0;
  2. null toy, both seeds:
     - |Δ_null(LCI − LCD)| ≤ 0.1 · Δ_pos(LCI − LCD) of the same seed;
     - |swap_null| ≤ 0.1 · swap_pos, where swap = RM-CE(LCD, swapped gates) − RM-CE(LCD).
- **Secondary (no rule):**
  - LCD − LCD-shuf, LCD − CNT, LCD − LCI-PP, LCD − VIS and LCD − RAND, in both toys;
  - the density series;
  - the AUROC of LCI and LCD-shuf.

### 5.4 Erratum to §5.3 (2027-01-01, before any CD1 run; no rule or threshold changed)

- **The flaw.** §5.3 said the regime-dependent offsets δ "move the marginals". They do not: with g ~ U{0..7},
  (g + δ) mod 8 is uniform whatever δ is. As written, context would have changed the *conditionals* of the null toy,
  not its marginals, contrary to the design's null ("one fixed graph, context effects on marginals only").
- **Corrected toy world (both toys):**
  - δ_slot is fixed per slot, the same in every regime;
  - the shared group value is drawn from a regime-specific distribution: g ~ π_r, with π_r ~ Dirichlet(1, …, 1)
    drawn once (seed 86_000);
  - context therefore moves the marginals in both toys.
- **The positive and null toys differ only in the partition:** one per regime versus one shared.
- Everything else in §5.3 is unchanged: arms, training, evaluation and the GO rule as applied.

## 6. Outcomes (2027-01-01; full record in `CD0_CD1_DECISION_REPORT.md`)

- **CD0: STOP.** "No exploitable context-dependent structure in this representation."
  - Δ(G-global − G-oracle) is −2.9 to −3.2 nats at both seeds and both densities.
  - Δ(G-shuf − G-oracle) is 0.08–0.30, with CIs spanning 0.
  - Reliability r = 0.048 / 0.060.
  - GPU 0.073 h, peak 5.32 GiB; the CPU re-computation gives the same decision.
- **CD1: NO-GO.** "Redesign the gate or the controls; no GPU request."
  - AUROC(LCD) is 0.513 / 0.496.
  - Δ(LCI − LCD) is −3.04 / −3.51.
  - LCI is no better than random graphs.
- CD2 and CD3 are not requested.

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

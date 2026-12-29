# Paper preparation: motivation, method, architecture, findings by evidence level

*Started 2026-12-28 at the PPL-4 launch, alongside it. Numbers come only from committed result files.*
- **Status codes:** as in `RESULTS_CLAIMS.md`.
- **Evidence levels:**
  - **established**: a preregistered rule, both seeds, dev pools;
  - **exploratory**: a secondary or descriptive measure, or a post-hoc reading;
  - **hypothesis**: not tested.
- PPL-4 results are in (2026-12-29, `study3/ppl4/REPORT_PPL4.md`); the former [PENDING] slots are filled below.
- Nothing here is a confirmation-pool result; confirm3 is sealed.

## 1. Motivation (for the introduction)

1. **Goal.** Generate video whose futures are lawful, diverse and correctly identified, through *learned hierarchical
   representations*. Two candidate ways to give a generator such a representation:
   - a fixed coarse-to-fine token hierarchy (G-HIER);
   - a learned discrete plan latent sampled first (the plan arms).
2. **Why a plan latent.** A plan is a small set of discrete decisions (20 slots × 1,024 codes) drawn before the
   realization. In principle it can:
   - coordinate the whole future;
   - be compressed or allocated, i.e. carry fewer slots when fewer decisions matter;
   - be revised.
   None of these is useful unless the plan can be **sampled well from the context**.
3. **The problem we document.** A VQ plan latent learns plans that are highly informative when encoded from the true
   future, but its prior cannot sample them:
   - G-LAT ORACLE precision equals G-HIER's (0.53), while its PRIOR precision is 0.17–0.19;
   - the prior barely uses the context (r_ctx 0.01–0.03).
   That gap between **encodable** and **sampleable** representations is the paper's subject.
4. **Contribution so far.** A sequence of preregistered, matched interventions that localizes the gap:
   - not the plan sampler (F2);
   - not prior capacity (PPL-2 Stage I);
   - not a rate objective (PPL-2 A);
   - partly a straight-through **gradient pathway** through which the prior shapes the encoder (PPL-3; harmful for VQ,
     neutral for a categorical posterior);
   - PPL-4 tests the next two bundled factors: code selection and the prior target.

## 2. Methodology (summary for the methods section; full text in `METHODS_DRAFT.md` and `METHODS_PPL2_DRAFT.md`)

- **Environment.** A coupled-digit simulator with a known law over futures: 36 outcome cells per wall contact. This
  makes legality (precision), coverage (COV / ceiling), identity (IDN) and coordination (κ_T) measurable against ground
  truth.
- **Discipline.** Every tier was preregistered before its outcomes:
  - margins fixed in advance;
  - paired context bootstrap (10,000 resamples);
  - Holm within families;
  - a claim must hold at both generator seeds (40, 41);
  - sealed confirmation pools (confirm2, confirm3, Study 1 final);
  - hard GPU-hour caps with an interval ledger.
- **Matched-pair design.** Each intervention changes one mechanism and holds the rest bitwise fixed. This is tested:
  - forward identity;
  - gradient routing;
  - RNG and data identity;
  - production-pipeline equivalence, e.g. PPL-3 T1–T7 and PPL-4 T1–T9.
- **Evaluation.**
  - Sampled-plan generation, PRIOR: the plan is drawn from the prior, then realized. This is the outcome for video
    quality.
  - Diagnostics:
    - ORACLE (the posterior plan of the true future);
    - SHUF (another context's plan);
    - VALID (plans of other valid futures);
    - direct context dependence;
    - prior–posterior mismatch;
    - plan utilization;
    - inference cost (generator calls, FLOPs, latency).

## 3. Architecture diagrams

### 3.1 Plan-latent generator (G-LAT family; AOGenS, 8 layers, width 320)

```mermaid
flowchart LR
  subgraph Train["training (posterior path)"]
    X["true future codes x (340 tokens)"] --> ENC["posterior encoder: 20 queries cross-attend to x (+ pooled context)"]
    CTX["context c (frames 0-4, 320 tokens)"] --> ENC
    ENC --> F["features f (20 x 32, unit norm)"]
    F --> SEL{"code selection: argmin cos | sample k ~ q"}
    CB[("EMA codebook 1,024 x 32")] --> SEL
    SEL --> Z["plan z = 20 codes (STE)"]
  end
  subgraph Gen["one transformer: [context | plan slots | video tokens]"]
    Z --> REAL["realization rows: masked video tokens given c, z"]
    Z -. "prior rows: plan slots hidden / visible (blocked: sg)" .-> PRIOR["prior head: p(z_hidden | c, z_visible)"]
    CTX --> REAL
    CTX --> PRIOR
  end
  PRIOR -->|"target: hard id | soft sg(q)"| LS["prior loss"]
  REAL --> LR["realization CE"]
```

### 3.2 Sampling (every plan arm: 8 generator calls)

```mermaid
flowchart LR
  C["context c"] --> P1["prior: 20 plan slots in 4 passes (1+3+5+11)"]
  P1 --> R1["realization: 340 tokens in 4 passes (cosine schedule)"]
  R1 --> V["decoded future frames 5-14"]
```

### 3.3 The tiers as one decomposition of the PRIOR-precision gap

```text
G-LAT-40 (VQ, open path)          0.22 / 0.21
   | PPL-3: block the prior-fitting gradient into the encoder          +0.09 / +0.10   (established, VQ family)
LAT40SG = AH (VQ, blocked)        0.31 / 0.31
   | PPL-4: sample + soft (SS)                                          +0.13 / +0.07   (established: simple effect S+)
   |        selection alone (SH) +0.04 / +0.03 (U); soft target alone (AS) +0.02 / +0.01 (L)
SS (VQ, blocked, sample + soft)  0.44 / 0.39   (ORACLE 0.67 / 0.65)
   | not varied: STE form, codebook timing / feed, learned kappa         (hypotheses only)
C0 (categorical, blocked)         0.44 / 0.42
   | remaining to the no-plan / fixed-hierarchy references
G-FLAT 0.52 / 0.50        G-HIER 0.54 / 0.53
```

## 4. Findings by evidence level

### Established (preregistered rule, both seeds)

- **E1.** Override composition makes a multiscale tokenizer usable for coarse-to-fine generation (R1; replicated
  H3-0).
- **E2.** G-HIER's coarse draw coordinates future motion: κ_T 0.38 / 0.33 (R2).
- **E3.** G-LAT's deficit is its prior, not its realization or sampler:
  - ORACLE equals G-HIER;
  - order and schedule have no effect (F1);
  - a dedicated prior recovers ≤ 0.10 of the gap (PPL-2 Stage I).
- **E4.** The rate objective does not improve sampled-plan precision (PPL-2 factor A, P1 not found).
- **E5.** Blocking the prior-fitting gradient through visible plan tokens:
  - raises VQ-plan PRIOR precision by 0.09 / 0.10, COV by 0.16 / 0.20 and the plan's information (ORACLE 0.46 → 0.67);
  - for a categorical plan, precision and COV are equivalent (L), though identity and the posterior plan still
    degrade when the path is open;
  - the effect is family-dependent (interaction S−; branch 3; PPL-3).
- **E6 [PPL-4].** On the blocked VQ plan, sampled code selection with a soft prior target raises PRIOR precision
  by +0.125 / +0.073 and COV by +0.055 / +0.053 (S+), recovering 95% / 73% of the gap to C0. Levels A, B and C are
  not met: single factors are below the margin at s41, ORACLE drops at s41, and every cell is below G-FLAT and G-HIER.

### Exploratory

- **X1.** The categorical posterior's gain over G-LAT (+0.20–0.22) and its decomposition: the path accounts for
  41% / 50% from the VQ side and 2% / −8% from the categorical side; the blocked residual is 0.13 / 0.10.
- **X2.** The shortcut account: the open path teaches the prior to predict plan tokens from other plan tokens instead
  of the context.
- **X3.** Nested-dropout ordering: concentrated, partly redundant slots; the first PRIOR slot is not demonstrably
  special (R5).
- **X4.** The VQ posterior's plans have inter-slot dependencies (D 1.0–1.4) that a slot-factorized prior cannot
  represent; the categorical posterior's plans have none.
- **X5.** Pre-existing implementation detail (found 2026-12-28 while writing the PPL-4 tests; affects G-LAT-40 and
  LAT40SG, kept unchanged for matching): the training-time validation forward runs in training mode, so 256 dev2
  validation features enter the EMA codebook 15 times per run, with no generator training on them. It should be
  disclosed. It is not expected to change any comparison, because every lat40 arm has it.

- **X6 [PPL-4].** Under sampled selection, the plan's information sits in code neighborhoods (VALID hit rate
  0.07–0.08, ORACLE 0.61–0.67). With a hard target, sampling weakens the prior's context use (KL m0 1.27 / 1.13);
  the soft target restores it (1.85 / 1.58). One reading is a train/test match between prior samples and realizer
  inputs; it is not tested.
- **X7 [PPL-4].** SS reaches C0's sampled precision (−0.006 / −0.027) with ORACLE 0.672 / 0.649. Level B still
  fails: ORACLE drops by 0.037 vs AH at s41.

### Hypotheses (not tested)

- ~~**H1.** The remaining categorical-vs-VQ gap lies in code selection and/or the soft prior target [PPL-4 tests this].~~
  **[PPL-4]** Tested. Together they recover 73–95% of it (E6). Neither alone reaches the margin at both seeds
  (Level A not met), so the attribution to a single factor stays unresolved.
- **H2.** If PPL-4 leaves a residual: the STE form, the codebook timing and feed, or the learned κ. Untested; no
  attribution will be made.
- **H3.** Compact or revisable plans improve efficiency or control. No evidence yet; compact planning was deferred.

### Not supported or not claimed

- No plan arm exceeds G-FLAT or G-HIER on sampled generation. The best, CAB, is 0.04–0.07 below them in precision.
  No superiority claim is made unless PPL-4 Level C "exceeds" holds.
- No efficiency claim is made: the matched-call comparison was not run.

## 5. PPL-4 slots in the results section (filled 2026-12-29: `REPORT_PPL4.md` §§2–4, `results/s3/ppl4/p4_tables.md`)

- **Levels A / B / C** (`PROTOCOL_PPL4.md` §4.2): reported verbatim from `p4_analysis.json`.
- **Absolute table** (both seeds): CAB, C0, AH, AS, SH, SS, G-FLAT and G-HIER, for precision, COV, IDN, spread and
  ORACLE.
- **Factorial:** selection, target and interaction statuses; shares of R = C0 − AH.
- **Mechanism figures:**
  - prior–posterior mismatch (postq KL(q ‖ p), CE of the own plan) by cell;
  - context dependence (KL at m = 0, 1, 8);
  - plan utilization (live codes, pooled entropy);
  - training curves (loss_s, q entropy, P(selected = argmin)).

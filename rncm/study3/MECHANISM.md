# Study 3, Phases 2 and 3: mechanism designs

Nothing here has been run. Compute is in COMPUTE.md, staging in ROADMAP.md, rules in PREREG_DRAFT.md.

---------------------------------------------------------------------------------------------------------------------
# Phase 2: isolating the A_ovr mechanism

## 2.1 What is being isolated
Study 2's A → A_ovr switch changed five things at once (ARMS.md §3). Factor definitions are relative to the actual code:
A (`ncm_mac/src/tokenizer.py::MultiscaleResidualVQ3D`) and A_ovr (`study2/tok2.py::OverrideGridTok`).

| factor | − level (A's choice) | + level (A_ovr's choice) |
|---|---|---|
| **F1 composition** | residual: level g quantizes Down_g(sg z − Σ_{h<g} c_h), c_h = Φ_h Up e_h | full latent: level g quantizes Down_g(z) |
| **F2 combination** | fixed: Σ_g c_g (residual) / mean_g c_g (full latent) | learned 1×1×1 fusion W·[c_0; …; c_3], **initialized to the fixed combination** |
| **F3 nested level dropout** | off: the decoder always sees all levels | on: per sample w.p. 0.5, levels > k (k ~ U{0, 1, 2}) replaced by learned [DROP]_g maps (zero-initialized) |
| **F4 per-level objective** | off: only the final combination is pulled to sg z | on: every level's own approximation is pulled to sg z (residual: the prefix sum Σ_{h≤g} c_h, as A; full latent: c_g, as A_ovr) |
| **F5 encoder gradient** | single straight-through on the final combination: z + sg(ẑ − z), commitment β‖sg ẑ − z‖² | per level: u_g = Down_g(input with gradient), u_g + sg(q_g − u_g), commitment β Σ_g ‖u_g − sg q_g‖² |

**Fixed in every run (verified against the code before launch; unit-tested):**
- A's grids (1,2,2) / (1,4,4) / (4,4,4) / (4,8,8) and 1,024 codes per level, so 340 tokens.
- EMA codebooks, data initialization and dead-code restart (threshold as A).
- Φ convs, conv encoder / decoder backbone, BCE reconstruction weight.
- Tokenizer data Source(10_000 + s) for 400k videos; AdamW 4e-4, cosine, 2% warm-up.
- Generator AOGen 12.63M, Study 2's 240k recipe with generator seed 40 + s.

Parameter differences are ≤ 16.7k (+0.3%) and are tabulated per run.

**Two implementation canonicalizations** are needed so that every factor combination is well defined:
1. Nested dropout is per sample, not per batch. A truncates once per batch.
2. Dropped levels use [DROP] maps in every F3-on run. A truncates the sum.

The canonical A, "A-can" (−, −, +, +, −), therefore differs slightly from Study 1's A. **Exact Study 1 A and exact Study 2
A_ovr are both re-run as anchors**, so the effect of canonicalization is itself measured. A-can vs exact A is a planned
contrast.

## 2.2 Design: 2^(5−1) resolution V half-fraction, I = ABCDE, plus anchors and published-style baselines
Sixteen runs. All five main effects and all ten two-factor interactions are estimable. Each is aliased only with a
three-factor interaction, assumed negligible. That assumption is stated, not tested, within 72 h.

| run | F1 comp. | F2 comb. | F3 drop | F4 per-level | F5 STE | note |
|---|---|---|---|---|---|---|
| 1 | res | fixed | off | off | per-level | |
| 2 | full | fixed | off | off | single | |
| 3 | res | learned | off | off | single | |
| 4 | full | learned | off | off | per-level | |
| 5 | res | fixed | on | off | single | |
| 6 | full | fixed | on | off | per-level | |
| 7 | res | learned | on | off | per-level | |
| 8 | full | learned | on | off | single | |
| 9 | res | fixed | off | on | single | |
| 10 | full | fixed | off | on | per-level | |
| 11 | res | learned | off | on | per-level | |
| 12 | full | learned | off | on | single | |
| 13 | res | fixed | on | on | per-level | |
| 14 | full | fixed | on | on | single | |
| 15 | res | learned | on | on | single | |
| 16 | full | learned | on | on | per-level | **= A_ovr** (exact Study 2 code) |
| 17 | res | fixed | on | on | single | **A-can** (anchor; outside the fraction because A and A_ovr differ in 3 factors) |
| 18 | — | — | — | — | — | **exact Study 1 A** (anchor, new seed) |
| 19 | residual, VAR-exact | | | | | **R-pub**: one shared 1,024-code codebook across levels; Φ blend γ = 0.5; VAR loss; stochastic quantizer depth (per-sample truncation, p = 0.5, as InfinityStar). The strongest published-style residual baseline at this token budget. |
| 20 | full latent, FlexVAR-style | | | | | **G-Flex**: shared codebook; each level decoded on its own (per-level BCE through the shared decoder); final decode from the finest level only, so coarse levels are generation scaffolding. 72 h tier. |

## 2.3 Outcomes
**Primary (generation; Study 2 metrics and pools):**
- ILL and COV / ceiling on dev2 with the fwd2 sampler (2,048 contexts; COV 256 × 16).
- DET on det2 (512).

**Secondary:** IDN, FVD, sharpness.

**Mechanistic** (per run; GPU cost included in COMPUTE.md):
- **M1 reconstruction:** full-code PSNR; PSNR of every decodable prefix; mean-video baseline.
- **M2 decoder-side cross-level error propagation:** on real code sets (det2), replace level g by (i) random codes,
  (ii) the same level of another video, (iii) the nearest-neighbour code in its codebook. Measure ΔPSNR and Δ tracked
  position error for g = 0..3.
  - Prediction: residual composition makes coarse errors persist in the decode; full latent with fusion lets finer
    levels limit them.
- **M3 override index:** decode (G0–G1 of video i, G2–G3 of video j). The tracked trajectory is scored against i and j.
  The share of contexts following j is how much finer levels override coarser ones; a share near 0.5 with high
  illegality is incoherent mixing.
- **M4 generator-side propagation:** D1's corruption series at k = 1 (crand / cnat, ρ ∈ {0.1, 0.25, 0.5}), using the
  existing d1_coarse.py code. Slope of ΔDET against ρ.
- **M5 predictability and progress:**
  - per-level CE gain (unigram entropy − CE) at 60k / 120k / 240k generator videos;
  - ILL / DET on 512 dev2 contexts at each checkpoint, which gives learning curves.
- **M6 within-group dependence:** fwd1 − fwd2 − fwd4 sampler gap in ILL. A large gap means strong within-group
  dependence (total correlation).

## 2.4 Analysis
1. **Run-level linear model.** Y_r = β_0 + Σ_f β_f x_{rf} + Σ_{f<f'} β_{ff'} x_{rf} x_{rf'} + ε_r, with x ∈ {−1, +1}.
   - Effects are contrasts (2β).
   - Within-run uncertainty from per-context bootstraps is small next to seed variance, so inference uses run-level
     error:
     - **36 h tier (one replicate):** Lenth's pseudo standard error over the 15 contrasts, cross-checked against the
       seed SD from the anchors (A-can / exact A / A_ovr each have ≥ 2 seeds). The larger of the two is used.
     - **72 h tier:** a second seed of a balanced 8-run quarter of the fraction (I = ABCDE = ABC) gives pure error with
       8 df. A full second replicate (16 df), which would also test the negligible-three-factor-interaction assumption,
       does not fit in 72 h (COMPUTE.md §4).
2. **Adjusted for reconstruction.**
   - The same model with PSNR_full (centred) added as a covariate. Both the unadjusted and the adjusted F1 effects are
     reported.
   - PSNR is post-treatment, so the adjusted effect is the part of F1 *not linearly mediated by reconstruction*. It is
     not a causal "controlled direct effect" without further assumptions, and this is stated.
   - Supporting evidence from Study 2: reconstruction and generation were not monotone. B_flat had the best PSNR (29.3)
     and a mediocre generator (ILL 0.77); A_ovr (23.5) was the best generator.
3. **Training progress.**
   - The F1 effect at 60k / 120k / 240k and on the area under the ILL curve.
   - If F1's effect shrinks with videos, it is a convergence-speed effect. A 480k continuation of the four F1 × F2 corner
     runs would test the asymptote. It is outside the 72 h plan and requested only if this pattern appears.
4. **Decision rules** (fixed now):
   - **Effect supported:** |contrast| ≥ MES and its 95% CI excludes 0.
   - **Equivalent:** the CI lies inside ±MES.
   - **Inconclusive** otherwise.
   - **MES:** ILL 0.05; COV / ceiling 0.05; DET 10% of the grand mean.
   - **Holm** over 5 main effects × 2 primary metrics (ILL, COV/ceiling). DET and the two-factor interactions are
     secondary, with Holm within each family.
5. **Generator failures** (gate G3 flags) are kept in the analysis as properties of the arm after one seed retry
   (gates.py). Excluding them would hide exactly the residual-composition effect under test.

## 2.5 Expected results and failure interpretations
- **Expected, the working hypothesis from Study 2:** F1 (full latent) has the largest main effect on ILL and COV, with
  an F1 × F2 interaction (fusion matters more for full latent), and M2/M3 show smaller coarse-error propagation for
  full latent.
- **Alternative outcomes and what they would mean:**
  - **F1 null and F4 or F5 large:** the gain came from per-level supervision or gradient paths, not composition.
    Study 2's "composition" reading is wrong.
  - **F1 effect present but entirely explained by PSNR:** full latent helps by reconstructing better at this budget, a
    capacity / optimization effect. Not a generation-specific mechanism.
  - **F1 effect only at 60k–120k:** faster generator learning, not a better asymptote.
  - **R-pub ≥ A_ovr:** the published residual recipe closes the gap, and A's poor generator was a weak baseline.
  - **A-can ≠ exact A:** the canonicalizations matter. Anchors, not the fraction, are then the reference for "A".

---------------------------------------------------------------------------------------------------------------------
# Phase 3: uncertainty coordination (central investigation)

## 3.1 Question and competing explanations
Study 2 observed the following, with the corrected reading from PHASE0_AUDIT.md:
- Hiding the coarse prefix leaves deterministic accuracy unchanged but lowers coverage and spread.
- A random prefix restores spread but costs precision.
- On Study 1 A and B, part of the masked effect arises with **in-distribution** masks only.

The five explanations to separate:

| | explanation | what it predicts |
|---|---|---|
| A | coarse tokens carry information about **which** future | a trained coarse prefix predicts the event outcome; between-prefix variance of events ≫ within; a matched *learned non-hierarchical* latent does no better than coarse codes, and trained shared noise does worse in precision / calibration |
| B | **any** shared source of randomness coordinates later predictions | trained shared noise ≈ coarse codes on coverage, precision and calibration; coarse content is incidental |
| C | masking distribution shift | a generator trained on the masked-prefix pattern shows no masked-vs-gen gap |
| D | inconsistent decoder inputs | decoding masked samples with a consistent prefix removes most of the gap |
| E | extra intermediate computation | a flat-order generator with the same passes and commitment rounds matches the hierarchical one |

## 3.2 Shared setting
- **Tokenizer:** frozen A_ovr (Study 2, seed 0) for the 12 h tier. A second tokenizer (A-can, residual) in the 36 h
  tier tests composition × coordination.
- **Generators:** AOGen (12.63M), Study 2's 240k recipe, seeds 40 + s.
- **Compute matching:** every generator has the same steps, batch, sequence length within +6% (extra latent tokens) and
  sampler passes.
- **Evaluation pools:** dev2 (decisions) and det2 (determined futures). A **dev3-ev** event-annotated pool is built
  (seed chosen at approval; §3.6). The sealed pools (Study 1 final, confirm2) and the new sealed confirm3 are not
  touched until the final confirmatory run.

## 3.3 Generator arms
Notation: S is the **shared early variable**, sampled first. R is the realization, the remaining code tokens.

| arm | S | how S is trained to be *used* | sampling | tests |
|---|---|---|---|---|
| **G-HIER** | G0 ∪ G1 (20 coarse code tokens, decoded) | standard masked CE (`train_masks`) | fwd: S then G2, G3 | reference |
| **G-FLAT** | the first 20 tokens committed, at random positions | any-order masks only; uniform random order at sampling | random order, same number of passes and commitment rounds (4 rounds for fwd1-matched, 8 for fwd2-matched) | E: is the *coarse-first* order needed, or only sequential commitment? |
| **G-LAT** (learned discrete latent, non-hierarchical, matched capacity) | 20 extra tokens ℓ ∈ [1024]^20, **not decoded** | posterior encoder ℓ = Q(Enc(c, ctx)): a 2-layer transformer pooling all 340 true codes and the context into 20 vectors, VQ with its own 1,024-code EMA codebook. The generator is trained on p(c \| ctx, ℓ) with ℓ from the encoder (teacher forcing on the *posterior* latent) and on the prior p(ℓ \| ctx) with the same masked CE. Information is forced through ℓ by **masking all of R in 50% of the samples that condition on ℓ**. The latent has no scale or position prior. | ℓ ~ prior, then R in parallel rounds | A vs "a learned latent suffices; the hierarchy is not needed" |
| **G-CVAE** (context-conditioned continuous latent) | z ∈ R^64 | ELBO with learned prior p(z \| ctx), posterior q(z \| c, ctx), **free bits** (KL budget 139 nats ≈ 200 bits = G0 ∪ G1's capacity) to prevent posterior collapse | z ~ prior, then R | the standard stochastic-video-prediction baseline (SVG-LP family) |
| **G-NOISE** (trained unstructured shared randomness) | ν ∈ [1024]^20, iid uniform, independent of the data | **min-of-K training** (K = 4 draws of ν per example; back-propagate the lowest-loss draw; IMLE / multiple-choice learning), which makes ν carry future-selecting information without any encoder or learned prior | ν ~ uniform, then R | B: does any shared randomness, *trained to be used*, coordinate as well? |
| **G-NOISE-naive** (negative control) | ν as above | plain teacher forcing, ν independent of the target | as above | **must be ignored** (gate G6 negative control); validates the estimators |
| **G-MASK** | as G-HIER | `train_masks` plus 7% H/H/v/H (dependents given G2 with G0/G1 hidden, the never-trained D1 pattern), plus 5% upward H/H/v/v (coarse given fine) | as G-HIER | C (mask shift) and, via the upward pattern, D (consistent prefix) |

**Gate G6 before any comparison (gates.py)** applies to G-LAT, G-CVAE and G-NOISE:
- swapping S must change the first realization pass (mean token KL ≥ 0.05 nats);
- S must carry event information (between-S share ≥ 0.2);
- G-NOISE-naive must show KL < 0.01.

A latent baseline that fails G6 is a technical failure. It is retried once with doubled R-masking or K = 8, never
reported as "latent baselines don't work".

## 3.4 Measurements

### 3.4.1 Event variables from the simulator
`simcoupled` makes every video a deterministic function of (context, U), and every wall bounce draws its new velocity
from a known uniform law (36 outcomes for a floor or ceiling hit: dy ∈ {1..4} away from the wall, dx ∈ {−4..4}).
- **Pool.** For each dev3-ev context, the simulator records each digit's first future bounce: time, wall, outcome class.
  Contexts with a first bounce at t ∈ [6, 11] are kept, so pre- and post-bounce motion is visible.
- **Readout from a generated video.**
  1. Track (the locator, swap-invariant).
  2. Detect the reversal on the wall axis within ±1 frame of the predicted contact time. The contact time is determined
     by the context.
  3. Read the post-bounce velocity from three post-bounce frames and round to the integer lattice.
  4. Classes: 36 valid outcomes + "no bounce / illegal".
- **Gate G7:** readout accuracy ≥ 0.90 on tokenizer reconstructions of real videos (the ceiling), and identity
  accuracy ≥ 0.95.

### 3.4.2 Information about the future at each level (real videos)
- Linear probes (CPU, multinomial logistic, 5-fold within dev3-ev) predict the event class from: context codes only;
  + G0; + G0–G1; + G0–G2; + all.
- Probe cross-entropy gives a lower bound on I(E; code prefix | context class) = H(E) − CE.
- Reported for every tokenizer in Phase 2, which links Phase 2 to Phase 3.

### 3.4.3 Variance decomposition (the reviewer's central request)
For each of 256 dev3-ev contexts:
1. Hold the context fixed.
2. Draw P = 16 values of S.
3. For each, draw F = 8 independent realizations (independent R noise keys).

That is 32,768 samples per generator. For each quantity Y, compute:
- **trajectory**: tracked positions, 10 frames × 2 digits × 2, digit labels aligned to the context;
- **bounce event**: the 37-class readout;
- **identity**: digit classes;
- **appearance**: a fixed embedding of the 32 × 32 crop at each tracked position, averaged over frames, plus sharpness.

Decompose:
- Continuous Y: one-way random-effects ANOVA, σ²_between = (MSB − MSW)/F and σ²_within = MSW
  (`gates.variance_decomposition`).
- Events: H(E) = I(E; S) + H(E | S), **permutation-null corrected** (`gates.entropy_decomposition`).
  - The unit test shows that the plug-in estimator at P = 16, F = 8 over 36 classes attributes about 35% of the entropy
    to a prefix that has no effect.
  - Hence the correction, and hence F = 8 is a minimum, not a target.

Summaries per generator: the between-S share per quantity (mean over contexts, bootstrap over contexts), plus the
within-S event agreement rate P(E_f = E_f' | S).

**Patterns that distinguish the explanations:**

| explanation | between-S share, events | within-S agreement | appearance / identity |
|---|---|---|---|
| "coarse decides, fine realizes" (A) | high (≥ 0.5) | high (≥ 0.8) | within-S variance mostly appearance |
| B | the same pattern for G-NOISE | | |
| "fine re-decides" (S ignored) | low between-S share in G-HIER | low within-S agreement | |

**Coupled-noise test** (uses csampler's keyed Gumbel noise, Study 2's tool):
- For 256 contexts × 16 key pairs, draw (S-key a, R-key α), (a, β), (b, α), (b, β).
- Measures:
  - P(event changes | only R noise changes): "finer randomness re-selects the future", expected low under A;
  - P(event changes | only S noise changes): "the coarse draw selects the future", expected high under A and B;
  - whether R noise changes appearance, motion or both (trajectory distance vs appearance-embedding distance between
    (a, α) and (a, β)).

### 3.4.4 Calibration, coverage, precision and diversity, separately
Per context, pooled over all P × F samples:
- **Calibration:** TV distance between the empirical outcome distribution and the simulator law over valid outcomes,
  reported as **excess TV** over its finite-sample null (128 draws from the true law). Plus a pooled χ² test (as
  CaliBench).
- **Coverage:** distinct valid outcomes produced, against the null expectation.
- **Precision:** the share of samples legal (1 − ILL) and the share with a valid outcome.
- **Diversity:** outcome entropy, and the Study 2 spread ratio.

These four are never combined into one score.

### 3.4.5 The masked-prefix family (C, D), on G-HIER and G-MASK
- gen, and masked with s = 1 (as Study 2).
- masked-consistent:
  - the masked sample decoded with a prefix re-inferred from its own fine levels, by G-MASK's trained upward pattern;
  - for every generator, by re-encoding the decoded video.
- All masks pass gate G5 or are explicitly trained.

## 3.5 Analysis and decision rules (fixed now; PREREG_DRAFT.md H3-1 to H3-6)
- **Unit of inference:** generators. Two generator seeds per arm for principal claims.
- **Within a generator:** contexts, paired across arms on identical contexts and noise keys.
- **Run-level rule:** seed-averaged arm differences with CIs from a hierarchical bootstrap (seeds, then contexts).
- **MES:**
  - COV / ceiling 0.05;
  - precision (1 − ILL) 0.05;
  - excess TV 0.05;
  - between-S event share 0.15.
- **Holm** over the five explanation tests (H3-2 … H3-6) on their primary metric.

Mapping from outcomes to explanations (several can hold at once):

| result | supports |
|---|---|
| G-HIER between-S event share ≥ 0.5, R-only event change ≤ 0.2 | coordination by the coarse draw exists (H3-1) |
| G-NOISE equivalent to G-HIER on COV, precision and excess TV | **B**: any trained shared randomness suffices |
| G-HIER better than G-NOISE on precision or calibration, and G-LAT ≈ G-HIER | **A** in its general form: *information-bearing* shared latents coordinate better than noise; the hierarchy is one way to provide them |
| G-HIER better than G-LAT and G-CVAE | **A, hierarchical form**: reconstruction-trained coarse codes coordinate better than matched learned latents, the strongest result for Study 3's question |
| G-MASK shows no masked − gen ΔCOV, but G-HIER does | **C** contributes |
| masked-consistent recovers most of ΔCOV | **D** contributes |
| G-FLAT equivalent to G-HIER | **E**: sequential commitment, not coarse-first content, is what matters |

## 3.6 Required new code (to be written and unit-tested **before** any GPU run)
- **`simevents.py`:** event annotation from (state, U), first-bounce records, the outcome law per wall. Tests: on 10⁴
  simulated videos the empirical outcome frequencies match the law (χ²), and readout accuracy on true frames is ≥ 0.98.
- **`latent_gen.py`:** AOGen with S tokens (G-LAT, G-NOISE, G-CVAE heads), min-of-K loss, free-bits KL. Tests:
  - shapes and FLOPs;
  - on a toy two-mode dataset, G-NOISE (min-of-K) uses ν while G-NOISE-naive ignores it (G6 on toy data);
  - resume equivalence (Study 2's `test_resume_repro` method).
- **Mask additions** in `models.train_masks` behind a flag; G5 check of every probe mask.
- **Coupled sampler:** keyed S-noise and R-noise separately (an extension of `csampler`). Test: with identical keys the
  draft is reproduced bit-exactly.

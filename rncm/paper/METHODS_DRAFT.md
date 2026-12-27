# Experimental methodology (draft for the ICML submission; R-NCM Studies 1–3)

*Working draft, 2026-12-26. Sections marked [PENDING] depend on runs that have not finished or that are awaiting
approval. Numbers come only from committed result files, which are cited inline.*

## 1. Controlled environment
**Coupled-digit simulator** (`simcoupled.py`):
- Two MNIST-style 32×32 glyphs move in a 64×64 frame. Each video has 15 frames: frames 0–4 are context, frames 5–14 the
  future.
- Motion is deterministic between wall contacts.
- At a contact, the post-contact velocity is drawn from a known law: 4 away-from-wall speeds × 9 along-wall velocities
  = 36 outcome cells.

So every context has a known set of valid futures and a known law over them. This lets us measure:
- legality (is a generated future possible?);
- coverage (does the set of generated futures cover the valid ones?);
- coordination (which part of the model's randomness decides which future?).

**Why a simulator.** Real video gives no ground-truth law over futures, so coverage and coordination cannot be measured
there. The conclusions are therefore claims about mechanism under known ground truth, not benchmark claims.

## 2. Models
**Tokenizers** (Study 1 / 2):
- A 4-level spatio-temporal hierarchy of discrete codes: groups of 4 / 16 / 64 / 256 tokens, 1,024-entry codebooks,
  340 tokens per future.
- Variants differ in how levels compose into the decoder input:
  - residual sum (A);
  - block-causal cross-attention (B);
  - full-latent override with learned fusion and nested dropout (A_ovr);
  - controls: flat (no hierarchy), temporal-only, and attention-augmented.

**Generator:**
- A coarse-to-fine autoregressive-over-levels transformer: 8 layers, width 320, about 240k training videos.
- It samples level g given the context and levels < g, by parallel masked decoding within a level.

**Comparison arms in Study 3** (same generator backbone, same data order per seed):
- **G-HIER:** the hierarchical model. Its "coarse draw" S = G0 ∪ G1 (20 tokens); the fine draw R = G2 ∪ G3.
- **G-LAT:** a non-hierarchical model with a learned discrete latent. It has the same number of decision bits as S,
  is trained with a posterior encoder (VQ, warm-up, code restarts), and is sampled from its prior.
- **G-NOISE:** trained shared randomness. A shared noise vector conditions all tokens and is trained with a min-of-K
  objective (K = 4) at equal steps. G-NOISE-naive (noise without the min-of-K objective) is the negative control.
- **G-MASK, G-FLAT:** a trained masked-prefix pattern, and any-order generation without a coarse-first order; both keep the hierarchical A_ovr tokenizer (exploratory, one seed).

## 3. Keyed sampling and coupled designs
**Keyed sampler.** All randomness is keyed per row:
- S id = 10⁶·context + s_slot; R id = 10⁶·context + r_slot.
- Rows sharing an S key share the coarse draw exactly. Each R draw is its own stream.
- Draws are independent of batch composition (tested on CPU). Under GPU fp16 at different batch sizes, rare token
  flips occur; this was observed in the visual audit. The same applies to the tokenizer: re-encoding contexts with a
  different batch shape changed 21–26% of generated rows in F1's reproduction check, so every rerun encodes its
  contexts exactly as the reference evaluation did (verified 100% equal).

**Two designs per context (256 contexts):**
- **Nested:** 16 S draws × 8 R draws. Gives a variance decomposition into between-S and within-S parts.
- **Coupled:** 16 quadruples (s_a, r_a), (s_a, r_b), (s_b, r_a), (s_b, r_b). Gives the change when only S changes and
  when only R changes, with everything else fixed.

For G-LAT and G-NOISE, "S" is the latent code or the shared noise, keyed identically.

## 4. Measurements
**Standard metrics** (dev2, 2,048 contexts; COV on 256 × 16; Study 2 protocol):
- ILL: the illegal-motion rate, on a legal-graph check of tracked positions.
- IDN: the identity-failure rate.
- DET: position error on contexts with a unique future.
- COV / ceiling: coverage of simulator futures, divided by the tokenizer's reconstruction ceiling.
- Precision.
- Metric validity was established on degraded true videos (Study 2 H0): ILL measures sustained motion legality, not
  single-frame faults.

**Event readout v2.1** (preregistered, Study 3):
- A glyph fit within ±2 px boxes and a 1.5 px tolerance assigns each sample to one of the context's outcome classes, or
  to an invalid reason (pre-bounce, no class, absent, blend).
- It was validated on held-out reconstructions: event accuracy 0.952.
- It was validated on degraded videos: false-valid ≤ 0.006 for every invalid kind
  (`results/s3/readout_calibration.json`).
- **On generated samples it failed its validity requirement:** a valid-event rate of 0.017 for G-HIER s40.
  Generated trajectories are not precise enough to resolve classes that differ by 1 px per frame (§6).

**Continuous trajectory readout v3** (amendment S3-A; [PENDING] approval):
- Extraction of the target digit's post-contact velocity v̂: a least-squares slope over the fixed, context-determined
  window t*..t*+3, in wall coordinates.
- A constant-velocity tracker without the simulator's legal graph.
- Ground truth: the 36 simulator outcome paths, measured with the same estimator.
- Validity is kept separate, and nothing is forced into a class.

**Primary coordination statistic:**
- κ_T = (bias-corrected between-S variance of v̂) / (law variance of the true outcome velocities).
- It is the fraction of the true future's variance that the coarse draw determines.
- It is reported with the diversity D_T = generated variance / law variance, and with absolute variances, so a large
  share of negligible variation cannot pass.
- **Estimator.** One-way random-effects decomposition per context, under y_sr = μ + a_s + e_sr:
  - within = mean over S of the ddof-1 variance of its 8 completions;
  - between = ddof-1 variance of the 16 S means − within / 8;
  - total = between + within (each unbiased).
  - Ratios are ratios of sums over contexts, with a context bootstrap.
  - An earlier draft took the total from the flattened, dependent samples. That total is biased: the share reached
    127/120 at full coordination. It was corrected before any prospective output, and the correction is tested on
    synthetic data with known components.
- **Robustness:**
  - all samples (primary);
  - excluding samples whose pre-contact deviation exceeds 6 px, using an unbalanced estimator, with missingness and
    its dependence on S reported;
  - a context-only *separated* subset, where neither digit has a stochastic draw before contact and the centres are
    ≥ 16 px apart on the deterministic pre-contact path. A counterfactual test with 32 redrawn futures per context
    verifies that the subset is independent of the future.
- **Design check:** the stored S of all completions sharing an S key is identical, at the evaluation batch layout.

**Validation of κ_T** on synthetic generators with known coordination (`results/s3/amend/readout_v3_validation.json`):

| synthetic generator | κ_T |
|---|---|
| future keyed by S | 0.99 at σ = 1–3 px jitter |
| keyed by R | 0.00 |
| half and half | 0.25 |
| collapsed | 0.00 |
| consistent S-keyed error in the deterministic part | 0.00 |

Realistic contamination (timing errors, missing objects, teleports, identity swaps) shrinks κ_T toward 0.

## 5. Statistics
- Paired context bootstrap (10,000 resamples for preregistered families), with 95% CIs.
- Equivalence and superiority are classified with preregistered minimum effect sizes:

| metric | MES |
|---|---|
| ILL, precision, COV / ceiling, excess TV | 0.05 |
| κ (original) | 0.15 |
| κ_T (proposed) | 0.10 |

- Holm adjustment within each family.
- Families under the amendment:
  - the original H3-2 / H3-3 family is unchanged: per seed, precision, excess TV and COV / ceiling against G-NOISE,
    and COV / ceiling and excess TV against G-LAT;
  - excess TV is read on the fresh pool, and labelled measurement-limited when the strict readout's valid rate is
    below 0.5;
  - κ_T comparisons form their own family of 2 per seed.
- Two generator seeds, with the **min-over-seeds** rule: a claim must hold at both seeds.
- Replication (H3-0) uses an independent tokenizer seed and generator seed.
- **Pools:**
  - development pools (dev2, dev3ev, dev3t);
  - calibration-only pools (mcal2, mcal3);
  - sealed confirmation pools: confirm2 (Study 2), the Study 1 final pool, and confirm3. These stay sealed until a final
    claim is made. Openings are logged.
- **Preregistration:** every study's criteria were committed before its GPU outcomes (Study 3: PREREG.md, e3fab83).
  Amendments are separate documents, committed before the outcomes they govern, and label any analysis of
  already-seen outputs as exploratory.

**Follow-up diagnostics (F1, frozen G-LAT, prospective protocol `study3/followup/PROTOCOL_F1.md`):**
- **Realization order × commitment schedule (2 × 2):** random vs coarse-to-fine order (positions randomized within a
  scale) × cosine counts (26, 74, 110, 130) vs group-aligned counts (4, 16, 64, 256). Held fixed: weights, contexts, the
  S draw per row, 8 generator calls, temperature and keyed draws. Every partial state's training-mask support was
  audited before outcomes. Paired bootstrap over contexts; margin 0.05; each seed separately.
- **Latent swap:** the realization (same keys) is conditioned on the prior draw (PRIOR), on the posterior latent of
  the true future (ORACLE) or on another context's posterior (SHUF). With a fixed latent, the COV samples measure
  what realization alone varies.
- **Prior-hole measure:** nearest-neighbour Hamming distance from prior draws to the posterior latent set, against
  posterior-to-posterior distances; per-position code TV against a matched-halves floor. It compares context-pooled
  joint distributions on a finite sample; it makes no support claim and does not separate marginal, dependency and
  conditioning mismatch (F2 Phase 3 does).

## 6. Measurement failure and amendment (to be reported in the paper, not hidden)
- The preregistered event readout was valid on reconstructions but read only 1.7% of generated samples.
- An audit decomposed the gap:
  - **a continuation-legality condition:** 9.4% → 0.8% on tracked positions;
  - **generator imprecision:** median pre-contact error 2.2 px, against 1.0 px on true frames;
  - **digit overlap around contact**, seen visually.
- The audit found the legal-graph tracker inflates the apparent tightness of the deterministic part, so the amended
  primary uses a graph-free tracker.
- The amended primary measurement is evaluated on fresh contexts (dev3t) and on unseen generator seeds.

## 7. Compute
- Single TITAN RTX (24 GB).
- Per study: 12 union GPU-hours, with a hard cap enforced by a scheduler and an interval ledger.
- Study 3 used 3.05 h up to the amendment and 11.53 union h in total, including the exploratory arms and the F1
  follow-up (0.70 h). Jobs exceeding 1.1× their wall limit were terminated and not relaunched; four such terminations
  (GPU contention) are reported with whatever they completed.

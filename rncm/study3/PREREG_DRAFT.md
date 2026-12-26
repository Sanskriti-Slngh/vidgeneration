# Study 3 preregistration, DRAFT (not in force until the reviewer approves; nothing has been trained)

**Central question.** Can hierarchical video generation separate the selection of a possible future from its detailed
realization, while preventing prediction errors from accumulating across representational levels?

**Mechanisms under test** (from Study 2, corrected by PHASE0_AUDIT.md):
1. non-residual multiscale representation learning;
2. coordination of stochastic futures through coarse tokens;
3. robustness to imperfect earlier predictions.

Explicit upward revision is out of scope. H9's verdict stands as "not supported, not formally rejected", and so does the
distinction between frozen-model resampling and trained bidirectional generation.

---------------------------------------------------------------------------------------------------------------------
## G. Gates (implemented in `gates.py`, unit-tested in `tests/test_gates.py`; thresholds fixed here)

| gate | rule | on failure |
|---|---|---|
| G1 usage | dev2 videos 0–2,047, deterministic encoding of every token; ≥ 8 V draws per level or the measurement is refused; live codes ≥ 512 and Miller–Madow perplexity ≥ 128 per level | technical failure; one retry with the Study 1 E0 fixes |
| G2 reconstruction floor | full PSNR ≥ 20.0 dB; each decodable prefix ≥ mean-video PSNR + 1 dB; not more than 1.5 dB *below* the parent (one-sided) | technical failure |
| G3 near-chance flag | some level with CE > unigram entropy − 0.75 nats (calibrated on Study 2: flags only B_res) | retry once with a new generator seed; if repeated, **keep** the run as a property of the arm |
| G4 resume / determinism | Study 2's resume-equivalence test for every new trainer | fix before training |
| G5 mask exposure | every probe mask's exact training probability ≥ 10⁻³, or explicitly trained | the probe is not used |
| G6 latent usage | swap KL ≥ 0.05 nats and between-S event share ≥ 0.2; naive-noise control < 0.01 | one retry (doubled R-masking / K = 8); then technical failure |
| G7 readout | bounce readout ≥ 0.90; identity ≥ 0.95 on reconstructions (G7-3, collisions ≥ 0.85) | event metrics not computed for that arm |
| G8 pools | Study 1 final, confirm2 sealed; confirm3 opened only via `open_confirm3(stage)` after the decision record is pushed | — |

Gate decisions are logged verbatim (gate dicts) with the run.

## S. Statistics (all families)
- **Paired:** identical contexts and keyed noise across arms.
- **CIs:** hierarchical bootstrap (seeds, then contexts; 10,000).
- **Classification:**
  - supported: |Δ| ≥ MES and the CI excludes 0 in the favourable direction;
  - harmful: the mirror case;
  - equivalent: the CI lies inside ±MES;
  - inconclusive: otherwise.
- **Holm step-down** within each family below.
- **Principal claims need both seeds supported:** the min-over-seeds rule, with the per-seed and pooled results both
  reported.
- **Missingness:** reported per metric, never imputed.

**MES:**
- ILL 0.05; COV / ceiling 0.05; precision (1 − ILL) 0.05; excess TV 0.05; between-S event share 0.15;
- DET 10% of the reference arm's mean;
- generator CE per level 0.10 nats (secondary).

---------------------------------------------------------------------------------------------------------------------
## Family R: replication (S3-1)
**H3-0.** A_ovr − A on ILL (lower is better) and COV / ceiling, dev2, fwd2, at tokenizer + generator seed 1. Supported
if both metrics are supported, in Study 2's direction, at seed 1. Study 2's seed 0 is already known.

Generator-seed replicates (A_ref240 s41, A_ovr s41) are reported descriptively as generator-seed variance.

## Family P2: factorial (S3-3, S3-5)
**H2-1 … H2-5.** The main effect of F1 … F5 on ILL and on COV / ceiling: a 10-test Holm family.
- Inference uses the max of Lenth's PSE and the anchor seed SD at 36 h, and pure error (8 df) at 72 h.
- An effect is "robust" only if it is supported under both.

**H2-6.** F1 × F2 on ILL (secondary family with all ten two-factor interactions, Holm within).

**H2-7.** The F1 effect adjusted for PSNR_full. Reported for every H2-1 outcome; it is interpretive, not a separate
verdict.

**H2-8 (mechanistic).** F1 effect on M2 coarse-error propagation (ΔPSNR and Δposition when G0 is replaced by a random
code) and on M3's override index. Secondary.

**R-pub vs A_ovr** and **A-can vs exact A** are planned single contrasts, reported with their class.

## Family P3: coordination (S3-2, S3-4)
Contexts: the 256 dev3-ev contexts with a first bounce in t ∈ [6, 11]; P = 16, F = 8; permutation-corrected entropy
decomposition.

- **H3-1 (coordination by the coarse draw exists), G-HIER.**
  - Supported if all three hold:
    - between-S event share ≥ 0.5;
    - P(event changes | only R noise changes) ≤ 0.2;
    - P(event changes | only S noise changes) ≥ 0.5.
  - Each must hold at both seeds. These are absolute criteria, not comparisons.
- **H3-2 (information vs randomness): G-HIER − G-NOISE.**
  - Primary metric: precision; co-primary: excess TV.
  - "B supported" if G-NOISE is equivalent on COV / ceiling, precision and excess TV.
- **H3-3 (hierarchy vs learned latent): G-HIER − G-LAT** (H3-3b: − G-CVAE, S3-4) on COV / ceiling and excess TV.
- **H3-4 (mask shift).** (masked − gen ΔCOV) in G-HIER minus the same in G-MASK.
  - C contributes if the difference is supported (G-MASK's gap smaller by ≥ MES).
- **H3-5 (decoder consistency).** ΔCOV of masked-consistent minus masked-draft-prefix, in G-HIER.
  - D contributes if supported.
- **H3-6 (extra steps).** G-HIER − G-FLAT at matched passes on COV / ceiling and precision.
  - E is supported if equivalent.
- **H3-7 (composition × coordination; S3-4, exploratory unless budget allows 2 seeds).** H3-1's statistics on the A-can
  tokenizer vs A_ovr.

Holm over H3-2 … H3-6 on their primary metrics. Calibration, coverage, precision and diversity are always reported
separately.

## Family P4: architecture (S3-6)
- **H4-1.** DRP − A_ovr (3 seeds each) on COV / ceiling, precision and excess TV at S_R = 2.
  - Supported if at least one is supported and none is harmful.
- **H4-2.** The realization TC proxy, quality(S_R = 1) − quality(S_R = 4), is smaller for DRP than for A_ovr (supported
  on ILL).
- **H4-3.** The between-D event share on real codes, and the probe information in D, are higher for DRP.
- **H4-4.** DRP − CRT-like control on the H4-1 metrics. Supported means the gain is attributable to conditioning on D.

Holm over H4-1 … H4-4.

## C. Confirmation
- Each principal claim that reaches a terminal node of ROADMAP.md (H3-0, H2-1, H3-1, H3-2 / H3-3, H4-1, H4-4) is
  re-evaluated **once** on confirm3, with frozen arms, samplers and temperatures.
- The confirm3 result is reported next to dev2 / dev3-ev.
- A claim is "confirmed" only if its confirm3 class matches.

## X. Exploratory, labelled as such
- Everything on the harder simulator with one tokenizer seed.
- The per-level probe curves.
- G-Flex.
- Any analysis not listed above.
- Any re-analysis after results are seen.

## B. Budget
Tiers 12 / 36 / 72 union GPU-hours as COMPUTE.md, hard caps, with Study 3's own ledger. Increases need reviewer approval.

## Fixed at approval (not now)
- The confirm3 seed and the dev3-ev seed (drawn fresh and checked unique by grep, as tools/splits.py did for earlier
  pools).
- The approved tier.

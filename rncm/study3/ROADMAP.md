# Study 3, Phase 6: execution roadmap and decision tree

Budgets come from COMPUTE.md: union GPU-hours at a planning packing of 2.6 job-hours per union hour.
- **Nothing runs until the reviewer approves a tier.**
- Each tier is a hard cap.
- Stages are ordered so that the most decisive and replication-critical work comes first. There are no small pilots
  beyond the per-script smoke tests that Study 2 also required.

---------------------------------------------------------------------------------------------------------------------
## Stages

### S3-0: code, unit tests, smoke tests (CPU; GPU smokes ≤ 0.5 job-h)
- **Hypothesis:** none. Engineering prerequisite.
- **Implementation:**
  - `simevents.py` (bounce annotation, outcome law, readout);
  - `tok3.py`: the factor-parametrized tokenizer family F1–F5, R-pub and DRP-Tok, with A-can and A_ovr reproduced
    bit-for-bit by configuration;
  - `latent_gen.py` (S tokens, min-of-K, free bits);
  - mask flags; keyed S / R noise sampler; Study 3 ledger and scheduler (GPU-only live total, Study 2's fix);
  - `s3_analyze.py` implementing every PREREG rule;
  - confirm3 seed and guard.
- **Tests:**
  - gates (done, 12 pass);
  - OverrideGridTok ≡ tok3(F = +++++) on fixed inputs, bit-exact;
  - A-can vs ResidualTok differs only in the canonicalized parts;
  - simulator outcome law (χ²); readout accuracy on true frames ≥ 0.98;
  - toy two-mode G6 test (min-of-K uses ν, naive ignores it);
  - resume equivalence for every new trainer;
  - keyed-noise reproducibility.
- **Expected:** all pass.
- **Failure:** fix before any GPU training. A test failure is never waived.
- **Next:** S3-1.

### S3-1: replication of the A → A_ovr gain (12 h tier; 11.0 job-h, ≤ 2.5 GB tokenizer / 7.2 GiB generator)
- **Hypothesis H3-0:** A_ovr's generation advantage over A (Study 2: ILL 0.437 vs 0.867; COV 0.76 vs 0.39) replicates
  with independent tokenizer **and** generator seeds.
- **Implementation:**
  - exact Study 1 A and exact Study 2 A_ovr tokenizers retrained at seed 1, each with a 240k generator, seed 41;
  - new generator seeds (41) on the frozen seed-0 tokenizers (A_ref240 s41, A_ovr s41).
- **Comparisons:**
  - A_ovr vs A at seeds 0 and 1, tokenizer and generator both new;
  - generator-only seed replicates, which separate tokenizer-seed and generator-seed variance.
- **Expected:** the sign replicates at both seeds and the gap is ≥ MES on ILL and COV.
- **Failure interpretations:**
  - The gap vanishes at seed 1: Study 2's result was seed luck, or an unstable optimization of one arm.
  - Generator-seed variance alone is large: every Study 2 single-seed screen is fragile, which is itself reported.
- **Analysis:** per seed pair, paired bootstrap over contexts; across seeds, the min-over-seeds rule (both seeds must
  support).
- **Next:** S3-2 always runs (its tokenizer is frozen seed 0, so it is valid either way). H3-0's outcome selects the
  branch at node N1.

### S3-2: uncertainty coordination, core (12 h tier; 15.0 job-h)
- **Hypotheses H3-1 to H3-6:** PREREG_DRAFT.md; designs in MECHANISM.md §3.
- **Implementation:** frozen A_ovr seed-0 tokenizer; G-HIER (2 seeds), G-LAT × 2, G-NOISE × 2, G-NOISE-naive,
  G-MASK, G-FLAT; dev3-ev pool; variance decomposition, coupled noise, calibration.
- **Comparisons and controls:** as MECHANISM.md §3.3. Gates G5, G6, G7 before any comparison.
- **Expected (working hypothesis, not assumed):**
  - G-HIER: between-S event share ≥ 0.5 and R-only event change ≤ 0.2;
  - G-NOISE: matches spread but loses precision or calibration;
  - G-LAT: close to G-HIER;
  - G-MASK: removes part of the masked gap;
  - G-FLAT: worse at matched passes.
- **Failure interpretations:** the MECHANISM.md §3.5 table, mapping each outcome to explanations A–E.
- **Analysis:** hierarchical bootstrap; Holm over H3-2 … H3-6; MES fixed in the prereg.
- **Next:** node N2.

### S3-3: Phase 2 factorial (36 h tier; 65.3 job-h)
- **Hypotheses H2-1 to H2-5:** the main effect of each factor F1–F5 on ILL and COV / ceiling. H2-6: F1 × F2.
- **Implementation:** the 2^(5−1)_V fraction (15 new runs; run 16 = S3-1's A_ovr seed 1), A-can, R-pub; mechanistic
  measures M1–M5 (M4 on 6 runs).
- **Comparisons and controls:**
  - effects as contrasts;
  - PSNR-adjusted effects;
  - effects at 60k / 120k / 240k;
  - R-pub vs A_ovr;
  - A-can vs exact A.
- **Expected:** F1 the largest main effect, F1 × F2 present, and M2 / M3 showing less coarse-error propagation for full
  latent.
- **Failure interpretations:** MECHANISM.md §2.5.
- **Analysis:** linear model on run means; Lenth's PSE cross-checked against the seed SD from the anchors; Holm over
  5 × 2.
- **Next:** node N3.

### S3-4: Phase 3 extension (72 h tier; 8.5 job-h)
- **Hypothesis:** H3-3b (continuous learned latent) and H3-7 (composition × coordination: does a residual tokenizer's
  coarse prefix coordinate as well?).
- **Implementation:** G-CVAE × 2; G-LAT and G-NOISE on the A-can tokenizer, using S3-3's A-can run as its G-HIER.
- **Next:** feeds N2's final verdict, and the DRP design choice of D.

### S3-5: half replicate of the fraction (72 h tier; 30.2 job-h)
- **Purpose:** pure error (8 df) for H2-x. Effects that were "supported" with the Lenth PSE must survive pure-error
  inference, or they are reported as not robust.

### S3-6: DRP, the candidate architecture (72 h tier; 39.8 job-h)
- **Hypotheses H4-1 to H4-4** (PREREG_DRAFT.md):
  - DRP beats A_ovr on a primary generation metric without losing on the others;
  - DRP lowers the measured realization TC proxy (the S_R = 1 vs 4 gap);
  - DRP moves event information into D;
  - the gain is attributable to L_fact *conditioned on D*, via the CRT-like control.
- **Implementation:** DRP-Tok + DRP-Gen × 3 seeds; ablations −L_fact, CRT-like, −augmentation (+8% steps) × 2 seeds;
  λ_F ∈ {0.03, 0.1}.
- **Comparisons:** A_ovr (3 seeds: Study 2 seed 0, S3-1, plus 1 if needed), R-pub, the ablations. Pass-matched sampler
  curves.
- **Expected:** better calibration and coverage at S_R ≤ 2. Some reconstruction loss (≤ 1.5 dB).
- **Failure interpretations:**
  - The CRT-like control ≈ DRP: the gain is entropy reduction, not decision factorization.
  - −augmentation ≈ DRP: augmentation unnecessary.
  - DRP ≈ A_ovr: the mechanism did not translate into an architecture gain. The fallback contribution is the S3-2 / S3-3
    analysis.
- **Next:** node N4.

### S3-7: harder simulator (72 h tier; 11.5 job-h; RIGOR.md §5.4)
- **Hypothesis:** the S3-2 pattern and the S3-6 gain persist with interacting objects.
- **Expected:** a smaller between-S share, because events interact, but the same ordering of arms.
- **Failure:** the effect is specific to independent bounces, and is reported as such.
- **Next:** a request for the real-video stage (RIGOR.md §5.5; approval, budget and download all separate).

---------------------------------------------------------------------------------------------------------------------
## Decision tree

```
S3-0 tests pass ──► S3-1 replication ──┬─ N1: H3-0 replicated (both seeds) ──────────────┐
                                       └─ N1': not replicated ──► Study 2's A_ovr claim     │
                                            retracted as a seed effect; Phase 2 demoted to   │
                                            the composition-only contrast (F1, 4 runs ×      │
                                            2 seeds) in the 36 h tier; continue S3-2         │
                                                                                            ▼
S3-2 coordination core ──► N2: which explanation?
   ├─ H3-1 fails (no decision in the coarse draw) ──► FALLBACK-A: "what coordinates parallel video-token sampling"
   │      using G-LAT / G-NOISE; DRP's D := the best latent; hierarchy claim dropped
   ├─ B (trained noise ≈ G-HIER) ──► FALLBACK-B: noise-first DRP variant (ARCHITECTURE §7); paper = controlled
   │      finding that structure in the shared variable is not needed in this regime
   ├─ A-general (G-LAT ≈ G-HIER > G-NOISE) ──► DRP with D ∈ {coarse codes, learned latent} compared head to head
   ├─ A-hierarchical (G-HIER > G-LAT, G-CVAE, G-NOISE) ──► PRIMARY: DRP as specified
   └─ E (G-FLAT ≈ G-HIER) ──► DRP drops the coarse-first ordering claim; S_D sequential rounds kept as compute only
   (C and D findings are reported in every branch; they change the probe design, not the branch)
                                                                                            ▼
S3-3 factorial ──► N3: which factors matter?
   ├─ F1 supported, survives PSNR adjustment, M2/M3 show less propagation ──► DRP-Tok on full latent + fusion
   ├─ F1 null; F4 or F5 supported ──► DRP-Tok keeps those factors; "composition prevents accumulation" withdrawn
   ├─ R-pub ≥ A_ovr ──► R-pub becomes the baseline DRP must beat; residual composition is not the problem
   └─ all null at 240k but F1 at 60k/120k ──► convergence-speed result; request the 480k continuation
                                                                                            ▼
S3-6 DRP ──► N4
   ├─ H4-1 and H4-4 supported (gain, attributable to D-conditioned L_fact), 3 seeds, confirm3 ──► S3-7 ──►
   │      real-video stage request ──► architecture paper
   ├─ H4-1 supported, H4-4 not (CRT-like control ≈ DRP) ──► report as a compression–generation effect;
   │      the paper is the analysis (S3-2 + S3-3); no architecture claim
   └─ H4-1 not supported ──► analysis paper: controlled attribution + coordination decomposition;
          DRP reported as a negative result
```

**Publishable outcomes, ranked; each reachable from the tree:**
1. **Architecture paper** (primary branch to the end). DRP with a demonstrated mechanism; generalizes to the harder
   simulator, then to real video.
2. **Analysis paper** (most branches). Two parts:
   - the first controlled factorial attribution of residual vs full-latent multiscale quantization *for generation*,
     with seeds, PSNR adjustment and cross-level error propagation;
   - a simulator-grounded decomposition of what coordinates parallel video-token sampling: coarse codes vs learned
     latents vs trained noise, with masking, decoding and compute controls.
3. **Short negative or replication note** (N1'). Study 2's large A_ovr gain does not replicate across seeds, with the
   variance decomposition of seed effects.

**Stopping rules:**
- Each tier stops at its cap.
- A branch never borrows budget from a later tier without approval.
- confirm3 is opened only for the claims that reach a terminal node, once each, after the decision record is pushed.

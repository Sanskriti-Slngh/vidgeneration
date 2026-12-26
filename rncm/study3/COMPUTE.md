# Study 3 compute budget (from measured Study 2 throughput)

Source: `results/s2/gpu_ledger.json` and `results/s2/profile.json`. TITAN RTX 24 GB, **shared with other users'
programs** (never stopped). Accounting is **union GPU-hours**: wall-clock hours during which at least one Study 3 GPU job
runs. This is the same accounting and ledger code as Study 2, with a new ledger `results/s3/gpu_ledger.json`, a hard cap
per approved tier, and launches stopping at 97% of the cap.

## 1. Measured unit costs (job-hours, Study 2, 3 concurrent GPU jobs)

| unit | measured | used for planning |
|---|---|---|
| A-family tokenizer, 400k videos | A_ovr 2.04, A_T 2.44 (A_att 3.08 with transformers) | 2.2 |
| B-family tokenizer | B_flat 2.77, B_res 3.32 | not used in Study 3 plans |
| AOGen 240k videos | 1.24–1.40 (A_ovr 1.33) | 1.33 |
| generator with 20 extra S tokens (G-LAT, G-NOISE-naive) | sequence 680 vs 660 (+3%) plus a small posterior encoder | 1.41 |
| G-CVAE | plus a Gaussian posterior | 1.45 |
| G-NOISE, min-of-K (K = 4) | 3 extra no-grad forward passes of about ⅓ step each | 2.7 |
| DRP-Gen (+8% FLOPs augmentation) | | 1.45 |
| DRP-Tok (+π_φ, ≈ +15% step) | | 2.5 |
| standard eval (fwd1 / fwd2 + FVD + COV) | 0.09–0.16 | 0.13 |
| D1-core-style corruption series (M4) | 0.17–0.21 | 0.20 |
| Phase 3 eval (variance decomposition 32,768 + coupled 16,384 + standard), scaled from D1-core (≈ 40k samples in 0.2 h) | | 0.30 |
| Phase 2 mechanistic M1–M3 (decodes only) + M5 checkpoints | | 0.11 |
| smoke tests per new script | Study 2 smokes 0.12–0.16 | 0.15 |

**Packing:**
- Study 2 ran 32.0 job-hours in 11.43 union hours, a factor of 2.80 with at most 3 concurrent GPU jobs.
- Planning uses **2.6**, a margin for other users' load.
- If the packing measured after the first 5 union hours is below 2.4, the lowest-priority items of the tier are dropped
  in the stated order. They are never squeezed in by over-running the cap.

**Memory per process:**
- tokenizer training 1.5–2.5 GB measured; DRP-Tok ≤ 3 GB estimated;
- generator training ≤ 7.2 GiB budget (Study 2 MEM_TRAIN);
- eval ≤ 8.4 GiB (MEM_EVAL).
- At most 3 concurrent, and the scheduler checks free memory before each launch. Other users' processes are never
  touched.

**CPU:**
- Scoring is CPU-bound on this VM, with frequent native crashes: Study 2 had 1,440 supervised attempts, 1,367 of them
  access violations.
- CPU wall-clock is budgeted separately: about 1.5 h of supervised scoring per generator for the Phase 3 eval, about
  0.7 h for a standard eval. It is not counted against the GPU cap.
- The GPU-side locator already runs in the generation stage.

## 2. Tiers (detail in ROADMAP.md)

| tier | contents | job-h | union-h at 2.6 | at the measured 2.8 |
|---|---|---|---|---|
| **12 h** | S3-0 smokes (0.5) + S3-1 replication (11.0) + S3-2 Phase 3 core (15.0) | 26.5 | 10.2 | 9.5 |
| **36 h** | 12 h tier + S3-3 Phase 2: 15 new fraction runs + A-can + R-pub, M1–M3 / M5 on all, M4 on 6 (65.3) | 91.8 | 35.3 | 32.8 |
| **72 h** | 36 h tier + S3-4 Phase 3 extension (8.5) + S3-5 half replicate of the fraction (30.2) + S3-6 DRP, 3 seeds + 3 ablations × 2 (39.8) + S3-7 harder simulator (11.5) | 181.8 | 69.9 | 64.9 |

## 3. Line items

**S3-1 (replication):**
- exact A tokenizer seed 1 + generator: 2.2 + 1.33 + 0.33 = 3.86;
- A_ovr seed 1 tokenizer + generator: 3.86 (this is also Phase 2 run 16, seed 1);
- generator-seed replicates on the frozen seed-0 tokenizers (A_ref240 s41, A_ovr s41): 2 × (1.33 + 0.33) = 3.32;
- **total 11.0.**

**S3-2 (Phase 3 core, frozen A_ovr seed 0):**
- G-HIER has 2 seeds already: Study 2's seed 40, plus seed 41 from S3-1;
- G-LAT × 2: 2.82; G-NOISE × 2: 5.40; G-NOISE-naive: 1.41; G-MASK: 1.33; G-FLAT: 1.33;
- Phase 3 eval × 9 generators: 2.70;
- **total 15.0.**

**S3-3 (Phase 2, 36 h):** 17 runs × (2.2 + 1.33 + 0.13 + 0.11) = 64.1, plus M4 on 6 runs, 1.2. **Total 65.3.**

Priority order inside S3-3, if the packing guard trips:
1. the 16-run fraction, which must be completed as a block or not interpreted;
2. A-can;
3. R-pub.

**S3-4 (72 h):** G-CVAE × 2 (2 × 1.45 + 0.6) = 3.5; Phase 3 on the A-can tokenizer, G-LAT + G-NOISE + eval = 5.0.

**S3-5 (72 h):** a second seed of 8 fraction runs, the quarter-fraction defined by I = ABCDE = ABC. That gives pure
error with 8 df while keeping the main effects balanced. 8 × 3.77 = 30.2.

**S3-6 (72 h):**
- DRP-Tok × 3 seeds + DRP-Gen: 3 × (2.5 + 1.45 + 0.43) = 13.1;
- ablations × 2 seeds: −L_fact, CRT-like π-without-D, −augmentation (+8% steps). 6 × (2.5 or 2.2, + 1.45 + 0.43)
  = 25.8;
- λ_F second value on one seed: 0.9;
- **total 39.8.**

**S3-7 (72 h):** simcoupled3 tokenizers A_ovr (2.2) and DRP (2.5) × 1 seed; 2 generator seeds each
(2 × 1.33 + 2 × 1.45 = 5.56); Phase 3 eval × 4 (1.2). **Total 11.5.** S3-7 runs last. If the cap requires it, it is cut to
one generator seed per arm (−2.8 job-h), and it is then reported as exploratory.

## 4. What does **not** fit
- A second tokenizer seed of the full 16-run fraction (≈ 64 job-h).
- G-Flex (≈ 5).
- 480k continuations (4 × 1.33).
- The real-video stage.

Each is requested separately if a decision node calls for it.

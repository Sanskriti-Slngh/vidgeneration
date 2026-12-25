# Study 2 compute plan

> **Amendment 1 (2026-12-25).** Hard cap 12.0 union GPU-h for Study 2 on its own ledger. The fallback order in §3 is
> superseded by prereg/S2.md §2. The provisional amended estimate is in §6 below; it is revised from measured profiling
> (S2-0b) before the execution schedule is committed.

**Unit.** Union GPU-hours on the shared 24 GB TITAN RTX: the union of job intervals, as counted by `tools/ledger.py` in Study 1. These are **planning scenarios, not approved budgets**.

## 1. Measured throughput from Study 1 (basis of the estimates)

Isolated measurements, fp16 autocast, from `results/throughput_raw.json` (E0 profile, shared GPU):

| unit | measured |
|---|---|
| tokenizer step, batch 16: A / Q (B) | 0.123 s / 0.149 s |
| generator train step, batch 32 | 0.273 s |
| generator forward pass, batch 256 | 0.244 s |
| decode, batch 256 | 0.747 s |
| peak memory of the profile (includes a 256-video decode) | 13.65 GB |

Full runs in Study 1, wall clock while 2–4 jobs shared the GPU (`runs/s1/*/log.jsonl`):

| job | wall clock |
|---|---|
| tokenizer A, 25k steps (400k videos) | 7,245 s |
| tokenizer B, 25k steps | 8,366 s |
| tokenizers C / D (17.3k steps, half on pairs) | 8,300 / 9,028 s |
| generators A–D, 480k videos | 9,455–11,066 s each |

**Ledger.** Study 1 in total used 13.93 union-h: E0 1.52 h; 4 tokenizers, 4 generators, all evaluations, 4 probes (about 1.5 h each) and the diagnostics about 12.4 h.

**Planning units derived from these**, packed up to 3 jobs:

| unit | union-h | basis |
|---|---|---|
| tokenizer, 400k videos | 0.80 | isolated 0.85 (A) – 1.03 h (Q); about 1.3× packing gain, as measured |
| tokenizer B_res (4 decoder passes per step) | 1.00 | +25% FLOPs |
| generator, 480k videos | 0.90 | isolated 1.14 h |
| generator, 240k-video schedule | 0.45 | |
| generator, 480k + 15% (repair or compute control) | 1.05 | |
| generator, 1.44M videos | 2.70 | |
| fwd-core evaluation (fwd1, fwd2, 84-token prefix, ceilings, COV 256×16, I3D, substitution test) | 0.20 | Study 1 fwd2-only checkpoint evaluations: 0.13–0.19 h |
| full sampler evaluation incl. the controlled revision pair | 0.50 | |
| decoder adaptation variant, M1 (5k steps + re-decode + score) | 0.15 | + 0.05 h per generator for sample caching |
| scoring | CPU, 0 | |

These depend on other users' load. The Study 1 wall-clock times vary by ±15% between arms run at the same time. **Every estimate carries ±25% uncertainty**, which is why each plan holds a contingency.

## 2. Per-stage estimates

| stage | content | union GPU-h | peak memory per process (estimate; measured in S2-0b) |
|---|---|---|---|
| S2-0 | profiling 0.15 + code smoke / resume tests 0.2 (metric validation, pools and simulator v2 are CPU) | 0.35 | ≤ 6 GB |
| S2-1 | controlled revision pair (A, B; R 4 / 8; full / eighth) 0.4, corrected CI 0.1, repair curve 0.15, best-of-N 0.1 | 0.75 | ≤ 5 GB |
| S2-3a | natural errors at scale (A, B) | 0.10 | ≤ 4 GB |
| S2-3b | M1: 6 variants on B + 2 on A + caching | 1.30 | ≤ 5 GB |
| S2-2 | 4 tokenizers (3.4) + 4 screen generators (1.8) + 3 reference / context generators (1.35) + 7 fwd-core evaluations (1.4) | 7.95 | ≤ 6 GB |
| S2-2C | A, B: 2 new pipelines each (3.8 + 3.8); 2 selected arms: 1 new generator + 2 new pipelines each (4.9 + 4.9); full evaluations for the seed-0 pipelines (0.4) | 17.8 | ≤ 6 GB |
| S2-4 | 5 generators at 1.05 + 5 fwd-core evaluations | 6.25 | ≤ 5 GB |
| S2-4C | 3 arms × 2 more pipelines (generators + evaluations) + 1 repair run on the override arm | 6.25 | ≤ 5 GB |
| S2-5 | critic 0.3 + revision training / evaluation (conditional; else reallocated to S2-6) | 4.0 | ≤ 6 GB |
| S2-6 | simulator v2: 3 arms × 2 pipelines × (0.8 + 0.9 + 0.2) + repair overhead | 11.7 | ≤ 6 GB |
| S2-7 | A, B at 1.44M videos + evaluations | 5.8 | ≤ 4 GB |
| S2-8 | M3: one variant + 2 controls (reduced scope) + decoder swap | 4.5 | ≤ 7 GB |

## 3. The three plans

| plan | stages | planned | contingency | cap |
|---|---|---|---|---|
| **12 h** (overnight) | S2-0, S2-1, S2-3a, S2-3b, S2-2 | 10.45 | 1.55 | **12.0** |
| **36 h** | plan 12 + S2-2C + S2-4 | 34.5 | 1.5 (shared with plan 12's) | **36.0** |
| **72 h** | plan 36 + S2-4C + S2-5 (or reallocated) + S2-6 + S2-7 + S2-8 | 66.75 | 5.25 (includes plan 12's 1.55) | **72.0** |

**If contingency runs out:**
- Plan 12: the S2-2 screen arm B_flat is dropped first, and C2's M1-unpaired variant second.
- Plan 36: S2-2C's second selected arm drops to 2 pipelines.
- Plan 72: S2-8 is dropped first.

Each drop is recorded as a technical shortfall, not as evidence.

## 4. Schedule shape (plan 12)

- **t = 0.** CPU work runs on the CPU, not the GPU, alongside everything: S2-0a metric validation, 0c pools, 0e simulator v2.
- **t ≈ 0:** S2-0b + 0d (0.35 h, 1 slot).
- **t ≈ 0.4 h:** S2-2 tokenizers A_T, A_ovr, B_res in 3 slots (about 2.3 h wall each when packed).
- **t ≈ 2.7 h:** B_flat tokenizer, plus the A_ref240 / B_ref240 / B_ctxA240 generators.
- Then the screen generators as their tokenizers finish.
- S2-1, S2-3a and S2-3b (short jobs) fill free slots when a long job ends.
- **Expected wall clock:** about 9–11 h, depending on the other users' load. The ledger cap of 12.0 union-h stops everything.

## 5. Safeguards

Specified in ARCHITECTURE.md §7 and EXPERIMENT_ROADMAP.md §0.5:
- the hard ledger cap per plan;
- a per-job wall-clock limit of 1.5× the estimate (a clean exit at a checkpoint, resumable);
- a per-process GPU memory fraction of 0.30 or 0.35, and a free-memory check before each launch;
- failed and crashed attempts are counted;
- other users' GPU programs are never touched;
- a CPU crash supervisor with resumable CPU jobs (this VM's native crashes: 11 in this audit's A2 alone).

## 6. Amendment 1: provisional estimate for the approved 12 GPU-h stage (before profiling)

Units as in §1 (3-way packing). Revised in §7 from S2-0b measurements before the schedule is committed.

| priority | item | union GPU-h |
|---|---|---|
| 1 | S2-0: smoke runs of every new arm and script, resume tests, profiling | 0.40 |
| 2 | D1 on Study 1 A and B (all k, X, cases; COV subset) | 0.50 |
| 3 | B_flat tokenizer 0.80 + generator 0.45; B_fine generator 0.45 | 1.70 |
| 3 | references A_ref240, B_ref240 (needed by every screen) | 0.90 |
| 4 | A_att tokenizer 0.85 + generator 0.45 | 1.30 |
| 5 | A_T tokenizer 0.80 + generator 0.45 | 1.25 |
| 6 | A_ovr 0.80 + 0.45; B_res 1.00 + 0.45 | 2.70 |
| 3–8 | fwd-core evaluation incl. D1-core, 9 generators × 0.10 | 0.90 |
| 7 | H9 pair, CI_fine, natural errors (H6) | 0.60 |
| 8 | B_ctxA generator | 0.45 |
| — | **subtotal, items 1–8** | **10.70** |
| §1.1 | B_ref240 seed 41 + evaluation | 0.55 |
| 9 | decoder adaptation, reduced (only if ≥ 1.0 h projected to remain) | 0.65 |
| — | contingency within the cap (without items §1.1 and 9) | 1.30 |

## 7. Amendment 1: revised from S2-0b measurements (execution schedule)

**Measured** (`results/s2/profile.json`, `flops_arms.json`, smoke logs):
- Isolated tokenizer step times are 0.118–0.197 s.
- With 3 tokenizers sharing the GPU, the step takes 0.327 s (B, B_flat) or 0.380 s (B_res). That is a packing gain of 1.33×.
- Generator: train step 0.123 s isolated (b32, without encoding); one pass at b256 takes 0.244 s; the controlled fwd1 sampler
  takes 1.09 s per 256 contexts (8% above Study 1's sampler).
- Already spent on S2-0 (tests, resume checks, profiling, smoke runs, the 1,500-step collapse check): **0.37 h**.

| priority | item | basis | union GPU-h |
|---|---|---|---|
| 1 | S2-0 (spent) | ledger | 0.37 |
| 2 | D1 on A and B, full plan (about 105 det2 + 75 dev2 items each, token KL, COV) | about 1.4 s per 256-video item batch, isolated | 0.60 |
| 3 | B_flat tokenizer (25k × 0.327 s / 3) | packed | 0.76 |
| 3 | generators B_ref240, A_ref240, B_flat, B_fine (4 × 0.45) | Study 1: 480k = 0.9 | 1.80 |
| 4 | A_att tokenizer 0.81 + generator 0.45 | | 1.26 |
| 5 | A_T tokenizer 0.74 + generator 0.45 | | 1.19 |
| 6 | A_ovr tokenizer 0.62 + generator 0.45; B_res tokenizer 0.88 + generator 0.45 | | 2.40 |
| 3–8 | fwd-core + D1-core for 9 generators (about 0.13 h isolated each) | | 0.90 |
| 7 | H9 pair (2 arms × 2 variants × fb/blind, R ≤ 8), CI_fine (2 × 128 contexts × 20 tokens × ≤ 33 candidates), H6 | | 0.55 |
| 8 | B_ctxA generator | | 0.45 |
| — | **projected total for items 1–8** | | **10.28** |
| §1.1 | B_ref240 seed 41 + evaluation | | 0.55 → 10.83 |
| 9 | decoder adaptation: runs only if ≥ 1.0 h is projected to remain after §1.1 | projected remainder 1.17 | marginal; decided at that point from the live ledger |

**Schedule.** At most 3 GPU jobs at a time, launched in priority order as their dependencies are met. Short D1 / evaluation
jobs fill slots between the long ones.

**Wall-clock limits.** Each job's limit is 1.5× its packed estimate:
- tokenizers 4.0 h (B_res 4.5 h);
- generators 2.5 h;
- evaluations 1.5 h.

**Hard stop.** The scheduler watchdog stops launching at 11.8 h live. It terminates its own jobs at 12.0 h.

# UA-HRC implementation plan (grounded in the current code)

Status: plan only, 2026-12-31. Nothing in here has been implemented. The rules for any implementation:
- It goes in **new files** on branch `ua-hrc-design`.
- Existing HRC and SD-HRC modules (`hrc_model.py`, `hrc_loss.py`, `hrc_sample.py`, `hrc_lik.py`, `hrc_eval.py`,
  `hrc_sd*.py`) are imported read-only and never edited, in the same way `hrc_sd.py` subclasses `HRCGen`.
- Checkpoints and preregistered results are not touched.

Line references are to the files as of commit 8b99d46.

## 1. How the current code represents and uses concepts

| aspect | where | what it does | consequence for UA |
|---|---|---|---|
| slot counts | `hrc_model.py`: `K1, K2, C1, C2 = 8, 16, 256, 256`; `OFF_Z1/OFF_Z2/OFF_V`; `SEQ = 684` | module-level constants, imported by `hrc_loss`, `hrc_sample`, `hrc_lik`, `hrc_eval`, `hrc_sd` | K_max = 16 must stay; variable K is done by **hiding**, not by changing K2 |
| slot inputs | `HRCGen.z_emb[lvl]` (C + 1 rows, last = [MASK]), `z_pos[lvl]` (K, D), `z_type` | `embed_z` maps ids or straight-through rows to vectors; `forward_hrc` swaps hidden slots for [MASK] + position + type | "inactive" slot = hidden slot: shape-compatible with E2 checkpoints |
| generator M | `forward_hrc`: one bidirectional transformer over [ctx 320 \| z¹ 8 \| z² 16 \| v 340] | video tokens attend to every slot at every layer; slot logits come from the same pass | the decoder reads z² everywhere; no separate decoder to make variable-length |
| backbone | `ncm_mac/src/common.Transformer.forward(x, mask=None, …)` | any sequence length, optional mask | inactive slot tokens can be **dropped** (at most 2.3% compute saving) or kept as [MASK] |
| posterior E | `PostEnc`: 16 learned queries `q2` with `XBlock`s; `logits2(mem, csum, z1_rows)` | `XBlock.forward(x, mem, self_mask=None)`: **full self-attention among the 16 queries**, cross-attention to the 340 true-code embeddings plus z¹ | the current posterior is **not prefix-consistent**; `self_mask` already exists, so a causal mask needs no new module (but it changes the function, so fine-tuning is required) |
| prior | M's z² logits at hidden slot positions (`hrc_sample.prior_plan`) | z² is sampled in 2 passes, counts (5, 11), order `kd.perm(16, a=12)` (keyed random) | prefix generation needs an **index-order** schedule over active slots only |
| objective | `hrc_loss.step_loss` (`pick`, roles R, R1, R2, R0, A, B, P, V, RH) | R/RH rows see all of z²; R1/R0 rows hide all of z²; B rows: KL(q² ‖ p_fac(z² \| c, z¹)) with per-slot free bits λ = 0.5 (`rate_term`); P rows: ARDM over one level's slots | the decoder has **never seen a partial z²**, so E2 at K = 4 or 8 is off-distribution; free bits pay each slot up to 0.5 nats |
| likelihood eval | `hrc_lik.lik_stats` / `rec_ardm(model, ctx, codes, z1, z2, h1, h2, masks)` | true-future ARDM reconstruction under any hiding pattern h1, h2 | **reusable as-is** for per-K true-future gains: pass h2 = tail mask |
| generation eval | `hrc_eval.item_cond` → `HS.realize(m, x, ids, r_seed, z1, z2, z1_hid, z2_hid)`; `stage_score` (LEGAL, VREF, tracks) | realization with arbitrary hidden slots and a keyed realization seed | **reusable**: per-K generation is `realize` with `z2_hid` = tail mask; fresh realizations use new `r_seed` |
| compute | `hrc_cost.py` (`FlopCounterMode`), `results/hrc/cost_cpu.json` | 147.8 GFLOPs per sample, 8 passes | reuse to count per-policy FLOPs |

## 2. Components to add (new files only)

### 2.1 `hrc/hrc_ua.py`: model

```python
class UAGen(HM.HRCGen):
    """HRCGen + (i) causal fine-posterior flag, (ii) allocator head. K_SET = (0, 4, 8, 12, 16)."""
    def __init__(self, causal_q2=True, **kw):
        super().__init__(**kw)
        self.causal_q2 = causal_q2
        self.alloc = AllocHead(self.D, n_out=len(K_SET))   # MLP on [ctx summary ; pooled z1 embedding]
    def posterior_logits(...)                              # same as HRCGen, but b2 blocks get a causal self_mask
```

- **Causal posterior.** Re-implement `logits2` in the subclass. Pass `self_mask = tril(16, 16)` to each `XBlock` of
  `post.b2`. The parameters are unchanged, so E2's `gen.pt` loads with `strict=False`, missing only `alloc.*`. Add a
  `load_from_hrc`-style assertion, as `hrc_sd.load_from_hrc` does.
- **Allocator head.** The input is `x_ctx.mean(1)` (as `SDGen.ctx_summary`) concatenated with the mean of the
  embedded z¹ slots. The output is predicted gains Δ̂_K for K ∈ K_SET (regression, §2.3), not a softmax over K.
  - The head is tiny (about 0.1 M parameters). It can be trained **on CPU** from saved per-K gain labels once those
    labels exist, which keeps GPU use to label computation.
- **Tail mask.** `tail_mask(K, B)` returns (B, 16) bool, True for slot index ≥ K.

### 2.2 `hrc/hrc_ua_loss.py`: nested-dropout objective

Copy `hrc_loss.step_loss` into `ua_step_loss`, following the precedent of `hrc_sd.sd_step_loss`. Keep a
`legacy=True` path that reproduces `HL.step_loss` exactly when nesting is off and the posterior is non-causal, with a
test like `sd_legacy_equivalence_cpu`. The changes:

1. **Nested dropout on z² in R and RH rows.** Draw K ~ Uniform(K_SET \ {0}) per row, and set
   `z2_hid = tail_mask(K)` in place of "all visible". Tail mass is adequate by construction: each of 4, 8, 12, 16 gets
   25%. FlexTok's observation that uniform-over-length dropout under-trains late tokens is the reason for using
   groups.
   - R1 and R0 rows keep "all z² hidden" (K = 0), so K = 0 stays in-distribution.
   - R2 (z¹ hidden, z² visible) also gets nested z².
2. **Rate only on active slots.** B rows draw their own K. KL and free bits are computed over slots < K only, with
   the free-bits total held constant: λ_K = λ · 16 / K per active slot, so the free allowance does not scale with K.
   Without this, nested training keeps rewarding tail slots for carrying free bits of anything.
3. **P rows (within-level prior).** The ARDM mask is drawn over the active slots only. The prior is then trained on
   exactly the conditionals that index-order sampling uses.
4. **Nothing else changes.** Shares, weights, the relaxed warm-up and corruption are as in E2. Fine-tuning from E2
   skips the warm-up, as SD S1's fine-tune did.

### 2.3 Allocator training (no future at inference)

- **Labels.** For training contexts only (not dev2), compute Δ_K(c) = L(K = 0) − L(K) for K ∈ K_SET. L is the
  true-future ARDM reconstruction (`hrc_lik.rec_ardm` with h2 = tail mask, 4 keyed masks). Optionally add a
  generation label: LEGAL or trajectory error of `HS.realize` at K versus K = 0, with 2 realizations.
- **Fit.** The allocator regresses Δ̂_K(c, z¹) with MSE. MSE targets E[Δ_K | c, z¹], so single-future noise is
  tolerated.
- **Policy under a budget.** For a batch or evaluation set with mean budget K̄:
  1. compute the marginal gains m_K = Δ̂_K − Δ̂_{K−4};
  2. assign slots greedily by m_K until mean K = K̄ (or pick the threshold on m_K that meets the budget).
  This is the budget-constraint form (no per-slot price), by design after SD-HRC S1's price-driven collapse.
- **Why regression and not an ELBO over K.** UA_HRC_RESEARCH §2.1: likelihood and generation disagree here, and the
  ELBO-K formulation would learn "more slots where there is more information", which U0 shows does not translate into
  generation quality.

### 2.4 `hrc/hrc_ua_sample.py`: prefix sampling

`prior_plan_ua(model, ctx, ids, s_seed, K, z1_fixed=None)`:
- z¹ as in `hrc_sample.prior_plan` (2 passes).
- z²: active slots 0..K−1 only. Counts are `cosine_counts(K, 2)`; order is index order within each pass (slot i is
  committed no later than slot j > i); tail slots stay hidden.
  - With K = 0, both z² passes are skipped (6 passes in total).
  - Prefix property: if the same keys are used, extending from K to K′ > K reuses slots 0..K−1 unchanged and
    generates only K..K′−1. This needs a **separate keyed pass** for the extension, costing one extra pass.
- Realization: `HS.realize(..., z2_hid=tail_mask(K))`, unchanged.

### 2.5 K = 24 (not in the first experiment)

- This needs 8 new rows in `z_pos[1]` and `PostEnc.q2` and a fine-head capacity change. `HM.K2` is a module constant
  used everywhere, so a 24-slot model cannot be a subclass without re-plumbing `hrc_loss`, `hrc_sample` and
  `hrc_lik`: K2 = 16 is baked into `ardm_mask` sizes, `Z2_COUNTS` and the assertion in `hrc_sample`.
- It is not checkpoint-compatible. The evidence (fine KL about 6 nats of an 88.7-nat ceiling) gives no reason to
  expect a benefit. Deferred.

### 2.6 Per-segment or per-object allocation (not in the first experiment)

- Today each fine query attends to all 340 tokens (10 frames × 4 code groups), so slots are global.
- Per-segment allocation needs block-local queries, for example 4 frame blocks × 4 slots, with a block mask in the
  posterior's cross-attention. Per-object allocation needs per-digit slot groups.
- Both are new posterior architectures trained from scratch, and the same prerequisite as SD-HRC S4. They belong in
  that domain, not here.

## 3. Checkpoint compatibility

| change | loads E2 `gen.pt`? | needs training? |
|---|---|---|
| hide tail slots (K ≤ 16) at inference | yes | no, but off-distribution (the decoder never saw a partial z²) |
| causal fine posterior | yes (same parameters) | yes (the function changes) |
| nested-dropout objective | yes | yes (fine-tune) |
| allocator head | yes (new keys only) | labels on GPU; fit on CPU |
| dropping inactive tokens from the sequence | yes | no, but should be trained consistently (dropped ≠ [MASK]) |
| K = 24, per-segment or per-object slots | no | from scratch |

## 4. CPU tests to write before any GPU use (in `tests/test_hrc.py`, new functions)

1. `ua_legacy_equivalence_cpu`: with nesting off and a non-causal posterior, `ua_step_loss` equals `HL.step_loss`
   bit for bit (same random-draw order).
2. `ua_prefix_posterior_cpu`:
   - with `causal_q2`, the logits of q² slots < K are identical when the inputs of queries ≥ K are perturbed;
   - without it, they differ (a positive control).
3. `ua_tail_mask_forward_cpu`:
   - at K = 16, `forward_hrc` with `tail_mask(16)` equals the E2 forward;
   - the content of hidden tail slots does not affect the outputs (as the existing hidden-slot test).
4. `ua_rate_active_only_cpu`: the B-row KL and free bits count only active slots, and the free-bits total is constant
   in K.
5. `ua_prefix_sampling_cpu`: `prior_plan_ua` with K then K′ (same keys, extension pass) leaves slots < K unchanged;
   K = 0 makes 6 M calls (`HS.CALLS.m`).
6. `ua_allocator_budget_cpu`: the greedy policy meets the mean-K budget exactly on a fake gain table; ties are broken
   deterministically.
7. `ua_random_policy_matched_cpu`: the random allocation has the same mean K and the same K histogram as the UA
   policy (a permutation of the UA assignments across contexts).
8. `ua_oracle_policy_cpu`: the oracle uses only labels computed on the evaluation future and is flagged
   `diagnostic_only` in the output.
9. `ua_flops_cpu`: the FLOPs-per-sample table of UA_HRC_RESEARCH §2.4 is reproduced with `hrc_cost.flops` (K = 0 is
   about −25%, K = 4 to 16 within 1%).
10. `ua_no_eval_leak_cpu`: allocator label contexts and evaluation contexts are disjoint (the analogue of the D0
    overlap check).

## 5. Execution wrappers (following the S1 runner's safety pattern)

- `hrc_ua_train.py` (a fine-tune from E2; copy of `hrc_sd_train.py`).
- `hrc_ua_eval.py` (labels, generation per policy, scoring).
- `hrc_ua_run.py` (phases plus budget check).

Each GPU phase calls `H.require_gpu_approval` and requires a `runs/hrc/UA_APPROVED` marker. It refuses if ledger +
estimate exceeds the UA limit (`s1_budget_check` pattern), stops cleanly on failure, and records union hours in the
ledger. CPU phases assert `not torch.cuda.is_initialized()`.

## 6. Effort estimate (implementation, CPU)

| item | size |
|---|---|
| `hrc_ua.py` (subclass, causal posterior, allocator, tail mask) | about 150 lines |
| `hrc_ua_loss.py` (step-loss copy with 3 changes, legacy path) | about 250 lines |
| `hrc_ua_sample.py` | about 80 lines |
| `hrc_ua_eval.py` + runner | about 400 lines (reusing `hrc_lik`, `hrc_eval.stage_score`, `hrc_sd_eval` statistics) |
| tests (10) | about 300 lines |

Roughly the size of the SD-HRC S1 implementation. No GPU is needed to write or test it.

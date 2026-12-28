# PPL-2 report (in progress: Stage I and pilot final; Stage II pending)

Protocol: `PROTOCOL_PPL2.md` (committed 9aaf0a8 before any outcome; amendment A1 = priority order only). Ledger: `results/s3/ppl2/gpu_ledger.json` (cap 15 union GPU-hours).

## Stage I: dedicated prior on the frozen G-LAT posterior (`results/s3/ppl2/stage1_readout.json`)

**Setup:** DP is trained on the frozen G-LAT codes. Sampling uses G-LAT's four-pass plan sampler and the frozen G-LAT realizer.

dev2 val (2,048 contexts) and COV (256 × 16); paired bootstrap 95% CIs:

| seed | arm | precision | COV / ceiling | spread ratio | IDN failure |
|---|---|---|---|---|---|
| 40 | G-LAT PRIOR | 0.174 [0.158, 0.191] | 0.383 [0.344, 0.424] | 0.729 | 0.746 |
| 40 | G-LAT ORACLE | 0.532 [0.510, 0.554] | 0.309 | 0.240 | 0.606 |
| 40 | **DP PRIOR** | **0.209 [0.192, 0.228]** | **0.454 [0.413, 0.496]** | 0.793 | 0.732 |
| 40 | G-HIER | 0.536 | 0.762 | 0.863 | 0.461 |
| 40 | G-FLAT | 0.519 | 0.739 | 0.836 | 0.399 |
| 41 | G-LAT PRIOR | 0.185 [0.168, 0.202] | 0.421 [0.381, 0.461] | 0.839 | 0.741 |
| 41 | G-LAT ORACLE | 0.525 [0.504, 0.547] | 0.298 | 0.238 | 0.588 |
| 41 | **DP PRIOR** | **0.196 [0.180, 0.214]** | **0.471 [0.429, 0.512]** | 0.896 | 0.711 |
| 41 | G-HIER | 0.532 | 0.776 | 0.841 | 0.486 |

**Prespecified criteria (§6.1):**

| | seed 40 | seed 41 | threshold |
|---|---|---|---|
| gap recovery (DP − G-LAT) / (ORACLE − G-LAT) | 0.098 [0.044, 0.151] | 0.033 [−0.027, 0.091] | ≥ 0.5 |
| r_ctx (DP; G-LAT for reference) | 0.022 [0.015, 0.031] (G-LAT 0.010) | 0.042 [0.026, 0.061] (G-LAT 0.027) | ≥ 0.5 |
| collapse checks (COV, spread, diversity) | pass | pass | pass |

**Reading (prespecified):** a dedicated prior on this representation does not recover the gap. Point by point:
- **Effect size:** DP improves precision slightly at seed 40 (+0.035 [0.016, 0.055]); at seed 41 the change is +0.011 and the CI includes 0.
- **Coverage:** COV / ceiling improves by about 0.05–0.07.
- **Baselines:** DP remains about 0.31–0.34 below G-HIER and G-FLAT in precision.
- **Caveat (per the protocol):** this is not proof that the representation is intrinsically unpredictable. Only one prior architecture and one training length were tested.

**Context use (`ctxuse.json`).** Prior CE per hidden plan token on the VALID posterior plans, correct vs shuffled context:

| | seed 40, m = 0 | seed 40, m = 1 | seed 40, m = 8 | seed 41, m = 0 |
|---|---|---|---|---|
| G-LAT joint prior: CE (ΔCE_ctx) | 6.38 (+0.73) | 4.31 (+0.27) | 3.27 (+0.08) | 6.29 (+0.77) |
| DP: CE (ΔCE_ctx) | 6.32 (+0.84) | 4.58 (+0.37) | 3.47 (+0.08) | 6.11 (+0.87) |

Here m = 0 means all 20 slots are hidden. Uniform over 1,024 codes is 6.93 nats.

**What the table shows:**
- **Context use:** both priors use the context; ΔCE_ctx > 0 at m = 0.
- **Strength:** the information is weak. CE with all slots hidden is only 0.6–0.8 nats below uniform.
- **Reliance on committed tokens:** once a single plan token is visible, CE falls by about 2 nats and the context effect shrinks by about 3×. The priors rely mostly on the plan tokens already committed: the "relies excessively on earlier plan tokens" pattern of §4.2.

**Plan agreement under a context swap** (dev2 val, identical keys): G-LAT 0.49 / 0.46 and DP 0.37 / 0.32 (s40 / s41). Under a key swap with a fixed context, agreement is 0.001–0.003. Sampled plans are therefore determined mainly by the sampling keys and earlier tokens, and much less by the context.

## β pilot (`results/s3/ppl2/beta_selection.json`; seed 39, 120k videos, pilot pool 1,024 contexts)

| β | PRIOR precision | posterior gain (nats / token) | ORACLE CE | context-only rate (nats / slot) | ΔCE_ctx at m = 0 | live codes |
|---|---|---|---|---|---|---|
| 0 | 0.262 [0.235, 0.289] | 2.621 | 3.601 | 1.708 | 1.071 | 1,024 |
| 0.1 | 0.264 [0.237, 0.290] | 2.527 | 3.609 | 1.563 | 1.005 | 1,024 |
| 0.3 | 0.282 [0.255, 0.311] | 2.462 | 3.614 | 1.379 | 0.961 | 1,024 |
| 1 | 0.257 [0.230, 0.284] | 2.337 | 3.630 | 1.194 | 0.898 | 1,024 |

- **Collapse checks:** all β > 0 pass.
- **Rule (§3.4):** the highest precision is at β = 0.3. β = 0.1 is within 0.02 and has the larger posterior gain, so **β\* = 0.1**, applied as committed.
- **Pilot observation** (not a test): the rate falls with β (1.71 → 1.19 nats), while ΔCE_ctx also falls slightly. In the pilot, the predictability pressure lowers the rate by making the posterior less informative, not by making it more context-dependent.

## Stage II / III (pending)

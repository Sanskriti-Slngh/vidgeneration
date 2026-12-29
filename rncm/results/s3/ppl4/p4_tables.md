## Absolute sampled-plan results (PRIOR; ORACLE = posterior plan of the true future)

**s40**

| arm | precision | COV / ceiling | IDN failure | spread ratio | ORACLE precision |
|---|---|---|---|---|---|
| CAB | 0.478 | 0.756 | 0.638 | 0.821 | not run |
| C0 | 0.441 | 0.705 | 0.539 | 0.843 | not run |
| AH | 0.310 | 0.635 | 0.633 | 0.876 | 0.672 |
| AS | 0.331 | 0.662 | 0.579 | 0.895 | 0.699 |
| SH | 0.345 | 0.653 | 0.600 | 0.861 | 0.653 |
| SS | 0.435 | 0.690 | 0.563 | 0.870 | 0.672 |
| GFLAT | 0.519 | 0.739 | 0.399 | 0.836 | not run |
| GHIER | 0.536 | 0.762 | 0.461 | 0.863 | not run |

**s41**

| arm | precision | COV / ceiling | IDN failure | spread ratio | ORACLE precision |
|---|---|---|---|---|---|
| CAB | 0.460 | 0.717 | 0.584 | 0.832 | not run |
| C0 | 0.415 | 0.690 | 0.558 | 0.878 | not run |
| AH | 0.314 | 0.616 | 0.621 | 0.895 | 0.686 |
| AS | 0.327 | 0.652 | 0.577 | 0.907 | 0.712 |
| SH | 0.347 | 0.664 | 0.598 | 0.851 | 0.607 |
| SS | 0.388 | 0.670 | 0.580 | 0.874 | 0.649 |
| GFLAT | 0.504 | 0.726 | 0.471 | 0.841 | not run |
| GHIER | 0.532 | 0.776 | 0.486 | 0.841 | not run |

## Factorial contrasts (primary family, Holm within seed)

| measure | contrast | s40 est [95% CI] | s41 est [95% CI] | status |
|---|---|---|---|---|
| precision | selection | +0.070 [+0.051, +0.089] H | +0.047 [+0.028, +0.064] H | U |
| precision | target | +0.056 [+0.037, +0.074] H | +0.027 [+0.009, +0.045] H | U |
| precision | interaction | +0.068 [+0.031, +0.105] H | +0.028 [-0.008, +0.065] | U |
| cov_over_ceiling | selection | +0.023 [+0.007, +0.040] H | +0.033 [+0.016, +0.050] H | U |
| cov_over_ceiling | target | +0.032 [+0.015, +0.049] H | +0.021 [+0.005, +0.037] H | L |
| cov_over_ceiling | interaction | +0.010 [-0.022, +0.041] | -0.030 [-0.066, +0.005] | U |
| idn_failure | selection | -0.025 [-0.043, -0.006] H | -0.010 [-0.029, +0.009] | L |
| idn_failure | target | -0.046 [-0.064, -0.027] H | -0.031 [-0.049, -0.013] H | U |
| idn_failure | interaction | +0.018 [-0.020, +0.055] | +0.027 [-0.009, +0.064] | U |

## Simple effects vs AH (simple family, Holm within seed)

| measure | cell − AH | s40 | s41 | status |
|---|---|---|---|---|
| precision | AS | +0.021 [-0.004, +0.047] | +0.013 [-0.013, +0.039] | L |
| precision | SH | +0.036 [+0.009, +0.062] H | +0.033 [+0.007, +0.058] H | U |
| precision | SS | +0.125 [+0.099, +0.152] H | +0.073 [+0.048, +0.099] H | S+ |
| cov_over_ceiling | AS | +0.027 [+0.003, +0.052] | +0.036 [+0.012, +0.058] H | U |
| cov_over_ceiling | SH | +0.019 [-0.003, +0.041] | +0.048 [+0.023, +0.073] H | U |
| cov_over_ceiling | SS | +0.055 [+0.031, +0.079] H | +0.053 [+0.030, +0.076] H | S+ |
| idn_failure | AS | -0.055 [-0.081, -0.028] H | -0.045 [-0.070, -0.019] H | U |
| idn_failure | SH | -0.034 [-0.059, -0.007] | -0.024 [-0.050, +0.003] | U |
| idn_failure | SS | -0.071 [-0.097, -0.044] H | -0.041 [-0.067, -0.015] H | U |

(H = Holm-rejected)

## Levels

```json
{
 "level_A": {
  "statuses": {
   "selection": "U",
   "target": "U",
   "interaction": "U"
  },
  "simple": {
   "AS": "L",
   "SH": "U",
   "SS": "S+"
  },
  "level_A": false,
  "explanation": "neither code selection nor the prior target explains the gap (gap left unresolved; not attributed to the STE or codebook timing, which were not tested)",
  "harms": []
 },
 "level_B": {
  "AS": {
   "prior_gain": "L",
   "cov_not_worse": true,
   "idn_not_worse": true,
   "oracle_non_inferior": true,
   "gap_reduced": false,
   "level_B": false
  },
  "SH": {
   "prior_gain": "U",
   "cov_not_worse": true,
   "idn_not_worse": true,
   "oracle_non_inferior": false,
   "gap_reduced": true,
   "level_B": false
  },
  "SS": {
   "prior_gain": "S+",
   "cov_not_worse": true,
   "idn_not_worse": true,
   "oracle_non_inferior": false,
   "gap_reduced": true,
   "level_B": false
  }
 },
 "level_C": {
  "AH": {
   "level_C": false,
   "exceeds_both_on_precision": false,
   "ppl2_0_05_standard": false,
   "c0_level_with_oracle_0_60": false
  },
  "AS": {
   "level_C": false,
   "exceeds_both_on_precision": false,
   "ppl2_0_05_standard": false,
   "c0_level_with_oracle_0_60": false
  },
  "SH": {
   "level_C": false,
   "exceeds_both_on_precision": false,
   "ppl2_0_05_standard": false,
   "c0_level_with_oracle_0_60": false
  },
  "SS": {
   "level_C": false,
   "exceeds_both_on_precision": false,
   "ppl2_0_05_standard": false,
   "c0_level_with_oracle_0_60": false
  }
 }
}
```

## Shares of R = C0 − AH (PRIOR precision)

| effect | s40 effect | s40 share of R | s41 effect | s41 share of R |
|---|---|---|---|---|
| R | 0.132 [+0.105, +0.158] | | 0.100 [+0.073, +0.126] | |
| selection | +0.070 | +0.53 [+0.396, +0.686] | +0.047 | +0.47 [+0.295, +0.668] |
| target | +0.056 | +0.42 [+0.289, +0.567] | +0.027 | +0.27 [+0.094, +0.443] |
| interaction | +0.068 | +0.52 [+0.222, +0.904] | +0.028 | +0.28 [-0.078, +0.750] |
| simple_AS | +0.021 | +0.16 [-0.036, +0.337] | +0.013 | +0.13 [-0.149, +0.357] |
| simple_SH | +0.036 | +0.27 [+0.074, +0.447] | +0.033 | +0.33 [+0.082, +0.552] |
| simple_SS | +0.125 | +0.95 [+0.771, +1.171] | +0.073 | +0.73 [+0.512, +0.986] |

## Secondary levels per cell (estimates)

**s40**

| cell | oracle_precision | within_model_gap | valid_precision | kl_m0 | kl_m1 | kl_m8 | ce_prior_own | kl_q_prior | H_q | maxp | sel_eq_argmin | within_context_diversity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AH | 0.672 | 0.363 | 0.657 | 1.799 | 1.490 | 0.559 | 3.795 | 2.273 | 3.057 | 0.242 | 1.000 | 19.180 |
| AS | 0.699 | 0.368 | 0.671 | 1.651 | 1.359 | 0.544 | 4.089 | 1.803 | 3.123 | 0.234 | 1.000 | 19.670 |
| SH | 0.653 | 0.308 | 0.635 | 1.267 | 1.043 | 0.354 | 6.036 | 2.358 | 3.682 | 0.126 | 0.129 | 19.937 |
| SS | 0.672 | 0.237 | 0.641 | 1.848 | 1.550 | 0.603 | 5.846 | 2.235 | 3.613 | 0.139 | 0.140 | 19.878 |

**s41**

| cell | oracle_precision | within_model_gap | valid_precision | kl_m0 | kl_m1 | kl_m8 | ce_prior_own | kl_q_prior | H_q | maxp | sel_eq_argmin | within_context_diversity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AH | 0.686 | 0.371 | 0.646 | 1.874 | 1.540 | 0.638 | 3.743 | 2.216 | 3.299 | 0.194 | 1.000 | 19.188 |
| AS | 0.712 | 0.385 | 0.715 | 1.567 | 1.333 | 0.641 | 4.390 | 1.791 | 3.419 | 0.176 | 1.000 | 19.770 |
| SH | 0.607 | 0.260 | 0.577 | 1.134 | 0.906 | 0.370 | 5.986 | 2.152 | 3.836 | 0.102 | 0.103 | 19.923 |
| SS | 0.649 | 0.261 | 0.613 | 1.583 | 1.314 | 0.524 | 5.894 | 2.206 | 3.692 | 0.121 | 0.127 | 19.900 |


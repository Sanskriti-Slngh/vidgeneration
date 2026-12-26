"""Independent verification of the second review's seven criticisms (2026-12-26), against the implementation as committed
in 10b1c0a (gates.py, MECHANISM.md). Each check reproduces the reviewer's number or claim from first principles and from
the code, and records whether the criticism holds. CPU only.
  CUDA_VISIBLE_DEVICES=-1 venv python rncm/study3/audit/review2_verify.py
Writes results/s3/review2/verify.json."""
import itertools, json, math, os, subprocess, sys
import numpy as np

S3 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RNCM = os.path.dirname(S3)
OUT = os.path.join(RNCM, "results", "s3", "review2")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, S3)
# the gate module as committed before this review (10b1c0a), not the revised one
OLD = os.path.join(OUT, "_gates_10b1c0a.py")
src = subprocess.run(["git", "show", "10b1c0a:rncm/study3/gates.py"], cwd=RNCM, capture_output=True, text=True, encoding="utf-8").stdout
open(OLD, "w", encoding="utf-8").write(src)
sys.path.insert(0, OUT)
import _gates_10b1c0a as G0  # noqa: E402

R = {}
rng = np.random.default_rng(20261226)
K = 36


def expected_distinct_uniform(n, k=K):
    return k * (1 - (1 - 1 / k) ** n)


# ---------------------------------------------------------------------------------------------- 1. nested calibration
def tv(counts, p):
    q = counts / counts.sum()
    return 0.5 * np.abs(q - p).sum()


def nested_draw(P, F, mode, rng):
    """(P, F) events from a perfectly calibrated model (uniform marginal over 36). early: the prefix fixes the event;
    late: completions independent of the prefix."""
    if mode == "early":
        return np.repeat(rng.integers(0, K, (P, 1)), F, 1)
    return rng.integers(0, K, (P, F))


def check1(n_ctx=2000):
    p = np.full(K, 1 / K)
    res = {}
    for mode in ("early", "late"):
        tvs, dist = [], []
        for _ in range(n_ctx):
            E = nested_draw(16, 8, mode, rng)
            c = np.bincount(E.ravel(), minlength=K)
            tvs.append(tv(c, p)); dist.append((c > 0).sum())
        res[mode] = dict(pooled_tv=float(np.mean(tvs)), pooled_distinct=float(np.mean(dist)))
    null_tv = np.mean([tv(np.bincount(rng.integers(0, K, 128), minlength=K), p) for _ in range(n_ctx)])
    R["1_nested_calibration"] = dict(
        expected_distinct_16=expected_distinct_uniform(16), expected_distinct_128=expected_distinct_uniform(128),
        reviewer_numbers=dict(e16=13.06, e128=35.02),
        mc=res, null_tv_128=float(null_tv),
        excess_tv_early=res["early"]["pooled_tv"] - null_tv, excess_tv_late=res["late"]["pooled_tv"] - null_tv,
        holds=bool(abs(expected_distinct_uniform(16) - 13.06) < 0.01 and abs(expected_distinct_uniform(128) - 35.02) < 0.01
                   and res["early"]["pooled_tv"] - null_tv > 0.2),
        verdict="correct: pooling 16 x 8 nested samples and scoring against 128 independent draws penalizes a calibrated "
                "model whose prefix selects the event (excess TV and coverage both look bad although the marginal is exact)")


# ---------------------------------------------------------------------------------------------- 2. entropy estimator
def mixture_mi(rho, k=K):
    a = rho + (1 - rho) / k
    b = (1 - rho) / k
    Hc = -(a * math.log(a) + (k - 1) * b * math.log(b)) if b > 0 else 0.0
    return (math.log(k) - Hc) / math.log(k)


def check2(n_ctx=256):
    shares = []
    for _ in range(n_ctx):
        cls = rng.integers(0, K, 16)
        keep = rng.random((16, 8)) < 0.75
        E = np.where(keep, cls[:, None], rng.integers(0, K, (16, 8)))
        shares.append(G0.entropy_decomposition(E, K, n_perm=100, seed=int(rng.integers(1 << 30)))["share_between"])
    R["2_entropy_estimator"] = dict(true_share=mixture_mi(0.75), estimated_mean=float(np.mean(shares)),
                                    estimated_sd_over_contexts=float(np.std(shares)), reviewer=dict(true=0.604, est=0.448),
                                    holds=bool(abs(mixture_mi(0.75) - 0.604) < 0.002 and np.mean(shares) < 0.5),
                                    verdict="correct: the permutation-corrected plug-in estimator underestimates an intermediate "
                                            "share by about 0.15 at P = 16, F = 8, 36 classes")


# ---------------------------------------------------------------------------------------------- 3. gate inputs
def check3():
    nan = float("nan")
    out = dict(recon_gate_nan=G0.recon_gate(nan)["pass"],
               latent_usage_gate_nan=G0.latent_usage_gate(0.06, nan, naive_kl=0.001)["pass"],
               readout_gate_nan=G0.readout_gate(nan, nan)["pass"],
               chance_gate_nan=G0.chance_gate([nan] * 4, [6.5] * 4)["pass"],
               recon_gate_inf=G0.recon_gate(float("inf"))["pass"],
               readout_gate_out_of_range=G0.readout_gate(1.7, 2.0)["pass"])
    try:
        out["usage_gate_empty"] = G0.usage_gate(np.array([], int))["pass"]
    except Exception as e:  # noqa: BLE001
        out["usage_gate_empty"] = f"raised {type(e).__name__}"
    try:
        out["chance_gate_mismatched"] = G0.chance_gate([1.0, 2.0, 3.0, 4.0], [6.5, 6.5])["pass"]
    except Exception as e:  # noqa: BLE001
        out["chance_gate_mismatched"] = f"raised {type(e).__name__}"
    const = np.zeros((16, 8), int)
    out["entropy_decomposition_constant"] = G0.entropy_decomposition(const, K, n_perm=20)["share_between"]
    out["variance_decomposition_constant"] = G0.variance_decomposition(np.zeros((16, 8, 3)))["share_between"]
    R["3_gate_inputs"] = dict(results={k: (v if not isinstance(v, float) or not math.isnan(v) else "nan") for k, v in out.items()},
                              holds=bool(out["recon_gate_nan"] and out["latent_usage_gate_nan"]),
                              verdict="correct: NaN comparisons are False, so NaN statistics pass; also NaN readout / chance "
                                      "inputs pass, an out-of-range accuracy passes, and mismatched lengths are silently truncated")


# ---------------------------------------------------------------------------------------------- 4. G6 overlap
def check4():
    R["4_G6_overlap"] = dict(
        gate=dict(kl=G0.LATENT_KL_MIN, share=G0.LATENT_SHARE_MIN),
        holds=True,
        verdict="correct: G6's between-S event share >= 0.2 is the quantity H3-1 / H3-3 compare (MECHANISM.md 3.4.3), so a "
                "latent baseline that coordinates weakly would be excluded as a 'technical failure' and retried until it "
                "coordinates; the retry rule also replaced the original arm. The swap-KL part is a pathway check, but it too "
                "is computed on prior samples, where weak use is a result, not a defect.")


# ---------------------------------------------------------------------------------------------- 6. factorial rank
def design():
    runs = []
    for a, b, c, d in itertools.product((-1, 1), repeat=4):
        runs.append((a, b, c, d, a * b * c * d))       # I = ABCDE
    return np.array(runs, float)


def check6():
    X5 = design()
    cols = [np.ones(16)] + [X5[:, i] for i in range(5)] + [X5[:, i] * X5[:, j] for i, j in itertools.combinations(range(5), 2)]
    X = np.stack(cols, 1)
    psnr = rng.normal(23, 0.7, 16)
    Xp = np.c_[X, psnr]
    # a PSNR that is a function of the factors (as it will be) is also inside the column space
    psnr_f = 23 + 0.5 * X5[:, 0] - 0.3 * X5[:, 1] + 0.2 * X5[:, 0] * X5[:, 1]
    R["6_factorial_rank"] = dict(n_runs=16, n_params_saturated=X.shape[1], rank_saturated=int(np.linalg.matrix_rank(X)),
                                 n_params_with_psnr=Xp.shape[1], rank_with_psnr=int(np.linalg.matrix_rank(Xp)),
                                 residual_df_saturated=16 - int(np.linalg.matrix_rank(X)),
                                 psnr_in_column_space=bool(np.linalg.matrix_rank(np.c_[X, psnr_f]) == 16),
                                 main_plus_f1_interactions_rank=int(np.linalg.matrix_rank(X[:, :10])),
                                 holds=bool(np.linalg.matrix_rank(X) == 16 and np.linalg.matrix_rank(Xp) == 16),
                                 verdict="correct: the 16-run resolution V fraction with intercept, 5 mains and 10 two-factor "
                                         "interactions is saturated (rank 16, 0 residual df); a PSNR covariate adds a 17th "
                                         "column to a rank-16 design, so the PSNR-adjusted effects are not identified")


def main():
    check1(); check2(); check3(); check4(); check6()
    R["5_ambiguities"] = dict(holds=True, verdict="see REVIEW2_RESPONSE.md: each sub-point verified against MECHANISM.md / "
                                                   "PREREG_DRAFT.md text; the readout and event law are checked by simevents tests")
    R["7_objective"] = dict(holds=True, verdict="agreed; wording added to README.md, ROADMAP.md, PREREG_DRAFT.md")
    json.dump(R, open(os.path.join(OUT, "verify.json"), "w", encoding="utf-8"), indent=1)
    for k, v in R.items():
        print(k, "HOLDS" if v.get("holds") else "DOES NOT HOLD", {kk: vv for kk, vv in v.items() if kk not in ("verdict",)})
    os.remove(OLD)


if __name__ == "__main__":
    main()

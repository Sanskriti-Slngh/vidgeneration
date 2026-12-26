"""Unit tests for study3/gates.py (CPU; no pytest on this machine, run as a script):
  CUDA_VISIBLE_DEVICES=-1 venv python rncm/study3/tests/test_gates.py
Every test prints PASS or raises. Writes results/s3/phase0/gate_tests.json (including the G1 occupancy table)."""
import json, os, sys
import numpy as np

S3 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RNCM = os.path.dirname(S3)
sys.path.insert(0, S3)
for p in (RNCM, os.path.join(RNCM, "tools"), os.path.join(RNCM, "study2")):
    sys.path.insert(0, p)
import gates as G  # noqa: E402

R = {}
rng = np.random.default_rng(0)


def test(f):
    f()
    R[f.__name__] = "PASS"
    print("PASS", f.__name__, flush=True)
    return f


@test
def expected_distinct_matches_closed_form_and_mc():
    V = 1024
    for n in (1024, 8192):
        e = G.expected_distinct(np.full(V, 1 / V), n)
        assert abs(e - V * (1 - (1 - 1 / V) ** n)) < 1e-6
    assert abs(G.expected_distinct(np.full(V, 1 / V), 1024) - 647.5) < 0.5          # Study 2 §3.5 value
    p = G.zipf(V, 1.0)
    mc = np.mean([len(np.unique(rng.choice(V, 8192, p=p))) for _ in range(200)])
    sd = np.sqrt(G.var_distinct(p, 8192))
    assert abs(mc - G.expected_distinct(p, 8192)) < 4 * sd / np.sqrt(200) + 0.5, (mc, G.expected_distinct(p, 8192), sd)


@test
def usage_gate_refuses_too_few_draws():
    r = G.usage_gate(rng.integers(0, 1024, 1024))          # Study 2's 256-video level-0 protocol
    assert not r["pass"] and "insufficient draws" in r["reason"]


@test
def usage_gate_passes_healthy_nonuniform_codebooks():
    for s in (0.0, 0.5, 1.0):
        p = G.zipf(1024, s) if s else np.full(1024, 1 / 1024)
        r = G.usage_gate(rng.choice(1024, 8192, p=p))
        assert r["pass"], (s, r)


@test
def usage_gate_fails_collapse():
    dead = rng.integers(0, 400, 8192)                       # 624 of 1,024 codes dead
    assert not G.usage_gate(dead)["pass"]
    boundary = np.r_[np.arange(512), rng.integers(0, 512, 8192 - 512)]   # exactly half alive: passes (>= V/2)
    assert G.usage_gate(boundary)["pass"]
    few = rng.choice(1024, 8192, p=G.zipf(1024, 2.5))       # extremely concentrated usage
    r = G.usage_gate(few)
    assert not r["pass"], r


@test
def study2_level0_usage_would_pass_on_2048_video_protocol():
    # Study 2's lowest level-0 usage on dev2 2,048 videos was A, 909 distinct; any perplexity >= 128 passes
    codes = np.r_[np.arange(909), rng.integers(0, 909, 8192 - 909)]
    assert G.usage_gate(codes)["pass"]


@test
def recon_gate_is_one_sided_and_checks_prefixes():
    assert G.recon_gate(23.5, psnr_parent=22.0)["pass"]                    # better than parent: never a failure
    assert not G.recon_gate(20.4, psnr_parent=22.0)["pass"]                # 1.6 dB worse
    assert not G.recon_gate(19.9)["pass"]
    assert G.recon_gate(23.0, psnr_prefix={0: 15.0, 1: 17.0}, psnr_mean_video=13.5)["pass"]
    assert not G.recon_gate(23.0, psnr_prefix={0: 14.0}, psnr_mean_video=13.5)["pass"]
    try:
        G.recon_gate(23.0, psnr_prefix={0: 15.0})
        raise AssertionError("missing mean-video PSNR must raise")
    except ValueError:
        pass


@test
def chance_gate_calibrated_on_study2():
    """real Study 2 numbers: CE per level (REPORT_S2 3.1) vs unigram entropy of saved dev2 encodings (calib_chance.py)."""
    cal = json.load(open(os.path.join(RNCM, "results", "s3", "phase0", "chance_calibration.json")))
    ce = {"A_ref240": [4.60, 4.06, 3.93, 4.25], "B_ref240": [5.53, 4.73, 4.84, 4.73], "A_ovr": [4.36, 3.38, 2.99, 3.05],
          "A_T": [4.36, 5.11, 5.25, 5.21], "A_att": [5.41, 5.48, 5.51, 5.68], "B_flat": [5.25, 4.80, 5.18, 5.90],
          "B_ctxA": [5.58, 4.94, 5.07, 4.93], "B_res": [5.51, 6.26, 6.28, 5.94]}
    flagged = {a for a, c in ce.items() if not G.chance_gate(c, cal[a]["unigram_entropy"])["pass"]}
    assert flagged == {"B_res"}, flagged
    codes = rng.integers(0, 1024, 100_000)
    assert abs(G.unigram_entropy(codes) - np.log(1024)) < 0.02


@test
def mask_exposure_gate_matches_phase0():
    import torch
    import models as Mo
    gid = Mo.GROUP_OF
    masked_g3 = ((gid <= 1) | (gid == 3)).numpy()          # H/H/v/H: D1 masked pass 2
    normal_g3 = (gid == 3).numpy()                         # v/v/v/H
    all_hidden = np.ones(340, bool)
    assert not G.mask_exposure_gate(masked_g3)["pass"]
    assert G.mask_exposure_gate(normal_g3)["pass"]
    assert G.mask_exposure_gate(all_hidden)["pass"]
    assert G.mask_exposure_gate(masked_g3, trained=[masked_g3])["pass"]


@test
def latent_usage_gate():
    assert G.latent_usage_gate(0.3, 0.5, naive_kl=0.001)["pass"]
    assert not G.latent_usage_gate(0.01, 0.5)["pass"]                     # ignored latent
    assert not G.latent_usage_gate(0.3, 0.5, naive_kl=0.05)["pass"]       # estimator fails its negative control


@test
def readout_gate():
    assert G.readout_gate(0.93, 0.97)["pass"] and not G.readout_gate(0.85, 0.99)["pass"]


@test
def variance_decomposition_recovers_known_components():
    P, F, d = 64, 32, 3
    sb, sw = 4.0, 1.0
    shares = []
    for _ in range(50):
        mu = rng.normal(0, np.sqrt(sb), (P, 1, d))
        Y = mu + rng.normal(0, np.sqrt(sw), (P, F, d))
        shares.append(G.variance_decomposition(Y)["share_between"])
    assert abs(np.mean(shares) - sb / (sb + sw)) < 0.02, np.mean(shares)
    Y = rng.normal(0, 1, (P, F, d))                                       # no between-prefix effect
    assert G.variance_decomposition(Y)["share_between"] < 0.05


@test
def entropy_decomposition_extremes():
    P, F, K = 16, 8, 36
    E = np.repeat(rng.integers(0, K, (P, 1)), F, 1)                       # prefix decides the event
    r = G.entropy_decomposition(E, K)
    assert r["share_between"] > 0.6 and r["p_perm"] < 0.01, r
    sh = [G.entropy_decomposition(rng.integers(0, K, (P, F)), K, n_perm=100, seed=i)["share_between"] for i in range(30)]
    assert np.mean(sh) < 0.05, np.mean(sh)                                # prefix irrelevant: corrected share ~ 0
    raw = G.entropy_decomposition(rng.integers(0, K, (P, F)), K)
    assert raw["I_obs"] / raw["H"] > 0.25                                 # the uncorrected plug-in bias the null removes
    half = np.stack([np.where(rng.random(F) < 0.5, rng.integers(0, 6), rng.integers(0, K, F)) for _ in range(P)])
    r = G.entropy_decomposition(half, K)                                  # partly decided
    assert 0.05 < r["share_between"] < 0.8, r


def main():
    occ = G.occupancy_table()
    out = dict(tests=R, all_passed=all(v == "PASS" for v in R.values()), occupancy_table=occ)
    d = os.path.join(RNCM, "results", "s3", "phase0")
    os.makedirs(d, exist_ok=True)
    json.dump(out, open(os.path.join(d, "gate_tests.json"), "w", encoding="utf-8"), indent=1)
    for r in occ:
        print(f"  {r['law']:36s} n={r['n']:6d} E[distinct]={r['E_distinct']:7.1f} sd={r['sd']:5.1f} ppl={r['perplexity']:7.1f}")
    print("ALL PASS" if out["all_passed"] else "FAILURES")


if __name__ == "__main__":
    main()

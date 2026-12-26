"""CPU tests of s3_analyze.py's decision logic on synthetic arms with known truth (review 2: decisions only from
calibrated, validated statistics). The loaders are replaced by synthetic arrays; every rule is then applied unchanged.
  1. change rates: hand-built coupled outcomes
  2. H3-1: a coarse-decided generator (S fixes the event) is supported; a realization-decided one (R fixes it) and a
     mostly-invalid one are not; a constant-event generator is undefined, not supported
  3. H3-2 / H3-3: a better precision is "G-HIER better", identical arms are "equivalent", the min-over-seeds rule holds
  4. H3-0: replicated / not replicated / seed-luck readings
  5. invalid outcomes never count as coverage or as agreement
Writes results/s3/review2/analyze_tests.json.  usage: CUDA_VISIBLE_DEVICES=-1 venv python rncm/study3/tests/test_analyze.py"""
import json, os, sys, time
import numpy as np

S3 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RNCM = os.path.dirname(S3)
sys.path.insert(0, S3)
import s3_analyze as A  # noqa: E402

A.NB = 2000
OUT = os.path.join(RNCM, "results", "s3", "review2")
R = {}
N, K = 128, 36


class Pool:
    ev = [dict(law=np.full(K, 1 / K)) for _ in range(N)]


def test(f):
    t = time.time()
    f()
    R[f.__name__] = "PASS"
    print(f"PASS {f.__name__} ({time.time() - t:.1f}s)", flush=True)
    json.dump(R, open(os.path.join(OUT, "analyze_tests.json"), "w", encoding="utf-8"), indent=1)
    return f


def nested(kind, rng, invalid=0.0):
    """(N, 16, 8) outcomes. coarse: the event is a function of the prefix; fine: of the completion; mix: coarse w.p. 0.5."""
    E = np.zeros((N, 16, 8), int)
    for i in range(N):
        pre = rng.integers(0, K, 16)
        for p in range(16):
            for f in range(8):
                c = {"coarse": pre[p], "fine": rng.integers(0, K), "const": 3}.get(kind)
                if kind == "mix":
                    c = pre[p] if rng.random() < 0.5 else rng.integers(0, K)
                E[i, p, f] = c
    E[rng.random(E.shape) < invalid] = -1
    return E


def coupled(kind, rng, invalid=0.0):
    """(N, 16, 4): rows (sa, ra), (sa, rb), (sb, ra), (sb, rb)."""
    Ec = np.zeros((N, 16, 4), int)
    for i in range(N):
        for q in range(16):
            sa, sb, ra, rb = rng.integers(0, K, 4)
            if kind == "coarse":
                Ec[i, q] = [sa, sa, sb, sb]
            elif kind == "fine":
                Ec[i, q] = [ra, rb, ra, rb]
            elif kind == "const":
                Ec[i, q] = 3
            else:
                Ec[i, q] = [sa, sa, sb, sb] if rng.random() < 0.5 else [ra, rb, ra, rb]
    Ec[rng.random(Ec.shape) < invalid] = -1
    return Ec


def p3(kind, seed, invalid=0.0):
    rng = np.random.default_rng(seed)
    E = nested(kind, rng, invalid)
    return dict(E=E, reason=np.where(E >= 0, 0, 2), Ec=coupled(kind, rng, invalid), n_ctx=N, traj=None, app=None,
                sharp=np.ones((N, 16, 8)), pathway=None)


def std(ill, seed, cov=0.6):
    rng = np.random.default_rng(seed)
    return dict(ill=np.clip(ill + 0.1 * rng.standard_normal(2048), 0, 1), idn=np.zeros(2048), det=np.ones(2048),
                cov=np.clip(cov + 0.05 * rng.standard_normal(256), 0, 1), ceil=np.full(256, 0.8),
                precision=None, level_ce=None, tokgates=None, pathway=None)


def install(P3d, STDd):
    for v in STDd.values():
        v["precision"] = 1 - v["ill"]
    A.p3_arrays = lambda name, rh: P3d.get(name)
    A.std_arrays = lambda name: STDd.get(name)
    A.RHO = 0.0


@test
def change_rates_hand_built():
    Ec = np.array([[[1, 1, 2, 2], [5, 6, 5, 6]]])                     # pair 0: S decides; pair 1: R decides
    cr = A.change_rates(Ec)
    assert np.isclose(cr["r_only"][0], 0.5) and np.isclose(cr["s_only"][0], 0.5), cr
    Ec = np.array([[[1, -1, 2, 2]]])                                   # invalid pairs excluded from the rate
    cr = A.change_rates(Ec)
    assert np.isclose(cr["r_only"][0], 0.0) and np.isclose(cr["s_only"][0], 1.0) and np.isclose(cr["r_pair_valid"][0], 0.5), cr


@test
def h3_1_rules():
    pool = Pool()
    cases = dict(coarse=("coarse", 0.0, True), fine=("fine", 0.0, False), mix=("mix", 0.0, False),
                 invalid=("coarse", 0.6, False), const=("const", 0.0, False))
    res = {}
    for tag, (kind, inv, expect) in cases.items():
        P3d = {f"GHIER_s{s}": p3(kind, s, inv) for s in (40, 41)}
        install(P3d, {})
        S3 = {n: A.p3_summary(n, pool)[1] for n in P3d}
        h = A.h3_1(S3)
        res[tag] = dict(verdict=h["verdict"], kappa=h["GHIER_s40"]["kappa"], valid=h["GHIER_s40"]["valid_rate"],
                        criteria=h["GHIER_s40"]["criteria"])
        assert (h["verdict"] == "supported (both seeds)") == expect, (tag, res[tag])
    assert res["const"]["kappa"] != res["const"]["kappa"], res["const"]          # nan: undefined, not perfect
    assert abs(res["mix"]["kappa"] - 0.25) < 0.08, res["mix"]                     # kappa = rho^2 for the mixture
    R["h3_1_cases"] = res


@test
def confirmatory_directions():
    pool = Pool()
    P3d = {f"{a}_s{s}": p3("coarse", 10 * s + j) for s in (40, 41) for j, a in enumerate(("GHIER", "GNOISE", "GLAT"))}
    STDd = {f"GHIER_s{s}": std(0.20, s) for s in (40, 41)}
    STDd.update({f"GNOISE_s{s}": std(0.40, 100 + s) for s in (40, 41)})     # G-NOISE: 0.2 more illegal
    STDd.update({f"GLAT_s{s}": std(0.20, 200 + s) for s in (40, 41)})        # G-LAT: same distribution as G-HIER
    install(P3d, STDd)
    S3, P3 = {}, {}
    for n in P3d:
        P3[n], S3[n] = A.p3_summary(n, pool)
    c = A.confirmatory(S3, P3)
    v = c["verdicts"]
    R["confirmatory_verdicts"] = v
    assert v["H3-2 (G-HIER vs G-NOISE, equal steps)"].startswith("G-HIER better on precision"), v
    assert v["H3-3 (G-HIER vs G-LAT)"] == "equivalent on every primary metric", (v, c["classes_min_over_seeds"])
    # seeds disagree -> inconclusive (min-over-seeds)
    STDd["GNOISE_s41"] = std(0.20, 141)
    install(P3d, STDd)
    c2 = A.confirmatory(S3, P3)
    assert c2["classes_min_over_seeds"]["H3-2:precision"] == "inconclusive", c2["classes_min_over_seeds"]


@test
def h3_0_readings():
    base = {"GHIER_s40": std(0.44, 1), "Aref_s40": std(0.87, 2), "GHIER_s41": std(0.45, 3), "Aref_s41": std(0.86, 4)}
    for tag, (x, y, expect) in dict(replicated=(0.44, 0.86, "replicated"), luck=(0.80, 0.82, "not replicated, with evidence"),
                                    weak=(0.60, 0.86, "not replicated (failure")).items():
        d = dict(base)
        d["A_ovr_s1"] = std(x, 5, cov=0.76 if tag == "replicated" else 0.40)
        d["A_s1"] = std(y, 6, cov=0.39 if tag == "replicated" else 0.40)
        install({}, d)
        h = A.h3_0()
        R[f"h3_0_{tag}"] = h["verdict"]
        assert h["verdict"].startswith(expect), (tag, h["verdict"], h["tok1_gen41"]["tests"])


@test
def invalid_outcomes_never_count():
    pool = Pool()
    P3d = {"X": p3("fine", 1, 0.0), "Y": p3("fine", 1, 0.5)}
    install(P3d, {})
    sx, sy = A.p3_summary("X", pool)[1], A.p3_summary("Y", pool)[1]
    assert sy["columns"]["coverage"]["est"] < sx["columns"]["coverage"]["est"] - 0.2, (sx["columns"]["coverage"], sy["columns"]["coverage"])
    assert abs(sy["valid_rate"] - 0.5) < 0.02
    assert abs(sy["columns"]["cond_cov"]["est"] - sx["columns"]["cond_cov"]["est"]) < 0.1    # coverage given validity unchanged
    R["invalid"] = dict(cov_x=sx["columns"]["coverage"]["est"], cov_y=sy["columns"]["coverage"]["est"])


if __name__ == "__main__":
    print("all analysis tests passed")

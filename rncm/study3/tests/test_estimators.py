"""Calibration and unit tests for study3/estimators.py (review 2, criticisms 1 and 2). CPU, run as a script:
  CUDA_VISIBLE_DEVICES=-1 venv python rncm/study3/tests/test_estimators.py
Writes results/s3/review2/estimator_calibration.json.

Design (fixed before any generator exists): one context = P = 16 prefixes x F = 8 completions; one study = 256 contexts
(the Phase 3 design). Families with closed-form truth:
  mixture(rho)    prefix selects a uniform class c of K = 36; a completion is c w.p. rho, else uniform over K
                  kappa = rho^2, I/H = 1 - H(rho + (1-rho)/K, (1-rho)/K, ...)/log K
  subset(m)       prefix selects a uniform random m-subset; completions uniform on it
  dirichlet(a)    q(. | S) ~ Dir(a p) around base p (uniform 36, or a non-uniform 24-class law like the merged bounce law)
                  A_w = (a sum p^2 + 1) / (a + 1), A_b = sum p^2, E[H(q)] = psi(a + 1) - sum p_i psi(a p_i + 1)
  + invalid       each sample independently invalid w.p. 0.3 (independent of S): estimands on valid outcomes unchanged
Adequacy criterion (prospective): an estimator may be used for a confirmatory threshold decision only if
  |bias| <= 0.02 for every setting whose true value lies in [0.3, 0.7], and |bias| <= 0.05 for every setting,
and, for kappa with the H3-1 rule (95% context-bootstrap lower bound >= 0.5): P(supported) <= 0.05 at true kappa <= 0.45
and >= 0.80 at true kappa >= 0.60.
"""
import json, math, os, sys, time
import numpy as np

S3 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RNCM = os.path.dirname(S3)
sys.path.insert(0, S3)
import estimators as Es  # noqa: E402
from estimators import digamma  # noqa: E402

OUT = os.path.join(RNCM, "results", "s3", "review2")
os.makedirs(OUT, exist_ok=True)
P, F, N_CTX = 16, 8, 256
K = 36
rng = np.random.default_rng(12_26_2026)
R = dict(design=dict(P=P, F=F, n_ctx=N_CTX, K=K), tests={}, calibration=[])


def test(f):
    t = time.time()
    f()
    R["tests"][f.__name__] = "PASS"
    print(f"PASS {f.__name__} ({time.time() - t:.1f}s)", flush=True)
    return f


# ------------------------------------------------------------------------------------------- generators of truth
BASE_NU = rng.dirichlet(np.full(24, 3.0))          # a non-uniform 24-class law (bounce outcomes after merging)


def H_of(p):
    p = np.asarray(p, float)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def setting(kind, par, base="u36", invalid=0.0):
    p = np.full(K, 1 / K) if base == "u36" else np.r_[BASE_NU, np.zeros(K - 24)]
    Hm = H_of(p)
    sp2 = float((p ** 2).sum())
    if kind == "mixture":
        rho = par
        # E_S[H(q_S)] and E_S[sum q_S^2] averaged over the class c ~ p
        Hc = np.mean([H_of(rho * np.eye(K)[c] + (1 - rho) * p) for c in range(K) if p[c] > 0]) if base != "u36" else \
            H_of(rho * np.eye(K)[0] + (1 - rho) * p)
        if base == "u36":
            aw = float(((rho * np.eye(K)[0] + (1 - rho) * p) ** 2).sum())
        else:
            aw = float(sum(p[c] * ((rho * np.eye(K)[c] + (1 - rho) * p) ** 2).sum() for c in range(K)))
            Hc = float(sum(p[c] * H_of(rho * np.eye(K)[c] + (1 - rho) * p) for c in range(K) if p[c] > 0))
        # marginal: rho p + (1 - rho) p = p
        true = dict(kappa=(aw - sp2) / (1 - sp2), mi=(Hm - Hc) / Hm)
    elif kind == "subset":
        m = par
        true = dict(kappa=(1 / m - 1 / K) / (1 - 1 / K), mi=(math.log(K) - math.log(m)) / math.log(K))
    elif kind == "dirichlet":
        a = par
        aw = (a * sp2 + 1) / (a + 1)
        EH = float(digamma(a + 1) - sum(pi * digamma(a * pi + 1) for pi in p if pi > 0))
        true = dict(kappa=(aw - sp2) / (1 - sp2), mi=(Hm - EH) / Hm)
    else:
        raise ValueError(kind)

    def draw(n_ctx):
        out = np.empty((n_ctx, P, F), int)
        for i in range(n_ctx):
            if kind == "mixture":
                cls = rng.choice(K, P, p=p)
                keep = rng.random((P, F)) < par
                E = np.where(keep, cls[:, None], rng.choice(K, (P, F), p=p))
            elif kind == "subset":
                E = np.stack([rng.choice(rng.permutation(K)[:par], F) for _ in range(P)])
            else:
                E = np.stack([rng.choice(K, F, p=rng.dirichlet(par * p + 1e-12)) for _ in range(P)])
            if invalid:
                E = np.where(rng.random((P, F)) < invalid, -1, E)
            out[i] = E
        return out
    return dict(kind=kind, par=par, base=base, invalid=invalid, true=true, draw=draw, law=p)


SETTINGS = ([setting("mixture", r) for r in (0.0, 0.2, 0.4, 0.55, 0.65, 0.707, 0.75, 0.8, 0.9, 1.0)]
            + [setting("subset", m) for m in (1, 2, 3, 6, 12, 36)]
            + [setting("dirichlet", a) for a in (0.1, 0.5, 1.0, 2.0, 5.0, 20.0)]
            + [setting("dirichlet", a, base="nu24") for a in (0.5, 1.0, 3.0)]
            + [setting("mixture", r, base="nu24") for r in (0.5, 0.75)]
            + [setting("mixture", r, invalid=0.3) for r in (0.5, 0.75)])


def kappa_boot(comps, n_boot=1000, seed=0):
    aw = np.array([c["aw_num"] / c["aw_den"] for c in comps if c["aw_den"] > 0 and c["ab_den"] > 0])
    ab = np.array([c["ab_num"] / c["ab_den"] for c in comps if c["aw_den"] > 0 and c["ab_den"] > 0])
    r = np.random.default_rng(seed)
    idx = r.integers(0, len(aw), (n_boot, len(aw)))
    Aw, Ab = aw[idx].mean(1), ab[idx].mean(1)
    k = (Aw - Ab) / (1 - Ab)
    return float(np.quantile(k, 0.025)), float(np.quantile(k, 0.975))


@test
def special_functions_exact():
    xs = np.array([1e-3, 0.1, 0.5, 1.0, 2.5, 7.9, 8.0, 30.0, 1e4])
    lg = np.array([math.lgamma(v) for v in xs])
    assert np.max(np.abs(Es.gammaln(xs) - lg)) < 1e-10
    g = 0.5772156649015329
    assert abs(Es.digamma(np.array([1.0]))[0] + g) < 1e-12
    assert abs(Es.digamma(np.array([0.5]))[0] + g + 2 * math.log(2)) < 1e-12
    assert np.max(np.abs(Es.digamma(xs + 1) - Es.digamma(xs) - 1 / xs)) < 1e-9 * np.max(1 / xs)     # recurrence
    assert abs(Es.digamma(np.array([1e4]))[0] - (math.log(1e4) - 0.5e-4 - 1 / (12e8))) < 1e-12


# ------------------------------------------------------------------------------------------- calibration study
@test
def calibration_grid():
    REPS_K, REPS_MI, N_PERM_CTX = 40, 4, 256
    for s in SETTINGS:
        allE = s["draw"](N_CTX * REPS_K)
        ks, sup = [], []
        for r in range(REPS_K):
            comps = [Es.agreement_components(E, K) for E in allE[r * N_CTX:(r + 1) * N_CTX]]
            kp = Es.kappa_pooled(comps)
            ks.append(kp["kappa"])
            if r < 20:
                lo, _ = kappa_boot(comps, 1000, seed=r)
                sup.append(lo >= 0.5)
        row = dict(kind=s["kind"], par=s["par"], base=s["base"], invalid=s["invalid"], true_kappa=s["true"]["kappa"],
                   true_mi=s["true"]["mi"], kappa_mean=float(np.nanmean(ks)), kappa_sd=float(np.nanstd(ks)),
                   kappa_bias=float(np.nanmean(ks) - s["true"]["kappa"]) if not np.isnan(np.nanmean(ks)) else float("nan"),
                   p_supported_h31=float(np.mean(sup)))
        sub = allE[:N_CTX * REPS_MI]
        for m in ("plugin_mm", "chaoshen", "shrink", "eb"):
            v = np.array([Es.mi_share(E, K, m) for E in sub])
            row[f"mi_{m}_mean"] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
            row[f"mi_{m}_bias"] = row[f"mi_{m}_mean"] - s["true"]["mi"]
        v = np.array([Es.mi_share_perm(E, K, n_perm=30, seed=i) for i, E in enumerate(allE[:N_PERM_CTX])])
        row["mi_perm_mean"] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
        row["mi_perm_bias"] = row["mi_perm_mean"] - s["true"]["mi"]
        R["calibration"].append(row)
        print(f"  {s['kind']:9s} {s['par']!s:6s} {s['base']} inv={s['invalid']}: kappa true {row['true_kappa']:.3f} est "
              f"{row['kappa_mean']:.3f} (sd {row['kappa_sd']:.3f}) P(sup) {row['p_supported_h31']:.2f} | MI true {row['true_mi']:.3f} "
              + " ".join(f"{m} {row[f'mi_{m}_mean']:.3f}" for m in ("perm", "plugin_mm", "chaoshen", "shrink", "eb")), flush=True)


def adequacy(prefix):
    rows = R["calibration"]
    tv = "true_kappa" if prefix == "kappa" else "true_mi"
    bk = "kappa_bias" if prefix == "kappa" else f"mi_{prefix}_bias"
    mid = [abs(r[bk]) for r in rows if 0.3 <= r[tv] <= 0.7 and np.isfinite(r[bk])]
    allb = [abs(r[bk]) for r in rows if np.isfinite(r[bk])]
    return dict(max_abs_bias_mid=max(mid), max_abs_bias_all=max(allb), adequate=bool(max(mid) <= 0.02 and max(allb) <= 0.05))


@test
def adequacy_decisions():
    R["adequacy"] = {m: adequacy(m) for m in ("kappa", "perm", "plugin_mm", "chaoshen", "shrink", "eb")}
    for m, a in R["adequacy"].items():
        print(f"  {m:10s} max|bias| mid {a['max_abs_bias_mid']:.3f} all {a['max_abs_bias_all']:.3f} adequate={a['adequate']}")
    assert R["adequacy"]["kappa"]["adequate"], R["adequacy"]["kappa"]
    assert not R["adequacy"]["perm"]["adequate"], "the 10b1c0a estimator was expected to fail (reviewer's example)"
    rows = R["calibration"]
    lo = [r["p_supported_h31"] for r in rows if r["true_kappa"] <= 0.45]
    hi = [r["p_supported_h31"] for r in rows if r["true_kappa"] >= 0.60]
    R["h31_rule"] = dict(max_p_supported_at_or_below_0_45=max(lo), min_p_supported_at_or_above_0_60=min(hi))
    assert max(lo) <= 0.05 and min(hi) >= 0.80, R["h31_rule"]


@test
def reviewer_example_reproduced():
    r = [x for x in R["calibration"] if x["kind"] == "mixture" and x["par"] == 0.75 and x["base"] == "u36" and not x["invalid"]][0]
    assert abs(r["true_mi"] - 0.604) < 0.001 and abs(r["true_kappa"] - 0.5625) < 1e-9
    assert abs(r["mi_perm_mean"] - 0.448) < 0.02, r["mi_perm_mean"]      # the reviewer's 0.448
    assert abs(r["kappa_bias"]) < 0.01


# ------------------------------------------------------------------------------------------- marginal scores
def nested_model(mode, n_ctx, q, rho_late=0.0, invalid=0.0):
    """mode early: the prefix draws the event from q and every completion follows it; late: every completion draws from q
    independently. Both have marginal q."""
    out = np.empty((n_ctx, P, F), int)
    for i in range(n_ctx):
        if mode == "early":
            E = np.repeat(rng.choice(K, (P, 1), p=q), F, 1)
        else:
            E = rng.choice(K, (P, F), p=q)
        if invalid:
            E = np.where(rng.random((P, F)) < invalid, -1, E)
        out[i] = E
    return out


def pooled_old(E, law):
    """the 10b1c0a calibration: all P x F samples pooled vs the 128-draw null."""
    v = E[E >= 0]
    q = np.bincount(v, minlength=K) / len(v)
    nul = Es.null_column_stats(law, len(v), 2000)
    return 0.5 * np.abs(q - law).sum() - nul["tv"], (np.unique(v).size) / nul["distinct"]


@test
def early_vs_late_equal_marginal_scores():
    law = np.full(K, 1 / K)
    skew = np.r_[np.full(18, 1.6 / K), np.full(18, 0.4 / K)]           # miscalibrated marginal
    res = {}
    for name, q in (("calibrated", law), ("miscalibrated", skew)):
        for inv in (0.0, 0.3):
            sc = {}
            for mode in ("early", "late"):
                Es_ = nested_model(mode, 512, q, invalid=inv)
                nc = Es.NullCache(2000)
                cs = [Es.column_scores(E, law, nc, key="u36") for E in Es_]
                sc[mode] = {k: (float(np.mean([c[k] for c in cs])), float(np.std([c[k] for c in cs]) / np.sqrt(len(cs)))) for k in cs[0]}
                sc[mode]["l2"] = (float(np.mean([Es.l2_calibration(E, law) for E in Es_])),
                                  float(np.std([Es.l2_calibration(E, law) for E in Es_]) / np.sqrt(len(Es_))))
                po = np.array([pooled_old(E, law) for E in Es_[:128]])
                sc[mode]["old_pooled_excess_tv"] = (float(po[:, 0].mean()), float(po[:, 0].std() / np.sqrt(128)))
                sc[mode]["old_pooled_coverage"] = (float(po[:, 1].mean()), float(po[:, 1].std() / np.sqrt(128)))
            res[f"{name}_invalid{inv}"] = sc
            for k in ("excess_tv", "coverage", "cond_cov", "excess_ent", "valid", "l2"):
                d = sc["early"][k][0] - sc["late"][k][0]
                se = math.hypot(sc["early"][k][1], sc["late"][k][1])
                assert abs(d) <= 4 * se + 1e-3, (name, inv, k, sc["early"][k], sc["late"][k])
            # the old pooled score separates them (it penalizes early selection)
            assert sc["early"]["old_pooled_excess_tv"][0] - sc["late"]["old_pooled_excess_tv"][0] > 0.2
            if name == "calibrated":
                for mode in ("early", "late"):
                    assert abs(sc[mode]["excess_tv"][0]) <= 4 * sc[mode]["excess_tv"][1] + 2e-3, (mode, sc[mode]["excess_tv"])
                    assert abs(sc[mode]["l2"][0]) <= 4 * sc[mode]["l2"][1] + 1e-4, (mode, sc[mode]["l2"])
            else:
                for mode in ("early", "late"):
                    assert sc[mode]["excess_tv"][0] > 4 * sc[mode]["excess_tv"][1], (mode, sc[mode]["excess_tv"])
                    true_l2 = float(((skew - law) ** 2).sum())
                    assert abs(sc[mode]["l2"][0] - true_l2) <= 4 * sc[mode]["l2"][1] + 1e-4
    R["early_vs_late"] = res


# ------------------------------------------------------------------------------------------- edge cases
@test
def edge_cases_rejected_or_undefined():
    const = np.zeros((P, F), int)
    kp = Es.kappa_pooled([Es.agreement_components(const, K)])
    assert math.isnan(kp["kappa"]) and "undefined" in kp["reason"]
    allinv = np.full((P, F), -1)
    kp = Es.kappa_pooled([Es.agreement_components(allinv, K)])
    assert math.isnan(kp["kappa"]) and kp["valid_rate"] == 0
    for bad in (np.zeros((1, 8), int), np.zeros((16,), int), np.zeros((16, 1), int), np.full((16, 8), -2), np.zeros((16, 8)) + 0.5):
        try:
            Es.agreement_components(bad, K)
        except ValueError:
            continue
        raise AssertionError(f"accepted invalid input {bad.shape} {bad.dtype}")
    try:
        Es.agreement_components(np.full((16, 8), K), K)
        raise AssertionError("accepted class index >= K")
    except ValueError:
        pass
    for law in (np.full(K, 1 / 30), np.r_[np.full(K - 1, 1 / (K - 1)), np.nan], np.r_[-0.1, np.full(K - 1, 1.1 / (K - 1))]):
        try:
            Es.null_column_stats(law, 16)
            raise AssertionError("accepted invalid law")
        except ValueError:
            pass
    # an all-invalid column contributes coverage 0 and no calibration value
    E = rng.integers(0, K, (P, F)); E[:, 0] = -1
    cs = Es.column_scores(E, np.full(K, 1 / K))
    assert np.isfinite(cs["excess_tv"]) and cs["valid"] == 7 / 8


def main():
    json.dump(R, open(os.path.join(OUT, "estimator_calibration.json"), "w", encoding="utf-8"), indent=1, default=float)
    print("all estimator tests passed;", os.path.join(OUT, "estimator_calibration.json"))


if __name__ == "__main__":
    main()

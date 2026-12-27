"""Full-path CPU test of s3a_analyze.py (review finding 1): synthetic arms with KNOWN coordination are passed through
arm_summary -> H3-T1 / H3-T3 / comparison table -> clean -> json (allow_nan=False). No evaluation output is read.
  1. H3-T1: coordinated G-HIER at both seeds -> supported (both seeds and seed 41); collapsed (no diversity) -> not
     supported; an R-keyed (uncoordinated) G-HIER -> not supported; a missing seed -> incomplete; a failed shared-S
     check -> invalid
  2. H3-T3: G-HIER coordinated vs G-LAT uncoordinated -> supported; vs an identically coordinated G-NOISE -> equivalent;
     Holm-adjusted p >= raw p; a missing comparator at one seed -> that seed incomplete and no verdict
  3. measured-only coordination with 20 % unmeasured samples is defined and close to the all-sample value for a
     coordinated arm; missingness rates are reported
  4. empty and one-context subsets give null with a reason; NaN input never reaches the output (clean raises)
  5. the whole output serializes with allow_nan=False
Writes results/s3/amend/tests_s3a_analyze.json.  usage: venv python rncm/study3/tests/test_s3a_analyze.py"""
import json, os, sys, time
import numpy as np

S3 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RNCM = os.path.dirname(S3)
sys.path.insert(0, S3)
import s3a_analyze as SA  # noqa: E402
import s3_analyze as A3  # noqa: E402
import traj3 as T  # noqa: E402

SA.NB = 2000
OUT = os.path.join(RNCM, "results", "s3", "amend", "tests_s3a_analyze.json")
N = 96
R = {}
rng0 = np.random.default_rng(0)
LAW = np.stack([np.stack([rng0.integers(-4, 5, 36), rng0.integers(1, 5, 36)], 1).astype(float) for _ in range(N)])  # N, 36, 2
LAWV = LAW.var(1).sum(-1)


def test(f):
    t = time.time()
    R[f.__name__] = f() or "PASS"
    print(f"PASS {f.__name__} ({time.time() - t:.1f}s)", flush=True)
    json.dump(SA.clean(R), open(OUT, "w", encoding="utf-8"), indent=1, allow_nan=False)
    return f


def make_F(kind, seed, unmeasured=0.0, s_ok=True, noise=0.3):
    rng = np.random.default_rng(seed)
    n_s, n_r = 16, 8
    # nested rows (s major): coordinated -> outcome keyed by S; uncoordinated -> by row; collapsed -> one outcome
    cell_S = rng.integers(0, 36, (N, n_s)); cell_R = rng.integers(0, 36, (N, n_s * n_r))
    if kind == "coord":
        cn = np.repeat(cell_S, n_r, 1)
    elif kind == "uncoord":
        cn = cell_R
    elif kind == "collapsed":
        cn = np.zeros((N, n_s * n_r), int)
    else:
        raise ValueError(kind)
    vn = LAW[np.arange(N)[:, None], cn] + rng.normal(0, noise, (N, n_s * n_r, 2))
    # coupled quadruples (sa, ra), (sa, rb), (sb, ra), (sb, rb)
    Q = 16
    sa, sb = rng.integers(0, 36, (N, Q)), rng.integers(0, 36, (N, Q)); ra, rb = rng.integers(0, 36, (N, Q)), rng.integers(0, 36, (N, Q))
    if kind == "coord":
        cc = np.stack([sa, sa, sb, sb], 2)
    elif kind == "uncoord":
        cc = np.stack([ra, rb, ra, rb], 2)
    else:
        cc = np.zeros((N, Q, 4), int)
    vc = LAW[np.arange(N)[:, None, None], cc].reshape(N, 4 * Q, 2) + rng.normal(0, noise, (N, 4 * Q, 2))

    def feats(v):
        pre = np.abs(rng.normal(2.0, 0.8, v.shape[:2]))
        pre[rng.random(v.shape[:2]) < unmeasured] = 10.0
        return dict(v=v, broad=T.broad_class(v), pre_dev=pre, pre_dev_mean=0.7 * pre, tau_err=np.zeros(v.shape[:2], int))
    F = {}
    for tr in ("cv", "legal"):
        F[("nested", tr)] = feats(vn); F[("coupled", tr)] = feats(vc)
    for item, k in (("nested", 128), ("coupled", 64)):
        F[(item, "app_target")] = rng.normal(size=(N, k, 8)); F[(item, "app_other")] = rng.normal(size=(N, k, 8))
        F[(item, "s_check")] = dict(status="checked", pass_=s_ok)
    F["strict_valid"] = rng.random((N, 128)) < 0.02
    return F


def sets(sep=None):
    m = np.ones(N, bool) if sep is None else sep
    return dict(all=(np.ones(N, bool), SA.boot_I(N, 12345)), separated=(m, SA.boot_I(int(m.sum()), 23456)))


def summ(kind, seed, **kw):
    return SA.arm_summary(make_F(kind, seed, **kw), LAWV, sets())


def full(S):
    out = SA.analyse(S, {n: None for n in S}, dict(separated_contexts=N))
    out["summary"] = SA.strip({k: v for k, v in S.items()})
    return SA.clean(out)


@test
def h3_t1_rules():
    co = summ("coord", 1)
    a = co["cv"]["all"]["coordination_all_samples"]
    assert a["kappa_T"]["est"] > 0.9 and a["D_T"]["est"] > 0.9, a["kappa_T"]
    S = dict(GHIER_s40=co, GHIER_s41=summ("coord", 2))
    r = SA.h3_t1(S)
    assert r["verdict_both_seeds"] == "supported" and r["verdict_seed41_prospective"] == "supported"
    S2 = dict(GHIER_s40=co, GHIER_s41=summ("collapsed", 3))
    r2 = SA.h3_t1(S2)
    assert r2["verdict_both_seeds"] == "not supported" and r2["per_seed"]["GHIER_s41"]["diversity"] is False
    r3 = SA.h3_t1(dict(GHIER_s40=co, GHIER_s41=summ("uncoord", 4)))
    assert r3["verdict_seed41_prospective"] == "not supported" and r3["per_seed"]["GHIER_s41"]["kappa"] is False
    r4 = SA.h3_t1(dict(GHIER_s40=co, GHIER_s41=None))
    assert r4["verdict_both_seeds"] == "incomplete" and r4["verdict_seed41_prospective"] == "incomplete"
    assert r4["verdict_seed40_dev3t"] == "supported"
    r5 = SA.h3_t1(dict(GHIER_s40=co, GHIER_s41=summ("coord", 5, s_ok=False)))
    assert r5["verdict_both_seeds"].startswith("invalid")
    return dict(coord_kappa=a["kappa_T"], collapsed_D=r2["per_seed"]["GHIER_s41"])


@test
def h3_t3_rules():
    S = dict(GHIER_s40=summ("coord", 1), GHIER_s41=summ("coord", 2), GLAT_s40=summ("uncoord", 6), GLAT_s41=summ("uncoord", 7),
             GNOISE_s40=summ("coord", 1), GNOISE_s41=summ("coord", 2))         # identical coordination -> equivalent
    r = SA.h3_t3(S, A3.classify, A3.min_over_seeds)
    assert r["min_over_seeds"]["GHIER-GLAT"] == "supported", r
    assert r["min_over_seeds"]["GHIER-GNOISE"] == "equivalent", r
    for sd in SA.SEEDS:
        for t in r["per_seed"][sd]["tests"]:
            assert t["p_holm"] >= t["p"] and "s" not in t
    S["GLAT_s41"] = None
    r2 = SA.h3_t3(S, A3.classify, A3.min_over_seeds)
    assert r2["per_seed"][41]["status"] == "incomplete" and r2["verdicts"] == "incomplete" and r2["per_seed"][40]["status"] == "done"
    out = full(S)                                                   # serialization of the whole path with a missing arm
    json.dumps(out, allow_nan=False)
    return dict(classes=r["min_over_seeds"], verdicts=r["verdicts"])


@test
def measured_only_and_missingness():
    x = summ("coord", 8, unmeasured=0.2)
    a = x["cv"]["all"]
    k_all, k_m = a["coordination_all_samples"]["kappa_T"]["est"], a["coordination_measured_only"]["kappa_T"]["est"]
    assert abs(k_all - k_m) < 0.05 and a["coordination_measured_only"]["contexts_defined_nested"] == N
    assert abs(a["missingness"]["unmeasured_rate_nested"] - 0.2) < 0.02
    return dict(kappa_all=k_all, kappa_measured=k_m, missing=a["missingness"]["unmeasured_rate_nested"])


@test
def empty_and_undefined():
    F = make_F("coord", 9)
    empty = SA.arm_summary(F, LAWV, sets(np.zeros(N, bool)))
    assert empty["cv"]["separated"] == dict(n_ctx=0, reason="empty context set")
    one = np.zeros(N, bool); one[3] = True
    o = SA.arm_summary(F, LAWV, sets(one))
    k = o["cv"]["separated"]["coordination_all_samples"]["kappa_T"]
    assert k["ci95"] is None and k["reason"]
    # all samples unmeasured -> measured-only undefined with reasons, never NaN
    F2 = make_F("coord", 10, unmeasured=1.0)
    u = SA.arm_summary(F2, LAWV, sets())
    m = u["cv"]["all"]["coordination_measured_only"]
    assert m["kappa_T"]["est"] is None and m["kappa_T"]["reason"] == "empty context set" and m["contexts_defined_nested"] == 0
    js = json.dumps(SA.clean(SA.strip(dict(a=empty, b=o, c=u))), allow_nan=False)
    try:
        SA.clean(dict(x=float("nan")))
        raise AssertionError("NaN passed")
    except ValueError:
        pass
    r, _ = SA.ratio(np.array([1.0, np.nan]), np.array([1.0, 1.0]))
    assert r["est"] is None and r["reason"] == "non-finite input"
    r, _ = SA.ratio(np.zeros(3), np.zeros(3))
    assert r["est"] is None
    return dict(json_bytes=len(js))


@test
def dev3t_directories_reach_dev2_and_g6():
    """an arm evaluated under the amendment has ALL outputs in <name>__dev3t: std_arrays, pathway (G6) and the p3 dir
    must find them; dev3ev Phase 3 dirs are never used for a dev3t arm."""
    import shutil, tempfile
    src = os.path.join(A3.EV, "GHIER_s41")
    tmp = tempfile.mkdtemp()
    old = A3.EV
    try:
        d = os.path.join(tmp, "ZARM__dev3t"); os.makedirs(d)
        for fn in ("fwd2.npz", "level_ce.pt", "tokgates.pt"):
            if os.path.exists(os.path.join(src, fn)):
                shutil.copy(os.path.join(src, fn), d)
        open(os.path.join(d, "DONE_score"), "w").write("x")
        torch_save = __import__("torch").save
        torch_save(dict(kl_swap=1.0), os.path.join(d, "pathway.pt"))
        A3.EV = tmp
        s = A3.std_arrays("ZARM")
        assert s is not None and len(s["ill"]) == 2048
        assert A3.pathway_gates("ZARM", "lat") != "incomplete"
        assert A3.p3_dir("ZARM", "dev3t").endswith("ZARM__dev3t") and not A3.p3_dir("ZARM", "dev3ev").endswith("__dev3t")
        assert A3.std_arrays("ZNONE") is None and A3.pathway_gates("ZNONE", "lat") == "incomplete"
        std_real = A3._std_summary("ZARM")
        assert isinstance(std_real, dict)
    finally:
        A3.EV = old
        shutil.rmtree(tmp)
    return dict(ill=std_real["ill"])


@test
def unchanged_thresholds():
    assert (SA.KAPPA_LB, SA.DIV_LB, SA.MES_KT, SA.UNMEASURED_PX, SA.LEGAL_CUT, T.SEP_PX) == (0.25, 0.30, 0.10, 6.0, 2.5, 16.0)


if __name__ == "__main__":
    print(json.dumps(R, indent=1)[:3000])

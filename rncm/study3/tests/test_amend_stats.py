"""CPU tests for amendment S3-A revision 2 (review findings 2 and 3). No generator output is read.
  1. nested_stats on synthetic one-way random-effects data with KNOWN components (balanced): between, within, total and
     the between share are unbiased; 100 % between gives share 1 exactly; 0 % between gives ~0
  2. the superseded flattened total reproduces the reviewer's 1.05833 (= 127/120) and the analytic expectation
  3. nested_stats_masked: equals nested_stats with nothing dropped; unbiased under random dropping; undefined contexts
     are flagged, never NaN downstream
  4. coupled_stats_masked equals coupled_stats with nothing dropped
  5. separated_context_only: counterfactual invariance. For every context of mcal3 (calibration contexts 1024..1279) and
     dev3ev 0..255 the recorded future is replaced by 32 counterfactual futures (all wall draws redrawn); the new rule
     reads no future, and on every context it accepts, both digits' positions in t*-2..t* are identical across all
     futures and equal to the recorded ones. The superseded rule's decision is shown to change with the future.
Writes results/s3/amend/tests_amend_stats.json.  usage: venv python rncm/study3/tests/test_amend_stats.py"""
import inspect, json, os, sys, time
import numpy as np

S3 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RNCM = os.path.dirname(S3)
sys.path.insert(0, S3)
import s3common  # noqa: E402,F401
import simevents as SE  # noqa: E402
import simcoupled as S  # noqa: E402
import traj3 as T  # noqa: E402

OUT = os.path.join(RNCM, "results", "s3", "amend", "tests_amend_stats.json")
R = {}


def test(f):
    t = time.time()
    R[f.__name__] = f() or "PASS"
    print(f"PASS {f.__name__} ({time.time() - t:.1f}s)", flush=True)
    json.dump(R, open(OUT, "w", encoding="utf-8"), indent=1, allow_nan=False)
    return f


def synth(n, sb2, sw2, D=2, seed=0, n_s=16, n_r=8):
    rng = np.random.default_rng(seed)
    a = rng.normal(0, np.sqrt(sb2), (n, n_s, 1, D)); e = rng.normal(0, np.sqrt(sw2), (n, n_s, n_r, D))
    return (5.0 + a + e).reshape(n, n_s * n_r, D)


@test
def known_components():
    out = {}
    for sb2, sw2 in ((3.0, 1.5), (1.0, 4.0), (0.25, 0.25)):
        s = T.nested_stats(synth(4000, sb2, sw2))
        b, w, t = s["between"].mean(), s["within"].mean(), s["total"].mean()
        share = s["between"].sum() / s["total"].sum()
        tb, tw = 2 * sb2, 2 * sw2
        assert abs(b - tb) / tb < 0.03 and abs(w - tw) / tw < 0.01 and abs(t - tb - tw) / (tb + tw) < 0.02, (b, w, t)
        assert abs(share - tb / (tb + tw)) < 0.01, share
        out[f"sb2={sb2},sw2={sw2}"] = dict(between=b, within=w, total=t, share=share, true_share=tb / (tb + tw))
    s = T.nested_stats(synth(2000, 2.0, 0.0))
    assert np.allclose(s["between"], s["total"]) and np.allclose(s["within"], 0)
    out["100% between: share"] = float(s["between"].sum() / s["total"].sum())
    assert abs(out["100% between: share"] - 1.0) < 1e-12
    s = T.nested_stats(synth(4000, 0.0, 2.0))
    out["0% between: share"] = float(s["between"].sum() / s["total"].sum())
    assert abs(out["0% between: share"]) < 0.01
    return out


@test
def superseded_total_bias():
    x = synth(4000, 2.0, 0.0)
    s = T.nested_stats(x)
    v1 = T.nested_total_flattened_v1(x)
    share_v1 = float(s["between"].sum() / v1.sum())
    assert abs(share_v1 - 127 / 120) < 0.01, share_v1
    # analytic: E[v1] = sw2 + sb2 * n_r (n_s - 1) / (n_s n_r - 1), checked with within variation too
    x = synth(8000, 1.0, 1.0, D=1)
    exp = 1.0 + 1.0 * 8 * 15 / 127
    assert abs(T.nested_total_flattened_v1(x).mean() - exp) / exp < 0.01
    return dict(share_v1_at_100pct_between=share_v1, analytic=127 / 120)


@test
def masked_estimator():
    x = synth(3000, 3.0, 1.5)
    s = T.nested_stats(x); m = T.nested_stats_masked(x, np.ones(x.shape[:2], bool))
    assert all(np.allclose(s[k], m[k]) for k in ("between", "within", "total"))
    rng = np.random.default_rng(1)
    keep = rng.random(x.shape[:2]) > 0.3
    m = T.nested_stats_masked(x, keep)
    d = m["defined"]
    b, w = m["between"][d].mean(), m["within"][d].mean()
    assert abs(b - 6.0) / 6.0 < 0.04 and abs(w - 3.0) / 3.0 < 0.02, (b, w)
    keep2 = np.zeros(x.shape[:2], bool); keep2[:, :8] = True             # one S group only: undefined
    m2 = T.nested_stats_masked(x[:5], keep2[:5])
    assert not m2["defined"].any() and (m2["n_groups"] == 1).all()
    return dict(between_dropped30=b, within_dropped30=w, true=(6.0, 3.0))


@test
def coupled_masked():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(50, 64, 2))
    a = T.coupled_stats(x); b = T.coupled_stats_masked(x, np.ones(x.shape[:2], bool))
    assert np.allclose(a["dS"], b["dS"]) and np.allclose(a["dR"], b["dR"]) and b["defined"].all()


def counterfactual(pool, idx, M=32, seed=99):
    """-> (new decision, superseded decisions (len(idx), M+1), window-invariance per context)."""
    st4 = pool.state4[idx]
    new_ok, reason = T.separated_context_only(st4, pool.target[idx], pool.t_star[idx])
    rng = np.random.default_rng(seed)
    pos = [pool.pos[idx].numpy().astype(float)]
    for _ in range(M):
        U = rng.random((len(idx), 2, S.KMAX, 2))
        pos.append(S.simulate(st4, U, 11, t0=4)["pos"].astype(float))
    pos = np.stack(pos, 1)                                                   # n, M+1, 11, 2, 2
    old = np.stack([T.separated_recorded_v1(pos[:, m], pool.t_star[idx]) for m in range(M + 1)], 1)
    inv = np.zeros(len(idx), bool); rec_eq = np.zeros(len(idx), bool)
    for j, i in enumerate(idx):
        fr = np.arange(int(pool.t_star[i]) - 2, int(pool.t_star[i]) + 1) - 4
        w = pos[j][:, fr]                                                    # M+1, 3, 2, 2
        inv[j] = np.abs(w - w[:1]).max() < 1e-9
        rec_eq[j] = inv[j]
    return new_ok, reason, old, inv


@test
def separated_counterfactual_invariance():
    assert "pos" not in inspect.signature(T.separated_context_only).parameters
    out = {}
    for tag, pool, idx in (("mcal3 1024..1279", SE.mcal3(2048, "primary"), np.arange(1024, 1280)),
                           ("dev3ev 0..255", SE.dev3ev(512), np.arange(256))):
        new_ok, reason, old, inv = counterfactual(pool, idx)
        assert inv[new_ok].all(), "an accepted context's window depends on the future"
        # recomputing the new rule with a different recorded future is impossible by construction (it takes no future);
        # it is also deterministic:
        again, _ = T.separated_context_only(pool.state4[idx], pool.target[idx], pool.t_star[idx])
        assert (again == new_ok).all()
        flips = (old != old[:, :1]).any(1)
        out[tag] = dict(n=len(idx), new_rule_pass=float(new_ok.mean()),
                        new_rule_reasons={T.SEP_REASONS[k]: float((reason == k).mean()) for k in range(3)},
                        superseded_rule_pass_recorded=float(old[:, 0].mean()),
                        superseded_rule_decision_changes_with_future=int(flips.sum()),
                        contexts_with_future_dependent_window=int((~inv).sum()),
                        new_rule_accepts_future_dependent=int((new_ok & ~inv).sum()))
    return out


if __name__ == "__main__":
    print(json.dumps(R, indent=1))

"""Tests of study3/simevents.py (CPU; review 2 criticism 5). Run as a script under tools/supervise.py:
  CUDA_VISIBLE_DEVICES=-1 venv python rncm/study3/tests/test_simevents.py
  1. signatures of hand-built contexts (the lattice, corner override, rapid-bounce merging)
  2. the outcome law of the dev3ev SELECTION PROCEDURE: 10^5 simulated selected contexts, chi^2 vs uniform overall and
     within strata of every selection variable (wall, t*, along-wall position, target digit); the recorded video's
     window path equals the enumerated signature of its cell (exact, 3,000 contexts)
  3. the dev3ev pool itself (512): 36 distinct full-length classes per context, uniform law
  4. glyph-fit readout v2.1 on true frames: mcal3 development contexts 1024..1215 >= 0.98; corner / rapid pools >= 0.95
  5. degraded videos (development contexts, no presence rule): false-valid <= 0.10 per invalid kind, accuracy >= 0.80
     per legal kind. (The readout v1 locator test that failed, 0.88, is superseded: results/s3/review2/
     readout_calibration_v1_superseded.json. The presence threshold and the held-out G7 gate: readout_cal3.py, GPU.)
Writes results/s3/review2/simevents_tests.json."""
import json, math, os, sys, time
import numpy as np
import torch

S3 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RNCM = os.path.dirname(S3)
sys.path.insert(0, S3)
import simevents as SE  # noqa: E402
import simcoupled as S  # noqa: E402

OUT = os.path.join(RNCM, "results", "s3", "review2")
os.makedirs(OUT, exist_ok=True)
R = {}
TEST_SEED = 99_000_017            # law test stream (simulator draws only; not an evaluation pool)


MARK = os.path.join(RNCM, "runs", "s3", "readout_tests"); os.makedirs(MARK, exist_ok=True)
if os.path.exists(os.path.join(OUT, "simevents_tests.json")):
    R.update(json.load(open(os.path.join(OUT, "simevents_tests.json"), encoding="utf-8")))


def test(f):
    """a passed test leaves a marker, so a restart after a native crash resumes at the first unfinished test
    (delete runs/s3/readout_tests/ to rerun everything)."""
    mk = os.path.join(MARK, f"PASS_{f.__name__}")
    if os.path.exists(mk):
        print(f"PASS {f.__name__} (earlier attempt)", flush=True)
        return f
    t = time.time()
    f()
    open(mk, "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    R.setdefault("tests", {})[f.__name__] = "PASS"
    print(f"PASS {f.__name__} ({time.time() - t:.1f}s)", flush=True)
    json.dump(R, open(os.path.join(OUT, "simevents_tests.json"), "w", encoding="utf-8"), indent=1, default=float)
    return f


def chi2_sf(x, k):
    """upper tail of chi^2_k (Wilson-Hilferty; adequate for k >= 3)."""
    z = ((x / k) ** (1 / 3) - (1 - 2 / (9 * k))) / math.sqrt(2 / (9 * k))
    return 0.5 * math.erfc(z / math.sqrt(2))


def chi2_uniform(cells, K=36):
    c = np.bincount(cells, minlength=K).astype(float)
    e = c.sum() / K
    x = float(((c - e) ** 2 / e).sum())
    return dict(n=int(c.sum()), chi2=x, df=K - 1, p=chi2_sf(x, K - 1))


# ------------------------------------------------------------------------------------------------ 1. signatures
@test
def signatures_of_hand_built_contexts():
    # digit 0 at x = 15 moving up (dy = -2) from y = 6: first future wall check at y < 0 is frame t = 4 + 4 = 8
    st = np.array([[15, 6, 1, -2], [3, 3, 0, 0]], np.int64)[None]
    st[0, 1] = [0, 10, 0, 0]
    fd = SE.first_draws(st)
    assert fd["t"][0, 0] == 8 and fd["wall"][0, 0] == 0 and not fd["corner"][0, 0], fd
    ev = SE.signatures(st[0], 0, 8)
    assert len(ev["classes"]) == 36 and all(c["L"] == 3 for c in ev["classes"])
    cx, cy = ev["pre"][-1]
    assert cy == 0 and cx == 15 + 4 * 1
    for c in ev["classes"]:
        cell = c["cells"][0]
        away, along = cell // 9 + 1, cell % 9 - 4
        exp = np.array([[cx + j * along, cy + j * away] for j in (1, 2, 3)], float)
        assert np.array_equal(c["sig"], exp), (cell, c["sig"], exp)
    # corner: digit at (1, 1) moving (-2, -2) hits both walls at t = 5 (pre-check (-1, -1))
    st2 = np.array([[[1, 1, -2, -2], [16, 16, 0, 0]]], np.int64)
    fd2 = SE.first_draws(st2)
    assert fd2["corner"][0, 0] and fd2["wall"][0, 0] == 2 and fd2["t"][0, 0] == 5
    ev2 = SE.signatures(st2[0], 0, 5)
    # the x-wall draw decides: dx in 1..4 away from x = 0, dy in -4..4; from the corner (0, 0) dy < 0 hits y = 0 at once
    assert ev2["corner"] and sum(len(c["cells"]) for c in ev2["classes"]) == 36
    merged = [c for c in ev2["classes"] if len(c["cells"]) > 1]
    assert merged and all(c["L"] == 1 for c in merged), [(c["cells"], c["L"]) for c in ev2["classes"]]
    # rapid bounce: contact at x = 1 on the top wall; dx in {-4, -3, -2} all clamp to x = 0 at t*+1 -> merged
    st3 = np.array([[[1, 2, 0, -2], [16, 16, 0, 0]]], np.int64)
    ev3 = SE.signatures(st3[0], 0, int(SE.first_draws(st3)["t"][0, 0]))
    sizes = sorted(len(c["cells"]) for c in ev3["classes"])
    assert max(sizes) == 3 and sum(sizes) == 36, sizes
    R["hand_built"] = dict(primary_classes=36, corner_classes=len(ev2["classes"]), rapid_classes=len(ev3["classes"]))


# ------------------------------------------------------------------------------------------------ 2. law of the selection
@test
def selection_procedure_leaves_the_law_uniform():
    rng = np.random.default_rng(TEST_SEED)
    _, lab = S.digits(False)
    cells, strata, n_ok, n_draw, sig_checked = [], [], 0, 0, 0
    while n_ok < 100_000:
        m = 20_000
        st = S.sample_state(rng, m); U = rng.random((m, 2, S.KMAX, 2))
        ctx = S.simulate(st, U, 4)
        st4, cnt4 = ctx["state"], ctx["cnt"]
        fd = SE.first_draws(st4)
        d, ts = SE.target_digit(fd)
        ok = SE.primary_ok(fd, d, ts)
        i = np.flatnonzero(ok)
        n_draw += m; n_ok += len(i)
        dd = d[i]
        u = U[i, dd, cnt4[i, dd]]
        wall = fd["wall"][i, dd]
        c = SE.cell_class(wall, (u[:, 0] * 4).astype(int), (u[:, 1] * 9).astype(int))
        cells.append(c)
        strata.append(np.stack([wall, ts[i], fd["along"][i, dd], dd], 1))
        if sig_checked < 3000:                                         # exact: recorded path == enumerated signature
            full = S.simulate(st[i[:300]], U[i[:300]], S.T_ALL)["pos"]
            for r in range(min(300, len(i))):
                k = i[r]
                ev = SE.signatures(st4[k], int(d[k]), int(ts[k]), seed=r)
                assert len(ev["classes"]) == 36 and all(cl["L"] == 3 for cl in ev["classes"])
                cl = ev["classes"][ev["cell_to_class"][c[r]]]
                t = int(ts[k])
                assert np.array_equal(full[r, t + 1:t + 4, d[k]].astype(float), cl["sig"]), (k, c[r])
                sig_checked += 1
    cells = np.concatenate(cells)[:100_000]
    strata = np.concatenate(strata)[:100_000]
    res = dict(overall=chi2_uniform(cells), acceptance=n_ok / n_draw, signature_checks=sig_checked, strata={})
    ps = [res["overall"]["p"]]
    for name, col, groups in (("wall", 0, None), ("t_star", 1, None), ("along", 2, None), ("digit", 3, None)):
        for v in np.unique(strata[:, col]):
            sel = strata[:, col] == v
            if sel.sum() >= 360:
                r = chi2_uniform(cells[sel]); res["strata"][f"{name}={int(v)}"] = r; ps.append(r["p"])
    res["min_p"] = min(ps); res["n_tests"] = len(ps); res["bonferroni_ok"] = bool(min(ps) > 0.01 / len(ps))
    R["law"] = res
    print(f"  overall chi2 {res['overall']['chi2']:.1f} (df 35) p {res['overall']['p']:.3f}; {len(ps)} tests, min p {min(ps):.4f}; "
          f"acceptance {res['acceptance']:.3f}", flush=True)
    assert res["bonferroni_ok"], res


# ------------------------------------------------------------------------------------------------ 3. the pool
@test
def dev3ev_pool_structure():
    e = SE.dev3ev(512)
    assert e.n == 512 and (e.target >= 0).all() and ((e.t_star >= SE.T_LO) & (e.t_star <= SE.T_HI)).all()
    for ev in e.ev:
        assert len(ev["classes"]) == 36 and all(c["L"] == 3 for c in ev["classes"]) and not ev["corner"]
        assert np.allclose(ev["law"], 1 / 36)
    # recorded futures follow the simulator, and the class of each recorded video is its own cell
    assert all(e.ev[i]["cell_to_class"][e.true_cell[i]] == e.true_class[i] for i in range(e.n))
    R["dev3ev"] = dict(n=e.n, seed=e.seed, chi2_true_cells=chi2_uniform(e.true_cell), t_star_counts=np.bincount(e.t_star).tolist(),
                       wall_counts=np.bincount([ev["wall"] for ev in e.ev], minlength=4).tolist())


# ------------------------------------------------------------------------------------------------ 4. readout
CACHE = os.path.join(RNCM, "runs", "s3", "readout_tests"); os.makedirs(CACHE, exist_ok=True)
DEVEL = np.arange(1024, 1216)          # readout development contexts (mcal3); calibration 0..1023 and held-out
                                       # 1280..2047 are used only by readout_cal3.py (GPU, S3-0)


def cached_fit(key, pool, idx, frames, chunk=16):
    """glyph-fit readout v2.1 without the presence rule, cached per chunk (a native crash loses one chunk)."""
    parts = []
    for a in range(0, len(idx), chunk):
        p = os.path.join(CACHE, f"{key}_{a}.npz")
        if not os.path.exists(p):
            r = SE.readout_fit(pool, idx[a:a + chunk], frames[a:a + chunk][:, None], device="cpu", rho=-np.inf)
            np.savez(p + ".tmp.npz", **{k: r[k][:, 0] for k in ("cls", "reason", "presence", "blend")})
            os.replace(p + ".tmp.npz", p)
        parts.append(dict(np.load(p)))
    return {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}


@test
def readout_accurate_on_true_frames():
    """v2.1 on true simulator frames: primary development contexts >= 0.98; corner and rapid-bounce pools (true cell in
    the read class) >= 0.95 (development check; the held-out numbers come from readout_cal3)."""
    cal = SE.mcal3(2048, "primary")
    r = cached_fit("true_devel", cal, DEVEL, cal.frames[DEVEL, 5:].float())
    acc = float((r["cls"] == cal.true_class[DEVEL]).mean())
    R["readout_true_devel"] = dict(n=len(DEVEL), acc=acc, reasons=np.bincount(r["reason"], minlength=5).tolist(),
                                   presence_q=np.quantile(r["presence"], [0.005, 0.05, 0.5]).tolist())
    print("  true frames", R["readout_true_devel"], flush=True)
    assert acc >= 0.98, R["readout_true_devel"]
    for mode in ("corner", "rapid"):
        pool = SE.mcal3(256, mode)
        idx = np.arange(64)
        rr = cached_fit(f"true_{mode}", pool, idx, pool.frames[idx, 5:].float())
        hit = np.array([rr["cls"][j] >= 0 and pool.true_cell[i] in SE.class_to_cell_set(pool.ev[i], int(rr["cls"][j]))
                        for j, i in enumerate(idx)])
        merged = float(np.mean([len(pool.ev[i]["classes"][pool.true_class[i]]["cells"]) > 1 for i in idx]))
        R[f"readout_{mode}"] = dict(n=len(idx), acc=float(hit.mean()), share_true_class_merged=merged,
                                    reasons=np.bincount(rr["reason"], minlength=5).tolist())
        print(f"  {mode}", R[f"readout_{mode}"], flush=True)
        assert hit.mean() >= 0.95, R[f"readout_{mode}"]


# ------------------------------------------------------------------------------------------------ 5. degradations
@test
def degraded_videos_devel():
    """development contexts, no presence rule (rho is calibrated on reconstructions on the GPU): false-valid <= 0.10 per
    invalid kind, accuracy >= 0.80 per legal kind; the held-out gate (with rho) is readout_cal3."""
    cal = SE.mcal3(2048, "primary")
    out = {}
    for kind in SE.LEGAL_KINDS + SE.INVALID_KINDS:
        fr, legal = SE.degrade(cal, DEVEL, kind, seed=3)
        r = cached_fit(f"deg_{kind}", cal, DEVEL, fr)
        if legal:
            out[kind] = dict(kind="legal", acc=float((r["cls"] == cal.true_class[DEVEL]).mean()), n=len(DEVEL))
        else:
            out[kind] = dict(kind="invalid", false_valid=float((r["cls"] >= 0).mean()), n=len(DEVEL))
        out[kind]["reasons"] = np.bincount(r["reason"], minlength=5).tolist()
        print(f"  {kind:15s} {out[kind]}", flush=True)
    R["degraded_devel"] = out
    import gates as G
    g = G.readout_gate(1.0, 1.0, 1024, 1024, degraded={k: {kk: v for kk, v in d.items() if kk != "reasons"} for k, d in out.items()})
    R["degraded_devel_gate"] = g          # accuracy placeholders 1.0: only the degraded part is tested here
    assert g["pass"], g


def main():
    print("all simevents tests passed")


if __name__ == "__main__":
    main()

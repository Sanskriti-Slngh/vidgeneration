"""Study 2 unit tests (prereg/S2.md section 7). CPU only; no pytest on this machine, so run as a script:
  CUDA_VISIBLE_DEVICES=-1 venv python rncm/study2/tests/test_s2.py
Every test prints PASS or raises."""
import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import s2common as C  # noqa: E402
import models as Mo, splits, ledger, tok2  # noqa: E402
import csampler as CS  # noqa: E402

dev = torch.device("cpu")
torch.set_grad_enabled(False)
R = {}


def test(fn):
    fn(); print("PASS", fn.__name__, flush=True); R[fn.__name__] = "PASS"
    return fn


@test
def test_ledger_is_study2():
    assert ledger.PATH.endswith(os.path.join("results", "s2", "gpu_ledger.json")) and ledger.CAP_H == 12.0
    assert "s2" in os.environ["RNCM_CRASH_LOG"]


@test
def test_pools_sealed_and_disjoint():
    for name in ("final", "confirm2"):
        try:
            splits.seed(name); raise AssertionError(name + " opened")
        except splits.SealedPool:
            pass
    os.environ.pop("RNCM_OPEN_CONFIRM2", None)
    try:
        splits.open_confirm("S2-explore"); raise AssertionError("confirm2 opened without token")
    except splits.SealedPool:
        pass
    seeds = [splits.seed(k) for k in ("dev2", "det2", "mcal2", "dev", "metric_cal")] + [splits._FINAL, splits._CONFIRM2]
    seeds += sorted(set(splits.OLD_POOLS.values()))
    assert len(set(seeds)) == len(seeds)
    # training streams (Source seeds) never equal an evaluation seed, nor an evaluation seed + small offset
    for s in (C.TOK_STREAM, 1000 * C.GEN_SEED, 1000 * (C.GEN_SEED + 1), 40_999):
        assert all(abs(s - e) > 100 for e in seeds)
    assert not os.path.exists(os.path.join(C.RES2, "confirm2_openings.jsonl"))


@test
def test_det2_determined():
    e = C.det2()
    assert e.n == 512 and bool(e.det.all())
    assert (e.refs == e.pos[:, None]).all()


@test
def test_param_match():
    pb, pa = tok2.n_params(tok2.make("B")), tok2.n_params(tok2.make("A_att"))
    assert abs(pa / pb - 1) < 0.02, (pa, pb)
    R["params"] = {arm: tok2.n_params(tok2.make(arm)) for arm in tok2.ARMS}


@test
def test_study1_weights_reproduce():
    """tok2.make('A'/'B') with Study 1 weights reproduces the codes the audit cached for the Study 1 dev pool."""
    import pickle
    ev = pickle.load(open(os.path.join(C.RNCM, "runs", "evalsets", "dev_3142271_2048_64_train_16.pkl"), "rb"))
    for arm in "AB":
        t = C.load_tok(arm, dev="cpu")
        ref = torch.load(os.path.join(C.RNCM, "runs", "study2_audit", f"{arm}_real_enc0.pt"), weights_only=False)[:8]
        got = torch.cat(t.encode(ev.frames[:8, 5:].float()), 1)
        assert (got == ref).float().mean() > 0.999, (arm, float((got == ref).float().mean()))


def _gen():
    torch.manual_seed(0)
    return Mo.AOGen(D=64, layers=2, heads=4).eval()


@test
def test_controlled_sampler_reproduces_and_is_batch_invariant():
    g = _gen()
    ctx = torch.randn(6, 64, 5, 8, 8)
    ids = torch.arange(6) + 100
    d1 = CS.CSampler(g, ctx, ids, 7).forward(1)[0]
    d2 = torch.cat([CS.CSampler(g, ctx[i:i + 2], ids[i:i + 2], 7).forward(1)[0] for i in (0, 2, 4)])
    assert (d1 == d2).all(), "batch composition changed the draw"
    gid = Mo.GROUP_OF
    for k in (0, 1, 2):
        r3 = CS.regenerate(g, ctx, ids, 7, d1, k, tuple(range(k + 1, 4)), d1)
        assert (r3 == d1).all(), f"C3 with X = gen does not reproduce the draft (k={k})"
        if k < 2:
            r2 = CS.regenerate(g, ctx, ids, 7, d1, k, (3,), d1)
            assert (r2 == d1).all()
    d3 = CS.CSampler(g, ctx, ids, 8).forward(1)[0]
    assert (d3 != d1).any()
    # masked: prefix hidden from the generator but kept in the output
    rm = CS.regenerate(g, ctx, ids, 7, d1, 1, (2, 3), d1, hide_prefix=True)
    assert (rm[:, gid <= 1] == d1[:, gid <= 1]).all()


@test
def test_fine_only_masks():
    import train_gen2
    m = train_gen2.fine_masks(64, torch.device("cpu"))
    gid = Mo.GROUP_OF
    assert m[:, gid < 3].all() and m[:, gid == 3].any(1).all() and (~m[:, gid == 3]).any()


if __name__ == "__main__":
    import json
    json.dump(R, open(os.path.join(C.RES2, "unit_tests.json"), "w"), indent=1)
    print("ALL PASS", flush=True)

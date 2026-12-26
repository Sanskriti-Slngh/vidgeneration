"""CPU tests of study3/latent_gen.py, s3sampler.py and the G-MASK / G-FLAT masks (review 2, criticisms 4 and 5).
  CUDA_VISIBLE_DEVICES=-1 venv python rncm/study3/tests/test_latent_gen.py   (under tools/supervise.py)
  1. AOGenS shares AOGen's initialization for a given torch seed (paired arms start from the same shared weights)
  2. min-of-K: every candidate sees the same mask, the same corrupted input and the same targets; only nu differs
  3. toy two-mode data (pathway, technical): G-NOISE (min-of-K) learns to use nu (swap KL >= 0.05), G-NOISE-naive does
     not (KL < 0.01), G-LAT's posterior latent carries the mode (posterior gain >= 0.05 nats / token)
  4. keyed sampler: reproducible; a row's sample does not depend on the other rows of its batch; rows sharing an S id
     share S exactly; nested rows with distinct R ids differ; all arms use 8 passes
  5. mask families: G-MASK pattern rates and shapes; G-FLAT any-order only
Writes results/s3/review2/latent_gen_tests.json."""
import json, os, sys, time
import torch
import torch.nn.functional as F

S3 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RNCM = os.path.dirname(S3)
sys.path.insert(0, S3)
import s3common as C  # noqa: E402
import models as Mo  # noqa: E402
import latent_gen as LG  # noqa: E402
import s3sampler as SS  # noqa: E402

torch.set_num_threads(8)
OUT = os.path.join(RNCM, "results", "s3", "review2")
R = {}
SMALL = dict(D=64, layers=2, heads=4)


def test(f):
    t = time.time()
    f()
    R.setdefault("tests", {})[f.__name__] = "PASS"
    print(f"PASS {f.__name__} ({time.time() - t:.1f}s)", flush=True)
    json.dump(R, open(os.path.join(OUT, "latent_gen_tests.json"), "w", encoding="utf-8"), indent=1, default=float)
    return f


@test
def shared_initialization():
    torch.manual_seed(40); a = Mo.AOGen()
    for kind in ("lat", "noise", "naive"):
        torch.manual_seed(40); b = LG.AOGenS(kind)
        sb = b.state_dict()
        for k, v in a.state_dict().items():
            assert torch.equal(v, sb[k]), (kind, k)
    R["params_M"] = {k: round(sum(p.numel() for p in LG.AOGenS(k).parameters()) / 1e6, 3) for k in ("lat", "noise", "naive")}
    R["params_M"]["hier"] = round(sum(p.numel() for p in Mo.AOGen().parameters()) / 1e6, 3)


@test
def min_of_k_uses_identical_masks_inputs_targets():
    torch.manual_seed(0)
    g = LG.AOGenS("noise", **SMALL)
    calls = []
    orig = g.forward_s

    def rec(ctx, codes, mask, s_vec, s_hidden):
        calls.append((codes.clone(), mask.clone(), s_vec.detach().clone()))
        return orig(ctx, codes, mask, s_vec, s_hidden)
    g.forward_s = rec
    ctx = torch.randn(4, 64, 5, 8, 8)
    codes = torch.randint(0, 1024, (4, 340))
    comp = {}
    loss, st = LG.step_loss(g, ctx, codes, K=4, compute=comp)
    assert len(calls) == 5 and comp["units"] == 7.0
    for c in calls[1:]:
        assert torch.equal(c[0], calls[0][0]) and torch.equal(c[1], calls[0][1])
    assert not torch.equal(calls[0][2], calls[1][2])                  # nu differs between candidates
    assert torch.isfinite(loss)


def toy_data(B, gen):
    A = torch.randint(0, 1024, (340,), generator=gen)
    Bm = torch.randint(0, 1024, (340,), generator=gen)
    return A, Bm


@test
def toy_two_mode_pathway():
    """two equiprobable futures given one context; tiny AOGenS on CPU, 400 steps (G-LAT: 1,000 with a 400-step
    continuous warm-up)."""
    g0 = torch.Generator().manual_seed(1)
    A, Bm = toy_data(0, g0)
    ctx1 = torch.randn(1, 64, 5, 8, 8, generator=g0)
    res = {}
    ck_dir = os.path.join(RNCM, "runs", "s3", "toy_pathway"); os.makedirs(ck_dir, exist_ok=True)
    for kind in ("noise", "naive", "lat"):
        rp = os.path.join(ck_dir, f"{kind}_result.json")
        if os.path.exists(rp):                                          # crash-resumable (native CPU crashes)
            res[kind] = json.load(open(rp)); print("  ", kind, res[kind], "(cached)", flush=True); continue
        torch.manual_seed(2)
        g = LG.AOGenS(kind, **SMALL).train()
        n_steps = 1000 if kind == "lat" else 400
        if kind == "lat":
            g.post.vq.WARM = 400                                        # continuous warm-up, then quantization
        opt = torch.optim.AdamW(g.parameters(), lr=2e-3)
        ck, step0 = os.path.join(ck_dir, f"{kind}.pt"), 0
        if os.path.exists(ck):
            c = torch.load(ck, weights_only=False)
            g.load_state_dict(c["g"]); opt.load_state_dict(c["opt"]); torch.set_rng_state(c["rng"]); step0 = c["step"]
        for step in range(step0, n_steps):
            m = torch.rand(16) < 0.5
            codes = torch.where(m[:, None], A[None], Bm[None])
            loss, _ = LG.step_loss(g, ctx1.expand(16, -1, -1, -1, -1), codes, K=4)
            opt.zero_grad(); loss.backward(); opt.step()
            if (step + 1) % 10 == 0:
                torch.save(dict(g=g.state_dict(), opt=opt.state_dict(), rng=torch.get_rng_state(), step=step + 1), ck + ".tmp")
                os.replace(ck + ".tmp", ck)
        g.eval()
        with torch.no_grad():
            ctx = ctx1.expand(64, -1, -1, -1, -1)
            allh = torch.ones(64, 340, dtype=torch.bool)
            noh = torch.zeros(64, LG.N_S, dtype=torch.bool)
            if kind == "lat":
                codes = torch.where((torch.arange(64) % 2 == 0)[:, None], A[None], Bm[None])
                g.post.eval()
                _, _, idx = g.post(ctx, codes)
                other = idx.roll(1, 0)
                lo, _ = g.forward_s(ctx, codes, allh, g.s_embed_ids(idx), noh)
                lx, _ = g.forward_s(ctx, codes, allh, g.s_embed_ids(other), noh)
                gain = float((F.cross_entropy(lx.reshape(-1, 1024), codes.reshape(-1)) - F.cross_entropy(lo.reshape(-1, 1024), codes.reshape(-1))))
                res[kind] = dict(posterior_gain=gain)
            else:
                nu1 = torch.randint(0, 1024, (64, LG.N_S)); nu2 = torch.randint(0, 1024, (64, LG.N_S))
                z = torch.zeros(64, 340, dtype=torch.long)
                la = g.forward_s(ctx, z, allh, g.s_embed_ids(nu1), noh)[0].log_softmax(-1)
                lb = g.forward_s(ctx, z, allh, g.s_embed_ids(nu2), noh)[0].log_softmax(-1)
                kl = float(SS.mean_token_kl(la, lb).mean())
                pA = la.exp()[:, torch.arange(340), A].mean(1)              # per row: prob mass on mode A's tokens
                res[kind] = dict(swap_kl=kl, modeA_mass_sd=float(pA.std()), modeA_mass_mean=float(pA.mean()))
        json.dump(res[kind], open(rp, "w")); print("  ", kind, res[kind], flush=True)
    R["toy"] = res
    import gates as G
    assert G.pathway_gate(res["noise"]["swap_kl"])["pass"], res
    assert G.naive_control_gate(res["naive"]["swap_kl"])["pass"], res
    assert res["lat"]["posterior_gain"] >= G.POSTERIOR_GAIN_MIN, res


@test
def keyed_sampler_properties():
    torch.manual_seed(0)
    gens = {"hier": Mo.AOGen(**SMALL).eval(), "flat": Mo.AOGen(**SMALL).eval(), "lat": LG.AOGenS("lat", **SMALL).eval(),
            "noise": LG.AOGenS("noise", **SMALL).eval()}
    gens["lat"].post.vq.initialized.fill_(True)
    ctx = torch.randn(6, 64, 5, 8, 8)
    for arm, g in gens.items():
        ids = torch.arange(6)
        c1, st = SS.sample(g, arm, ctx, ids, 11, 12)
        c2, _ = SS.sample(g, arm, ctx, ids, 11, 12)
        assert torch.equal(c1, c2), arm                                  # reproducible
        c3, _ = SS.sample(g, arm, ctx[[3, 1]], ids[[3, 1]], 11, 12)
        assert torch.equal(c3, c1[[3, 1]]), arm                          # independent of batch composition
        # nested: same S id, different R ids -> identical S, different R
        sid = torch.tensor([5, 5, 5]); rid = torch.tensor([100, 101, 102])
        cc = ctx[:1].expand(3, -1, -1, -1, -1)
        cn, stn = SS.sample(g, arm, cc, sid, 11, 12, r_ids=rid)
        if arm == "hier":
            assert (cn[:, :20] == cn[:1, :20]).all() and not torch.equal(cn[0, 20:], cn[1, 20:])
        if arm in ("lat", "noise"):
            assert (stn["s"] == stn["s"][:1]).all()
            assert not torch.equal(cn[0], cn[1])
        # passes
        class Count(torch.nn.Module):
            def __init__(s, m):
                super().__init__(); s.m, s.n = m, 0
            def forward(s, *a, **k):
                s.n += 1; return s.m(*a, **k)
            def __getattr__(s, name):
                try:
                    return super().__getattr__(name)
                except AttributeError:
                    return getattr(s.m, name)
        n_pass = 0
        if arm in ("hier", "flat"):
            cnt = Count(g)
            SS.sample(cnt, arm, ctx, ids, 11, 12)
            n_pass = cnt.n
        else:
            orig = g.forward_s; box = [0]
            def fs(*a, **k):
                box[0] += 1; return orig(*a, **k)
            g.forward_s = fs
            SS.sample(g, arm, ctx, ids, 11, 12)
            g.forward_s = orig
            n_pass = box[0]
        assert n_pass == 8, (arm, n_pass)
    R["sampler_passes"] = 8


@test
def mask_families():
    torch.manual_seed(0)
    m, kind = LG.gmask_masks(20000, "cpu")
    gid = Mo.GROUP_OF
    share = {k: float((kind == k).float().mean()) for k in range(5)}
    assert abs(share[3] - 0.07) < 0.01 and abs(share[4] - 0.05) < 0.01
    h = m[kind == 3]
    assert h[:, gid <= 1].all() and not h[:, gid == 2].any() and h[:, gid == 3].any(1).all()
    u = m[kind == 4]
    assert not u[:, gid >= 2].any() and u[:, gid <= 1].any(1).all()
    f = LG.flat_masks(20000, "cpu")
    assert f.any(1).all()
    R["gmask_kind_shares"] = share


def main():
    print("all latent_gen tests passed")


if __name__ == "__main__":
    main()

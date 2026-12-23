import math, os, sys
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from tokenizer import VideoTokenizer, SCHEDULES
from generators import NCMGenerator, MaskGIT

torch.manual_seed(0)
V = 32


@pytest.fixture(scope="module")
def setup():
    tok = VideoTokenizer(SCHEDULES["joint"], vocab=V).eval()
    x = torch.rand(2, 15, 64, 64)
    z_ctx = tok.encode_latent(x[:, :5])
    codes = tok.encode_codes(x[:, 5:])
    return tok, z_ctx, codes


def packed_hidden(g, tok, z_ctx, codes):
    """Hidden states of the packed (training-mask) forward with clean inputs."""
    B = z_ctx.shape[0]
    zh = tok.vq.cumulative(codes[:-1])
    xs = [g.prefix(z_ctx, g.pos)]
    for k in range(g.K):
        x = g.level_inputs(tok, k, zh[k - 1] if k else None, B)
        if g.within_ar:
            prev = torch.cat([torch.full((B, 1), g.vocab[k], dtype=torch.long), codes[k][:, :-1]], 1)
            x = x + g.code_emb[k](prev)
        xs.append(x)
    h, _ = g.tf(torch.cat(xs, 1), mask=g.train_mask)
    return h


@pytest.mark.parametrize("attn", ["block_diagonal", "block_causal"])
def test_packed_equals_levelwise(setup, attn):
    tok, z_ctx, codes = setup
    g = NCMGenerator(SCHEDULES["joint"], [V] * 8, D=64, n_layer=2, n_head=4, attn=attn, corrupt=False).eval()
    h = packed_hidden(g, tok, z_ctx, codes)
    zh = tok.vq.cumulative(codes)
    _, pkv = g.tf(g.prefix(z_ctx, g.pos))
    assert torch.allclose(h[:, :g.P], g.tf(g.prefix(z_ctx, g.pos))[0], atol=1e-5)
    ctx, off = pkv, g.P
    for k in range(g.K):
        hk, kv = g.tf(g.level_inputs(tok, k, zh[k - 1] if k else None, 2), past=ctx)
        assert torch.allclose(hk, h[:, off:off + g.lens[k]], atol=1e-4), (attn, k)
        if attn == "block_causal":
            ctx = kv
        off += g.lens[k]


def test_within_level_ar_incremental(setup):
    tok, z_ctx, codes = setup
    g = NCMGenerator(SCHEDULES["joint"], [V] * 8, D=64, n_layer=2, n_head=4, within_ar=True, corrupt=False).eval()
    h = packed_hidden(g, tok, z_ctx, codes)
    zh = tok.vq.cumulative(codes)
    _, pkv = g.tf(g.prefix(z_ctx, g.pos))
    k = 3  # 64 codes
    base = g.level_inputs(tok, k, zh[k - 1], 2)
    off = g.P + sum(g.lens[:k])
    prev = torch.full((2,), V, dtype=torch.long)
    kv = pkv
    for i in range(g.lens[k]):
        hi, kv = g.tf(base[:, i:i + 1] + g.code_emb[k](prev)[:, None], past=kv)
        assert torch.allclose(hi[:, 0], h[:, off + i], atol=1e-4), i
        prev = codes[k][:, i]


def test_generate_shapes_and_oracle(setup):
    tok, z_ctx, codes = setup
    g = NCMGenerator(SCHEDULES["joint"], [V] * 8, D=64, n_layer=2, n_head=4).eval()
    out, zhat = g.generate(tok, z_ctx)
    assert [c.shape for c in out] == [c.shape for c in codes]
    out, zhat = g.generate(tok, z_ctx, oracle=codes, oracle_levels=8)
    assert all(torch.equal(a, b) for a, b in zip(out, codes))
    assert torch.allclose(zhat, tok.vq.cumulative(codes)[-1], atol=1e-5)
    out, zhat = g.generate(tok, z_ctx, soft=True)
    assert torch.isfinite(zhat).all()
    loss, ces, accs = g.loss(tok, z_ctx, codes)
    assert loss.ndim == 0 and ces.shape == (8,)


def test_maskgit(setup):
    tok1 = VideoTokenizer(SCHEDULES["single"], vocab=V).eval()
    x = torch.rand(3, 15, 64, 64)
    z_ctx, codes = tok1.encode_latent(x[:, :5]), tok1.encode_codes(x[:, 5:])
    g = MaskGIT((10, 8, 8), V, D=64, n_layer=2, n_head=4).eval()
    loss, _, _ = g.loss(tok1, z_ctx, codes)
    assert torch.isfinite(loss)
    for steps in (1, 4, 8):
        out, zhat = g.generate(tok1, z_ctx, steps=steps)
        assert out[0].shape == (3, 640) and (out[0] < V).all(), steps


@pytest.mark.parametrize("kw", [dict(attn="block_diagonal"), dict(attn="block_causal"), dict(within_ar=True)])
def test_segmented_equals_packed_mask(setup, kw):
    tok, z_ctx, codes = setup
    g = NCMGenerator(SCHEDULES["joint"], [V] * 8, D=64, n_layer=2, n_head=4, corrupt=False, **kw).eval()
    B = z_ctx.shape[0]
    zh = tok.vq.cumulative(codes[:-1])
    xs = [g.prefix(z_ctx, g.pos)]
    for k in range(g.K):
        x = g.level_inputs(tok, k, zh[k - 1] if k else None, B)
        if g.within_ar:
            x = x + g.code_emb[k](torch.cat([torch.full((B, 1), V, dtype=torch.long), codes[k][:, :-1]], 1))
        xs.append(x)
    x = torch.cat(xs, 1)
    h_mask, _ = g.tf(x, mask=g.train_mask)
    h_seg, _ = g.tf(x, segments=g.segments())
    assert torch.allclose(h_mask, h_seg, atol=1e-5)


def test_maskgit_segmented_equals_packed():
    g = MaskGIT((10, 8, 8), V, D=64, n_layer=2, n_head=4).eval()
    x = torch.randn(2, g.P + g.N, 64)
    assert torch.allclose(g.tf(x, mask=g.train_mask)[0], g.tf(x, segments=g._segs)[0], atol=1e-5)


def test_two_stream_packed_equals_incremental(setup):
    """v2 diagnostic: training forward (segments) == generation path (context stream, then causal codes)."""
    tok, z_ctx, codes = setup
    g = NCMGenerator(SCHEDULES["joint"], [V] * 8, D=64, n_layer=2, n_head=4, within_ar=True, two_stream=True,
                     corrupt=False).eval()
    B = z_ctx.shape[0]
    zh = tok.vq.cumulative(codes)
    xs = [g.prefix(z_ctx, g.pos)]
    for k in range(g.K):
        x = g.level_inputs(tok, k, zh[k - 1] if k else None, B)
        prev = torch.cat([torch.full((B, 1), V, dtype=torch.long), codes[k][:, :-1]], 1)
        xs += [x, x + g.code_emb[k](prev) + g.q_type]
    x = torch.cat(xs, 1)
    h_seg, _ = g.tf(x, segments=g.segments())
    h_mask, _ = g.tf(x, mask=g.train_mask)
    assert torch.allclose(h_seg, h_mask, atol=1e-5)
    _, pkv = g.tf(g.prefix(z_ctx, g.pos))
    for k in (0, 3, 5):
        base = g.level_inputs(tok, k, zh[k - 1] if k else None, B)
        _, kv = g.tf(base, past=pkv)
        prev = torch.full((B,), V, dtype=torch.long)
        for i in range(g.lens[k]):
            hi, kv = g.tf(base[:, i:i + 1] + g.code_emb[k](prev)[:, None] + g.q_type, past=kv)
            assert torch.allclose(hi[:, 0], h_seg[:, g.out_off[k] + i], atol=1e-4), (k, i)
            prev = codes[k][:, i]
    # the code stream of a level must not see later codes, but must see the whole context stream
    k = 3
    q0, c0, n = g.out_off[k], g.out_off[k] - g.lens[k], g.lens[k]
    assert g.train_mask[q0, c0:c0 + n].all() and not g.train_mask[q0, q0 + 1:q0 + n].any()
    out, _ = g.generate(tok, z_ctx, oracle=codes, oracle_levels=8)
    assert all(torch.equal(a, b) for a, b in zip(out, codes))
    loss, ces, _ = g.loss(tok, z_ctx, codes)
    assert torch.isfinite(loss) and ces.shape == (8,)


def test_masked_level_model(setup):
    """ncm_mask: the training forward on a level whose codes are all masked equals the generation forward,
    1 step per level is a single parallel pass, more steps refine, and the mask-ratio override works."""
    tok, z_ctx, codes = setup
    g = NCMGenerator(SCHEDULES["joint"], [V] * 8, D=64, n_layer=2, n_head=4, masked=True, corrupt=False).eval()
    l, ce, acc = g.loss(tok, z_ctx, codes, mask_ratio=1.0)
    assert ce.shape == (8,) and torch.isfinite(l)
    l2, ce2, _ = g.loss(tok, z_ctx, codes, mask_ratio=0.5)
    assert torch.isfinite(l2)
    # all-masked level-k logits from the packed training forward == the generation forward
    zh = tok.vq.cumulative(codes)
    B = 2
    xs = [g.prefix(z_ctx, g.pos)]
    for k in range(g.K):
        x = g.level_inputs(tok, k, zh[k - 1] if k else None, B)
        xs.append(x + g.code_emb[k](torch.full_like(codes[k], V)))
    h, _ = g.tf(torch.cat(xs, 1), segments=g.segments())
    _, pkv = g.tf(g.prefix(z_ctx, g.pos))
    k = 4
    base = g.level_inputs(tok, k, zh[k - 1], B)
    hk, _ = g.tf(base + g.code_emb[k](torch.full_like(codes[k], V)), past=pkv)
    off = g.out_off[k]
    assert torch.allclose(hk, h[:, off:off + g.lens[k]], atol=1e-4)
    # greedy with 1 step = argmax of that pass
    c1 = g._gen_level_masked(base, k, pkv, 1, 0.0, 0, 1.0, 4.5)
    assert torch.equal(c1, g.heads[k](hk).argmax(-1))
    for steps in (1, 4):
        out, zhat = g.generate(tok, z_ctx, temperature=1.0, steps=steps)
        assert [c.shape[1] for c in out] == g.lens and zhat.shape == (2, 64, 10, 8, 8)
        assert all(int(c.max()) < V for c in out)  # no [MASK] left
    assert g.nfe(1) == 8 and g.nfe(4) == 1 + 4 * 7


def test_deterministic_bounce_and_fixed_pool():
    import numpy as np
    from data import make_batch, Stream
    digits = (np.random.default_rng(0).random((10, 32, 32)) * 255).astype(np.uint8)
    a = make_batch(np.random.default_rng(5), digits, 64, 30, deterministic=True)
    b = make_batch(np.random.default_rng(5), digits, 64, 30, deterministic=True)
    assert np.array_equal(a, b) and a.shape == (64, 30, 64, 64) and a.min() >= 0 and a.max() <= 1
    # stochastic path untouched by the flag: same draws as before the deterministic option existed
    s1 = make_batch(np.random.default_rng(5), digits, 8, 15)
    s2 = make_batch(np.random.default_rng(5), digits, 8, 15, deterministic=False)
    assert np.array_equal(s1, s2)


@pytest.mark.parametrize("blind", [False, True])
@pytest.mark.parametrize("kind", ["maskgit", "ncm_mask"])
def test_refinement_really_refines(setup, kind, blind):
    """Regression (2026-12-19): the Gumbel noise was NaN (-log(u).clamp_min() clamps before negating), so every code
    was accepted after the first pass and any number of steps equalled one. Each pass must hide fewer codes than
    the last, following the cosine schedule, and keep the codes it has already accepted."""
    tok, z_ctx, _ = setup
    steps = 4
    if kind == "maskgit":
        tok = VideoTokenizer(SCHEDULES["single"], vocab=V).eval()
        g = MaskGIT((10, 8, 8), V, D=64, n_layer=2, n_head=4).eval()
        n, emb = 640, g.tok_emb
    else:
        g = NCMGenerator(SCHEDULES["joint"], [V] * 8, D=64, n_layer=2, n_head=4, masked=True).eval()
        k = 7
        n, emb = g.lens[k], g.code_emb[k]
    seen = []
    hook = emb.register_forward_hook(lambda m, i, o: seen.append(i[0].clone()))
    torch.manual_seed(0)
    if kind == "maskgit":
        out = g.generate(tok, z_ctx, steps=steps, temperature=1.0, blind=blind)[0][0]
    else:
        _, pkv = g.tf(g.prefix(z_ctx, g.pos))
        out = g._gen_level_masked(torch.randn(2, n, 64), k, pkv, steps, 1.0, 0, 1.0, 4.5, blind)
    hook.remove()
    if blind:  # control: the model never sees the codes it kept
        assert len(seen) == steps and all((s == V).all() for s in seen) and (out < V).all()
        return
    want = [n] + [int(math.floor(n * math.cos(math.pi / 2 * t / steps))) for t in range(1, steps)]
    assert [(s == V).sum(1).tolist() for s in seen] == [[w] * 2 for w in want]
    for a, b in zip(seen, seen[1:] + [out]):
        known = a != V
        assert torch.equal(a[known], b[known])


@pytest.mark.parametrize("steps", [1, 8])
def test_maskgit_soft_decisions(steps):
    """Soft decoding equals hard decoding when the model is certain, and differs (but leaves the codes alone) when it is not."""
    tok1 = VideoTokenizer(SCHEDULES["single"], vocab=V).eval()
    z_ctx = tok1.encode_latent(torch.rand(2, 5, 64, 64))
    g = MaskGIT((10, 8, 8), V, D=64, n_layer=2, n_head=4).eval()

    def gen(soft):
        torch.manual_seed(1)
        return g.generate(tok1, z_ctx, steps=steps, temperature=0, soft=soft)

    (hard_c, hard), (soft_c, soft) = gen(False), gen(True)
    assert torch.equal(hard_c[0], soft_c[0])
    assert torch.isfinite(soft).all() and not torch.allclose(hard, soft, atol=1e-2)
    with torch.no_grad():
        g.head.weight.mul_(1e5)
        g.head.bias.mul_(1e5)
    (hard_c, hard), (soft_c, soft) = gen(False), gen(True)
    assert torch.equal(hard_c[0], soft_c[0])
    # at 8 steps this also checks that a position keeps the vector from the step that fixed it
    assert torch.allclose(hard, soft, atol=1e-3)


def test_soft_from(setup):
    """soft_from=0 is fully soft, soft_from=K is plain sampling, and in between the coarse samples change the output."""
    tok, z_ctx, _ = setup
    g = NCMGenerator(SCHEDULES["joint"], [V] * 8, D=64, n_layer=2, n_head=4).eval()

    def gen(seed, **kw):
        torch.manual_seed(seed)
        return g.generate(tok, z_ctx, **kw)[1]

    assert torch.equal(gen(1, soft=True), gen(2, soft=True))  # deterministic
    assert torch.equal(gen(1, soft=True, soft_from=0), gen(1, soft=True))
    assert torch.equal(gen(1, soft=True, soft_from=8), gen(1))
    a, b = gen(1, soft=True, soft_from=3), gen(2, soft=True, soft_from=3)
    assert torch.equal(a, gen(1, soft=True, soft_from=3)) and not torch.allclose(a, b, atol=1e-3)


def test_true_futures_restart():
    """Restarting the simulator after the context reproduces the evaluation video; other futures share only the context."""
    from data import eval_set
    from diversity import true_futures, spread
    x = eval_set("test", 64, 15)
    f = true_futures("test", 64, 64, 3)
    assert torch.equal(f[:, 0], x[:, 5:]) and not torch.equal(f[:, 1], f[:, 2])
    same = f[:, :1].expand(-1, 3, -1, -1, -1)
    assert spread(same).max() < 1e-9 and spread(f).mean() > 0.1
    blob = torch.zeros(1, 2, 1, 64, 64); blob[0, 0, 0, 10, 10] = 1; blob[0, 1, 0, 14, 13] = 1  # 4 down, 3 right
    assert abs(spread(blob).item() - 5.0) < 1e-6


def test_random_levels(setup):
    """random_levels picks any subset: first k == soft_from=k, all == plain sampling, none == fully soft; a lone random level varies."""
    tok, z_ctx, _ = setup
    g = NCMGenerator(SCHEDULES["joint"], [V] * 8, D=64, n_layer=2, n_head=4).eval()

    def gen(seed, **kw):
        torch.manual_seed(seed)
        return g.generate(tok, z_ctx, **kw)[1]

    assert torch.equal(gen(1, random_levels=[0, 1, 2]), gen(1, soft=True, soft_from=3))
    assert torch.equal(gen(1, random_levels=list(range(8))), gen(1))
    assert torch.equal(gen(1, random_levels=[]), gen(2, soft=True))
    for k in (0, 4, 7):
        assert not torch.allclose(gen(1, random_levels=[k]), gen(2, random_levels=[k]), atol=1e-4), k

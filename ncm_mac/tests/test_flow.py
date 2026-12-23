import os, sys
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from tokenizer import VideoTokenizer, SCHEDULES
from flow import FlowTransformer
from generators import NCMGenerator

torch.manual_seed(0)


def make(d_lat=64, **kw):
    tok = VideoTokenizer(SCHEDULES["joint"], vocab=32, d_lat=d_lat).eval()
    x = torch.rand(3, 15, 64, 64)
    z_ctx, z, codes = tok.encode_latent(x[:, :5]).detach(), tok.encode_latent(x[:, 5:]).detach(), tok.encode_codes(x[:, 5:])
    g = FlowTransformer((10, 8, 8), d_lat=d_lat, D=64, n_layer=2, n_head=4, **kw)
    g.set_stats(z)
    return tok, z_ctx, z, codes, g


def test_token_roundtrip_and_normalisation():
    tok, z_ctx, z, codes, g = make()
    t = g.to_tokens(z)
    assert torch.allclose(g.to_latent(t), z, atol=1e-5)
    assert t.mean((0, 1)).abs().max() < 1e-3 and (t.std((0, 1)) - 1).abs().max() < 0.05


@pytest.mark.parametrize("solver,steps", [("euler", 1), ("euler", 7), ("heun", 4)])
def test_sampler_is_exact_for_a_straight_flow(solver, steps):
    """If the network knew the target, its velocity is (x1 - x) / (1 - t), and any number of steps must land exactly on x1."""
    tok, z_ctx, z, codes, g = make()
    g.eval()
    x1 = g.to_tokens(z)
    g.velocity = lambda x, t, pkv, concept=None: (x1 - x) / (1 - t[:, None, None])
    _, out = g.generate(tok, z_ctx, steps=steps, solver=solver)
    assert torch.allclose(out, z, atol=1e-3)


def test_context_matters_and_time_shift():
    tok, z_ctx, z, codes, g = make(t_shift=3.0)
    g.train()
    opt = torch.optim.Adam(g.parameters(), 1e-3)
    for _ in range(3):  # the output layer starts at zero
        opt.zero_grad(); g.loss(tok, z_ctx, (z, codes))[0].backward(); opt.step()
    assert all(p.grad is not None for p in g.parameters())
    g.eval()
    x, t = torch.randn(3, 640, 64), torch.full((3,), 0.5)
    with torch.no_grad():
        a, b = g.velocity(x, t, g.context(z_ctx)), g.velocity(x, t, g.context(z_ctx.flip(0)))
        c = g.velocity(x, torch.full((3,), 0.1), g.context(z_ctx))
    assert not torch.allclose(a[0], b[0], atol=1e-6) and not torch.allclose(a, c, atol=1e-6)
    u = torch.tensor([0.0, 0.5, 1.0])
    assert torch.allclose(g.shift(u), torch.tensor([0.0, 0.25, 1.0]))


def test_hybrid_uses_ncm_levels():
    tok, z_ctx, z, codes, g = make(concept_levels=3)
    assert torch.isfinite(g.loss(tok, z_ctx, (z, codes))[0])
    g.eval()
    g.concept_model = NCMGenerator(SCHEDULES["joint"], [32] * 8, D=64, n_layer=2, n_head=4).eval()
    torch.manual_seed(0)
    _, a = g.generate(tok, z_ctx, steps=2)
    assert a.shape == z.shape and torch.isfinite(a).all()
    assert torch.allclose(g.concept_tokens(tok, codes), g.to_tokens(tok.vq.cumulative(codes[:3])[-1]))


def test_overfits_one_batch():
    """Trained on three videos, 20 steps from noise must land near the right one (conditioning, loss and sampler agree)."""
    tok, z_ctx, z, codes, g = make(d_lat=8, drop_ctx=0.0)  # tokens much narrower than the network, so it can carry the noise
    g.train()
    opt = torch.optim.Adam(g.parameters(), 2e-3)
    for _ in range(750):  # 250 steps is too few: the loss is still falling fast
        opt.zero_grad(); g.loss(tok, z_ctx, (z, codes))[0].backward(); opt.step()
    g.eval()
    x1, (_, out) = g.to_tokens(z), g.generate(tok, z_ctx, steps=20)
    d = torch.cdist(g.to_tokens(out).flatten(1), x1.flatten(1)) ** 2 / x1[0].numel()
    assert (d.argmin(1) == torch.arange(3)).all() and d.diagonal().max() < 0.5, d

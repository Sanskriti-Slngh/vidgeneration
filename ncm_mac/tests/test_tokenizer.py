import os, sys, math
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from common import resize3d
from data import make_batch, load_digits
from tokenizer import VideoTokenizer, SCHEDULES


def test_resize_matches_torch():
    z = torch.randn(2, 4, 10, 8, 8)
    for size in [(1, 1, 1), (3, 3, 3), (6, 6, 6), (8, 7, 7), (5, 5, 5)]:
        ref = F.adaptive_avg_pool3d(z, size)
        assert torch.allclose(resize3d(z, size, "area"), ref, atol=1e-5), size
        q = torch.randn(2, 4, *size)
        ref = F.interpolate(q, size=(10, 8, 8), mode="trilinear", align_corners=False)
        assert torch.allclose(resize3d(q, (10, 8, 8), "linear"), ref, atol=1e-5), size


def test_data_shapes_and_range():
    rng = np.random.default_rng(0)
    x = make_batch(rng, load_digits(False), 8, 15)
    assert x.shape == (8, 15, 64, 64) and x.min() >= 0 and x.max() <= 1
    assert (x.reshape(8, 15, -1).max(-1) > 0.5).all()  # every frame has digit pixels


def test_quantizer_encode_cumulative_consistent():
    torch.manual_seed(0)
    tok = VideoTokenizer(SCHEDULES["joint"], vocab=64).eval()
    x = torch.rand(2, 10, 64, 64)
    z = tok.encode_latent(x)
    codes = tok.vq.encode(z)
    assert [c.shape[1] for c in codes] == [math.prod(l) for l in SCHEDULES["joint"]]
    zh = tok.vq.cumulative(codes)
    zq, _, codes2 = tok.vq(z)  # eval mode: no EMA, no fine drop
    assert all(torch.equal(a, b) for a, b in zip(codes, codes2))
    assert torch.allclose(zq, zh[-1], atol=1e-4)
    # residual quantization should not get worse with more levels (on its own training signal it
    # improves; here codebooks are random so only check finiteness)
    assert all(torch.isfinite(h).all() for h in zh)

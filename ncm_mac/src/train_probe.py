"""Train the two networks used by probe.py -> assets/probe_nets.pt: which digits are in a frame, and where two digits of any shape
are (half of its training digits are blends of two digits, so that a changed shape does not move the answer). Frames of MNIST *train* digits, a third each raw
and through the two tokenizers (so it accepts the decoders' look), with random blur and contrast. Tested on test digits.

usage: python src/train_probe.py --steps 4000
"""
import argparse, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
import torchvision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DEV, amp
from data import DATA_ROOT, load_digits, make_batch
from probe import DigitPair, Locator, Truth, identity, locate, pair_index, render, ROOT
from train_gen import load_tok


class Labelled:
    """make_batch with digit labels: the glyph ids are read back by giving every call a small known set of digits."""

    def __init__(self, seed):
        self.x = load_digits(train=True)
        self.y = torchvision.datasets.MNIST(DATA_ROOT, train=True, download=False).targets.numpy()
        self.rng = np.random.default_rng(seed)

    def next(self, n, T=10):
        state = self.rng.bit_generator.state
        v = make_batch(self.rng, self.x, n, T)
        replay = np.random.default_rng()
        replay.bit_generator.state = state  # same draws as make_batch: sx, sy, dx, dy, ids
        for lo, hi in ((0, 32), (0, 32), (-4, 5), (-4, 5)):
            replay.integers(lo, hi, size=(n, 2))
        return torch.from_numpy(v), torch.from_numpy(self.y[replay.integers(0, len(self.x), size=(n, 2))])

    def blends(self, n):
        """(n, 2, 32, 32) glyphs, half of them mixtures of two digits, as strokes of one digit fade into another."""
        g = torch.from_numpy(self.x[self.rng.integers(0, len(self.x), size=(2, n, 2))].astype(np.float32) / 255.0)
        w = torch.from_numpy(self.rng.uniform(0.2, 0.8, (n, 2, 1, 1)).astype(np.float32))
        mix = torch.maximum(g[0] * w, g[1] * (1 - w)) / torch.maximum(w, 1 - w)
        return torch.where(torch.from_numpy(self.rng.random((n, 2, 1, 1)) < 0.5), mix, g[0])


def retouch(f):
    """Random blur and contrast, as decoders of uncertain codes produce."""
    u = torch.rand(2).tolist()
    if u[0] < 0.5:
        f = blur(f, 0.4 + 1.2 * u[1])
    return (f * (0.6 + 0.4 * torch.rand(len(f), 1, 1, device=f.device))).clamp(0, 1)


def blur(f, sigma):
    r = torch.arange(-4, 5, device=f.device).float()
    k = torch.exp(-r ** 2 / (2 * sigma ** 2)); k = k / k.sum()
    return F.conv2d(F.conv2d(f[:, None], k.view(1, 1, 1, -1), padding=(0, 4)), k.view(1, 1, -1, 1), padding=(4, 0))[:, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--videos", type=int, default=36)
    a = ap.parse_args()
    torch.manual_seed(0)
    toks = [load_tok(os.path.join(ROOT, "runs", t), DEV) for t in ("tok_joint", "tok_single")]
    data, net, loc = Labelled(5), DigitPair().to(DEV), Locator().to(DEV)
    opt = torch.optim.AdamW([*net.parameters(), *loc.parameters()], lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.steps)
    for step in range(1, a.steps + 1):
        v, y = data.next(a.videos)
        v, third = v.to(DEV), a.videos // 3
        with torch.no_grad():
            for i, tok in enumerate(toks):
                v[third * (i + 1):third * (i + 2)] = tok.decode_codes(tok.encode_codes(v[third * (i + 1):third * (i + 2)])).float()
        f, t = v.flatten(0, 1), pair_index(y)[:, None].expand(-1, 10).reshape(-1).to(DEV)
        loss_id = F.cross_entropy(net(retouch(f)), t, label_smoothing=0.05)
        # locator: single frames with random positions, half of them passed through a tokenizer as still 10-frame clips
        n = 360
        g, p = data.blends(n).to(DEV), torch.randint(0, 32, (n, 1, 2, 2), device=DEV)
        fl = render(g, p)[:, 0]
        with torch.no_grad():
            c = torch.arange(0, 180, 10)
            for tok, part in zip(toks, (c[:9], c[9:])):
                clip = fl[part[0]:part[0] + 90].view(9, 10, 64, 64)
                fl[part[0]:part[0] + 90] = tok.decode_codes(tok.encode_codes(clip)).float().view(90, 64, 64)
        loss_loc = Locator.errors(loc(retouch(fl)), p[:, 0].float()).mean()
        loss = loss_id + 0.2 * loss_loc
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if step % 250 == 0:
            print(json.dumps(dict(step=step, identity_loss=round(loss_id.item(), 4), position_error=round(loss_loc.item(), 3))), flush=True)
    net.eval(); loc.eval()
    os.makedirs(os.path.join(ROOT, "assets"), exist_ok=True)
    torch.save(dict(classifier=net.state_dict(), locator=loc.state_dict()), os.path.join(ROOT, "assets", "probe_nets.pt"))
    tr = Truth("val", 512, m=1)
    lab = tr.labels[:, None].expand(-1, 10, -1).reshape(-1, 2)
    where = tr.pos[:, 0].reshape(-1, 2, 2)
    both = lambda v: dict(identity=round(identity(net, v, lab).mean().item(), 4), position_error=round(Locator.errors(locate(loc, v), where).mean().item(), 3))
    res = dict(raw=both(tr.video.reshape(-1, 64, 64)))
    with torch.no_grad():
        for name, tok in zip(("multiscale recon", "single-scale recon"), toks):
            rec = torch.cat([tok.decode_codes(tok.encode_codes(tr.video[i:i + 64].to(DEV))).float().cpu() for i in range(0, 512, 64)])
            res[name] = both(rec.reshape(-1, 64, 64))
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()

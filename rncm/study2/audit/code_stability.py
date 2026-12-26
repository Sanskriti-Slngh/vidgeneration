"""Code stability per tokenizer (diagnostic added after A_att's generator failed; CPU): share of codes unchanged under
1/255 Gaussian pixel noise, and marginal code entropy, on 64 dev2 videos. Resumable per arm."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, numpy as np
import s2common as C
torch.manual_seed(0)
ev = C.dev2()
x = ev.frames[:64, 5:].float() / 255 if ev.frames.dtype == torch.uint8 else ev.frames[:64, 5:].float()
NOISE = torch.randn(x.shape, generator=torch.Generator().manual_seed(0)) / 255   # same noise for every arm
P = 'results/s2/code_stability.json'
out = json.load(open(P)) if os.path.exists(P) else {}
for arm in ("A", "A_att", "A_T", "A_ovr", "B", "B_res", "B_flat"):
    if arm in out:
        continue
    tok = C.load_tok(arm, dev="cpu")
    with torch.no_grad():
        c0 = tok.encode(x)
        c1 = tok.encode((x + NOISE).clamp(0, 1))
    agree = [float((a == b).float().mean()) for a, b in zip(c0, c1)]
    ent = []
    for a in c0:
        cnt = torch.bincount(a.flatten(), minlength=1024).float(); p = cnt / cnt.sum(); p = p[p > 0]
        ent.append(float(-(p * p.log()).sum()))
    out[arm] = dict(agree_under_1_255_noise=[round(v, 3) for v in agree], marginal_entropy_nats=[round(v, 2) for v in ent])
    print(arm, out[arm], flush=True)
    json.dump(out, open(P, 'w'), indent=1)

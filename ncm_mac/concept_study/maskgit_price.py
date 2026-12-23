"""Secondary price for the control: the trained 5M-parameter MaskGIT's loss on the same 36 codes with everything masked (CPU)."""
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import CTX, HERE, ROOT
from cache import CTRL
from train_gen import load_gen
torch.set_num_threads(4); g, tok, _ = load_gen(os.path.join(ROOT, "runs", "gen_maskgit"), torch.device("cpu"))
te = np.load(os.path.join(HERE, "cache", "test.npz")); v, y = torch.from_numpy(te["video"].astype(np.float32) / 255), torch.from_numpy(te["ctrl"].astype(np.int64)); out = []
with torch.no_grad():
    for i in range(0, 512, 32):
        _, pkv = g.tf(g.prefix(tok.encode_latent(v[i:i + 32, :CTX]), g.pos)); b = len(y[i:i + 32])
        h, _ = g.tf(g._tgt(torch.full((b, g.N), g.V)), past=pkv)
        out.append(torch.nn.functional.cross_entropy(g.head(h)[:, CTRL].float().transpose(1, 2), y[i:i + 32], reduction="none").sum(1))
np.savez(os.path.join(HERE, "results", "maskgit_price_test.npz"), nll=torch.cat(out).numpy()); print("saved", len(torch.cat(out)))

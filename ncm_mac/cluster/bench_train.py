"""Training throughput (videos/s) and memory per model size and batch on this GPU. Synthetic inputs, 30 timed steps."""
import json, os, sys, time
import torch
sys.path.insert(0, "src")
from common import DEV, amp
from data import Stream
print(torch.cuda.get_device_name(), flush=True)
from train_gen import build, encode_batch, load_tok
torch.backends.cuda.matmul.allow_tf32 = True
x0 = Stream(256, 15, seed=0).next()
for compiled in (False, True):
    for model, tp in (("ncm", "runs/tok_joint"), ("maskgit", "runs/tok_single")):
        tok = load_tok(tp, DEV)
        for D, L, H, B in ((256, 6, 4, 16), (256, 6, 4, 64), (256, 6, 4, 256), (512, 8, 8, 64), (768, 12, 12, 64)):
            try:
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.manual_seed(0)
                g = build(dict(model=model, D=D, layers=L, heads=H, alpha=0.5), tok).to(DEV)
                if compiled:
                    g.tf.compile()
                opt = torch.optim.AdamW(g.parameters(), lr=1e-4, fused=True)
                x = x0[:B].to(DEV)
                for i in range(45):
                    if i == 15:
                        torch.cuda.synchronize(); t = time.time()
                    z, c = encode_batch(tok, x, chunk=256)
                    with amp():
                        l = g.loss(tok, z, c)[0]
                    l.backward(); opt.step(); opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                print(json.dumps(dict(compiled=compiled, model=model, D=D, L=L, batch=B, videos_per_s=round(30 * B / (time.time() - t)),
                                      gb=round(torch.cuda.max_memory_allocated() / 1e9, 1), loss=round(l.item(), 3))), flush=True)
                del g, opt
            except torch.cuda.OutOfMemoryError:
                print(json.dumps(dict(compiled=compiled, model=model, D=D, L=L, batch=B, error="out of memory")), flush=True)

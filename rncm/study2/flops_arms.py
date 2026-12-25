"""FLOPs per training step (batch 16, forward + backward) and per encode / decode of one video, for every tokenizer arm
(torch.utils.flop_counter; matmul / conv FLOPs). Writes results/s2/flops_arms.json (input to ARMS.md).
usage: venv python rncm/study2/flops_arms.py"""
import json, os, sys
import torch
from torch.utils.flop_counter import FlopCounterMode
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s2common as C  # noqa: E402
import ledger, tok2  # noqa: E402

job = ledger.Job("S2 FLOP count of tokenizer arms", mem_gib=C.MEM_EVAL)
x = torch.rand(16, 10, 64, 64, device="cuda")
out = {}
for arm in tok2.ARMS:
    t = tok2.make(arm).cuda().train()
    if t.kind == "Q":
        t.start_vq()
    with FlopCounterMode(display=False) as fc:
        loss, _ = t.loss(x); loss.backward()
    tr = fc.get_total_flops()
    t.eval()
    with torch.no_grad():
        with FlopCounterMode(display=False) as fe:
            c = t.encode(x[:1])
        with FlopCounterMode(display=False) as fd:
            t.decode(c)
    out[arm] = dict(train_step_b16_GF=round(tr / 1e9, 2), encode_GF=round(fe.get_total_flops() / 1e9, 3), decode_GF=round(fd.get_total_flops() / 1e9, 3))
    print(arm, out[arm], flush=True)
    job.tick()
json.dump(out, open(os.path.join(C.RES2, "flops_arms.json"), "w"), indent=1)
job.close()

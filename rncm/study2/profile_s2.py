"""S2-0b profiling (prereg/S2.md section 2): latency at batch 1 / 16 / 256 and peak memory for encode and decode of
every tokenizer arm, the generator pass, the controlled samplers fwd1 / fwd2 (with keyed noise) and a training step of
every arm (isolated; untrained weights are enough for timing). Writes results/s2/profile.json.
usage: venv python rncm/study2/profile_s2.py"""
import json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s2common as C  # noqa: E402
import models as Mo, ledger, tok2  # noqa: E402
from csampler import CSampler  # noqa: E402

dev = torch.device("cuda")


def timeit(fn, n=5):
    fn(); torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / n


def main():
    job = ledger.Job("S2-0b profiling", mem_gib=C.MEM_EVAL)
    out = dict(gpu=torch.cuda.get_device_name(0), tok={}, gen={})
    x = torch.rand(256, 10, 64, 64, device=dev)
    for arm in tok2.ARMS:
        t = tok2.make(arm).to(dev)
        if t.kind == "Q":
            t.start_vq()
        r = dict(params=tok2.n_params(t))
        t.train()
        opt = torch.optim.AdamW(t.parameters(), lr=1e-5)
        sc = torch.amp.GradScaler()
        def step():
            with torch.autocast("cuda", dtype=torch.float16):
                loss, _ = t.loss(x[:16])
            opt.zero_grad(); sc.scale(loss).backward(); sc.step(opt); sc.update()
        torch.cuda.reset_peak_memory_stats()
        r["train_step_b16_s"] = timeit(step, 20)
        r["train_peak_GB"] = torch.cuda.max_memory_allocated() / 2 ** 30
        t.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            c = t.encode(x)
            for b in (1, 16, 256):
                r[f"encode_b{b}_s"] = timeit(lambda: t.encode(x[:b]))
                r[f"decode_b{b}_s"] = timeit(lambda: t.decode([cc[:b] for cc in c]))
                r[f"decode84_b{b}_s"] = timeit(lambda: t.decode([cc[:b] for cc in c], upto=2))
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            t.decode(c)
        r["decode256_peak_GB"] = torch.cuda.max_memory_allocated() / 2 ** 30
        out["tok"][arm] = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}
        print(arm, json.dumps(out["tok"][arm]), flush=True)
        del t, opt; torch.cuda.empty_cache(); job.tick()
    g = Mo.AOGen().to(dev).eval()
    ctx = torch.randn(256, 64, 5, 8, 8, device=dev)
    codes = torch.randint(0, 1024, (256, 340), device=dev)
    mask = torch.rand(256, 340, device=dev) < 0.5
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for b in (1, 16, 256):
            out["gen"][f"pass_b{b}_s"] = timeit(lambda: g(ctx[:b], codes[:b], mask[:b]))
    ids = torch.arange(256, device=dev)
    for s in (1, 2):
        out["gen"][f"csampler_fwd{s}_b256_s"] = timeit(lambda: CSampler(g, ctx, ids, 1).forward(s), 2)
        with torch.autocast("cuda", dtype=torch.float16):
            out["gen"][f"run_sampler_fwd{s}_b256_s"] = timeit(lambda: Mo.run_sampler(g, ctx, f"fwd{s}"), 2)
    g.train()
    opt = torch.optim.AdamW(g.parameters(), lr=1e-5); sc = torch.amp.GradScaler()
    def gstep():
        m, _ = Mo.train_masks(32, dev)
        with torch.autocast("cuda", dtype=torch.float16):
            lg = g(ctx[:32], codes[:32], m)
        loss = torch.nn.functional.cross_entropy(lg[m].float(), codes[:32][m])
        opt.zero_grad(); sc.scale(loss).backward(); sc.step(opt); sc.update()
    torch.cuda.reset_peak_memory_stats()
    out["gen"]["train_step_b32_s"] = timeit(gstep, 20)
    out["gen"]["train_peak_GB"] = torch.cuda.max_memory_allocated() / 2 ** 30
    out["gen"] = {k: round(v, 5) for k, v in out["gen"].items()}
    print("gen", json.dumps(out["gen"]), flush=True)
    json.dump(out, open(os.path.join(C.RES2, "profile.json"), "w"), indent=1)
    job.close()


if __name__ == "__main__":
    main()

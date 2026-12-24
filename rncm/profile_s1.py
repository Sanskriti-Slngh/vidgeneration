"""E0 item 6: end-to-end throughput of every study-1 unit on this GPU, with real data generation.
Writes results/throughput.json (seconds per unit) and prints the projection. usage: venv python rncm/profile_s1.py
"""
import json, os, sys, time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
import models as Mo  # noqa: E402
import simcoupled as S  # noqa: E402
import ledger  # noqa: E402

dev = torch.device("cuda")


def timeit(fn, n, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / n


def main():
    job = ledger.Job("E0 profiling")
    out = {}
    src = S.Source(1)
    out["data_single16_s"] = timeit(lambda: src.single(16), 20, 1)
    out["data_pair16_single_s"] = timeit(lambda: src.pairs(16, "single"), 20, 1)
    out["data_pair16_rand_s"] = timeit(lambda: src.pairs(16, "rand"), 20, 1)
    out["data_single32_s"] = timeit(lambda: src.single(32), 20, 1)
    xs = src.single(16)[:, 5:].to(dev)
    xa, xb, _ = src.pairs(16, "single")
    xa, xb = xa[:, 5:].to(dev), xb[:, 5:].to(dev)
    for dtype in (torch.bfloat16, torch.float16):
        name = str(dtype).split(".")[-1]
        for arm in ("A", "Q"):
            tok = Mo.make_tokenizer("A" if arm == "A" else "B").to(dev).train()
            opt = torch.optim.AdamW(tok.parameters(), 4e-4)
            scaler = torch.amp.GradScaler(enabled=dtype == torch.float16)

            def step(pair=False):
                with torch.autocast("cuda", dtype=dtype):
                    loss, _ = tok.pair_loss(xa, xb) if pair else tok.loss(xs)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(tok.parameters(), 1.0)
                scaler.step(opt); scaler.update()
            out[f"tok_{arm}_single_step16_{name}"] = timeit(step, 15)
            if arm == "Q":
                out[f"tok_Q_pair_step16_{name}"] = timeit(lambda: step(True), 10)
            del tok, opt
    out["tok_param_M"] = {a: round(sum(p.numel() for p in Mo.make_tokenizer(a).parameters()) / 1e6, 2) for a in ("A", "B")}
    # generator
    tok = Mo.make_tokenizer("B").to(dev).eval()
    gen = Mo.AOGen().to(dev).train()
    out["gen_param_M"] = round(sum(p.numel() for p in gen.parameters()) / 1e6, 2)
    opt = torch.optim.AdamW(gen.parameters(), 4e-4)
    x32 = src.single(32).to(dev)
    for dtype in (torch.bfloat16, torch.float16):
        name = str(dtype).split(".")[-1]
        scaler = torch.amp.GradScaler(enabled=dtype == torch.float16)

        def gstep():
            with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
                codes = torch.cat(tok.encode(x32[:, 5:]), 1)
                ctx = tok.context(x32[:, :5]).float()
            mask, _ = Mo.train_masks(32, dev)
            with torch.autocast("cuda", dtype=dtype):
                lg = gen(ctx, Mo.corrupt(codes, mask), mask)
                loss = torch.nn.functional.cross_entropy(lg[mask].float(), codes[mask])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0); scaler.step(opt); scaler.update()
        out[f"gen_train_step32_{name}"] = timeit(gstep, 15)
        gen.eval()
        ctx = torch.randn(256, 64, 5, 8, 8, device=dev)
        codes = torch.randint(0, 1024, (256, Mo.N_TOK), device=dev)
        mask = torch.rand(256, Mo.N_TOK, device=dev) < 0.5

        def fwd():
            with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
                gen(ctx, codes, mask)
        out[f"gen_fwd_pass256_{name}"] = timeit(fwd, 10)

        def dec():
            with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
                tok.decode(Mo.split_codes(codes))
        out[f"decode256_{name}"] = timeit(dec, 5)
        gen.train()
    out["gpu_mem_peak_GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    job.close()
    out = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in out.items()}
    with open(os.path.join(HERE, "results", "throughput_raw.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
